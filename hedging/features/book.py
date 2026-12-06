"""C1/C2 causal, per-contract level-one observation tape.

Raw timestamp groups are retained, including invalid fields. A query selects its
latest raw group BEFORE masking; no field is borrowed from an older observation.
The source clock is an explicit historical event-time availability proxy.
"""

from __future__ import annotations

from functools import lru_cache
import json
import math
import re

import numpy as np
import pandas as pd

NUMERIC_FIELDS = ("bid_price1", "ask_price1", "bid_size1", "ask_size1", "volume", "turnover", "last")
NS_SECOND = 1_000_000_000
NS_DAY = 86400 * NS_SECOND
NAT_NS = np.iinfo(np.int64).min
_SEGMENT = re.compile(r"^(\d{4}-\d{2}-\d{2})-(AM|PM)$")


def _timestamp(value):
    try:
        out = pd.Timestamp(value)
        if pd.isna(out):
            return None
        if out.tzinfo is not None:
            out = out.tz_convert("Asia/Shanghai").tz_localize(None)
        # datetime64[ns] is intentional: no microsecond round-trip.
        return out.as_unit("ns")
    except (TypeError, ValueError, OverflowError):
        return None


def _time_ns(value):
    out = _timestamp(value)
    return None if out is None else int(out.value)


def _finite(value):
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _scalar(value):
    return float(value) if _finite(value) else None


def _source_text(value):
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and math.isfinite(value) and float(value).is_integer():
        return str(int(value))
    return str(value)


@lru_cache(maxsize=10000)
def _bounds(segment_id):
    match = _SEGMENT.fullmatch(str(segment_id))
    if not match:
        return None
    date, session = match.groups()
    midnight = _timestamp(date)
    if midnight is None:
        return None
    start = (9 * 3600 + 30 * 60 if session == "AM" else 13 * 3600) * NS_SECOND
    end = (11 * 3600 + 30 * 60 if session == "AM" else 15 * 3600) * NS_SECOND
    return int(midnight.value) + start, int(midnight.value) + end


class CausalTape:
    """Build once for one actual contract; queries do not mutate tape state."""

    def __init__(self, frame):
        raw = pd.DataFrame(frame).copy()
        if "timestamp" not in raw:
            if not raw.empty:
                raise ValueError("timestamp is required")
            raw["timestamp"] = pd.Series(dtype="datetime64[ns]")
        if "contract_id" in raw and raw["contract_id"].dropna().nunique() > 1:
            raise ValueError("CausalTape accepts only one contract")
        self.contract_id = (
            _source_text(raw["contract_id"].dropna().iloc[0])
            if "contract_id" in raw and raw["contract_id"].notna().any()
            else None
        )
        if pd.api.types.is_datetime64_any_dtype(raw["timestamp"].dtype):
            stamps = raw["timestamp"]
            if stamps.dt.tz is not None:
                stamps = stamps.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
            raw["time_ns"] = stamps.astype("datetime64[ns]").astype("int64")
        else:
            parsed = [_timestamp(v) for v in raw["timestamp"]]
            raw["time_ns"] = np.array(
                [NAT_NS if t is None else t.value for t in parsed], dtype=np.int64
            )
        self.raw_row_count = len(raw)
        self.invalid_time_row_count = int((raw["time_ns"] == NAT_NS).sum())
        # All null representations are one missing field value. Non-numeric
        # vendor values cannot become usable prices or quantities.
        for field in NUMERIC_FIELDS:
            if field not in raw:
                raw[field] = np.nan
            raw[field] = pd.to_numeric(raw[field], errors="coerce").astype(float)
        for field in ("source_id", "source_row", "record_regime"):
            if field not in raw:
                raw[field] = None
        if raw.empty:
            columns = [
                "timestamp",
                "time_ns",
                "segment_id",
                "source_key",
                "source_id",
                "source_regime",
                "record_regime",
                "source_members",
                "source_ids",
                "source_rows",
                "raw_row_count",
                "unique_source_count",
                "duplicate_source_count",
                "conflict_fields",
                "conflict_values",
            ]
            columns += list(NUMERIC_FIELDS) + [f + "_conflict" for f in NUMERIC_FIELDS]
            self.frame = pd.DataFrame(columns=columns)
            self.frame["time_ns"] = pd.Series(dtype="int64")
            self.times = np.array([], dtype=np.int64)
            self._segment_indices = {}
            self._segment_times = {}
            self._raw_row_cache = {}
            self.duplicate_source_row_count = 0
            return
        grouped = raw.groupby("time_ns", sort=True, dropna=False)
        values = grouped[list(NUMERIC_FIELDS)].first()
        conflicts = grouped[list(NUMERIC_FIELDS)].nunique(dropna=False).gt(1)
        values = values.mask(conflicts)
        result = values.reset_index()
        for field in NUMERIC_FIELDS:
            result[field + "_conflict"] = conflicts[field].to_numpy(dtype=bool)
        provenance = []
        sizes = grouped.size().to_dict()
        first_source = raw.sort_values("time_ns", kind="stable").drop_duplicates("time_ns")
        # Most timestamps contain one original row. Avoid materializing a
        # pandas group for every normal tick; only duplicate groups need it.
        for time_ns, a, b, c in first_source[
            ["time_ns", "source_id", "source_row", "record_regime"]
        ].itertuples(index=False, name=None):
            count = int(sizes[time_ns])
            group = None
            if count == 1:
                records = [(_source_text(a), _source_text(b), _source_text(c))]
            else:
                group = grouped.get_group(time_ns)
                records = [
                    (_source_text(a), _source_text(b), _source_text(c))
                    for a, b, c in group[["source_id", "source_row", "record_regime"]].itertuples(
                        index=False, name=None
                    )
                ]
            members = sorted(set(records), key=lambda v: tuple("" if x is None else x for x in v))
            identities = sorted(
                set((a, b) for a, b, _ in records),
                key=lambda v: tuple("" if x is None else x for x in v),
            )
            source_ids = sorted({a for a, _, _ in records if a is not None})
            regimes = sorted({c for _, _, c in records if c is not None})
            identity_known = all(a is not None and b is not None for a, b in identities)
            # Source key denotes an original observation group, not just a feed.
            # Repeating the same original IDs never manufactures a new key.
            key = json.dumps(identities, ensure_ascii=False, separators=(",", ":"))
            if not identity_known:
                key = "unidentified@" + str(int(time_ns)) + ":" + key
            fields = [f for f in NUMERIC_FIELDS if bool(conflicts.at[time_ns, f])] if count > 1 else []
            variants = {
                f: sorted({_scalar(v) for v in group[f]}, key=lambda x: (x is not None, x or 0))
                for f in fields
            }
            provenance.append(
                {
                    "source_key": key,
                    "source_id": (
                        source_ids[0]
                        if len(source_ids) == 1
                        else json.dumps(source_ids, ensure_ascii=False)
                    ),
                    "source_regime": (
                        regimes[0]
                        if len(regimes) == 1
                        else (json.dumps(regimes, ensure_ascii=False) if regimes else None)
                    ),
                    "record_regime": regimes[0] if len(regimes) == 1 else None,
                    "source_members": [
                        {"source_id": a, "source_row": b, "record_regime": c} for a, b, c in members
                    ],
                    "source_ids": source_ids,
                    "source_rows": [b for _, b in identities],
                    "source_identity_known": identity_known,
                    "raw_row_count": count,
                    "unique_source_count": len(identities),
                    "duplicate_source_count": count - len(identities) if identity_known else 0,
                    "conflict_fields": fields,
                    "conflict_values": variants,
                }
            )
        result = pd.concat([result, pd.DataFrame(provenance)], axis=1)
        result["timestamp"] = pd.to_datetime(result["time_ns"], unit="ns", errors="coerce")
        segment_ids = []
        for time_ns, stamp in zip(result["time_ns"], result["timestamp"]):
            if int(time_ns) == NAT_NS or pd.isna(stamp):
                segment_ids.append("OUTSIDE")
                continue
            offset = int(time_ns) % NS_DAY
            if (9 * 3600 + 30 * 60) * NS_SECOND <= offset <= (11 * 3600 + 30 * 60) * NS_SECOND:
                seg = "AM"
            elif 13 * 3600 * NS_SECOND <= offset <= 15 * 3600 * NS_SECOND:
                seg = "PM"
            else:
                seg = "OUTSIDE"
            segment_ids.append(stamp.strftime("%Y-%m-%d") + "-" + seg)
        result["segment_id"] = segment_ids
        self.frame = result.reset_index(drop=True)
        self.times = self.frame["time_ns"].to_numpy(dtype=np.int64)
        self._segment_indices = {
            str(seg): np.asarray(idx, dtype=np.int64)
            for seg, idx in self.frame.groupby("segment_id", sort=False).indices.items()
            if str(seg).endswith(("-AM", "-PM"))
        }
        self._segment_times = {seg: self.times[idx] for seg, idx in self._segment_indices.items()}
        self._raw_row_cache = {}
        self.duplicate_source_row_count = int(self.frame["duplicate_source_count"].sum())

    def _selection(self, at, segment_id, cutoff):
        at_ns = _time_ns(at)
        bounds = _bounds(segment_id)
        if at_ns is None:
            return None, None, "invalid_query_time"
        if bounds is None:
            return at_ns, None, "invalid_segment_id"
        start, end = bounds
        # One second after the exact segment end is the agreed observation-only
        # close. Arbitrary lunch/overnight times cannot borrow the old segment.
        if not start <= at_ns <= end + NS_SECOND:
            return at_ns, None, "query_outside_requested_segment"
        cutoff_ns = at_ns if cutoff is None else _time_ns(cutoff)
        if cutoff_ns is None:
            return at_ns, None, "invalid_cutoff_time"
        return at_ns, min(at_ns, cutoff_ns, end), None

    def latest_index(self, at, segment_id, cutoff=None):
        _, limit, error = self._selection(at, segment_id, cutoff)
        if error:
            return -1
        indices = self._segment_indices.get(str(segment_id))
        if indices is None or not len(indices):
            return -1
        position = int(np.searchsorted(self._segment_times[str(segment_id)], limit, side="right")) - 1
        return -1 if position < 0 else int(indices[position])

    def snapshot(self, at, segment_id, max_age_seconds, tick_size=None, multiplier=None, cutoff=None):
        if not _finite(max_age_seconds) or float(max_age_seconds) < 0:
            raise ValueError("max_age_seconds must be finite and nonnegative")
        at_ns, limit, error = self._selection(at, segment_id, cutoff)
        idx = self.latest_index(at, segment_id, cutoff) if error is None else -1
        out = {
            "source_index": idx,
            "index": idx,
            "source_time_ns": None,
            "source_time": None,
            "source_key": None,
            "source_id": None,
            "source_regime": None,
            "source_members": [],
            "source_identity_known": False,
            "segment_id": str(segment_id),
            "asof_ns": at_ns,
            "selection_cutoff_ns": limit,
            "age_seconds": None,
            "age_valid": False,
            "same_segment": False,
            "known_at_basis": "historical_event_time_proxy",
            "max_age_seconds": float(max_age_seconds),
            "tick_size": _scalar(tick_size),
            "multiplier": _scalar(multiplier),
            "bid_price_valid": False,
            "ask_price_valid": False,
            "bid_size_valid": False,
            "ask_size_valid": False,
            "pair_price_valid": False,
            "pair_depth_valid": False,
            "MI01": None,
            "MI02": None,
            "MI03": None,
            "MI04": None,
            "MI09": None,
            "MI16": None,
            "relative_spread": None,
            "spread_ticks": None,
            "depth": None,
            "imbalance": None,
            "mid": None,
            "spread": None,
            "half_spread_rmb": None,
            "status": error or "no_observation_asof",
            "reasons": [error or "no_observation_asof"],
            "field_reasons": {},
            "feature_status": {},
            "conflict_fields": [],
            "conflict_values": {},
            "raw_row_count": 0,
            "unique_source_count": 0,
            "duplicate_source_count": 0,
        }
        out.update(volume_valid=False, turnover_valid=False, last_valid=False)
        for f in NUMERIC_FIELDS:
            out[f] = None
            out[f + "_conflict"] = False
            out["usable_" + f] = None
        if idx < 0:
            out["feature_status"] = {
                f: out["status"] for f in ("MI01", "MI02", "MI03", "MI04", "MI09", "MI16")
            }
            return out
        # Cache only immutable source rows, never a masked/asof-dependent result.
        row = self._raw_row_cache.get(idx)
        if row is None:
            row = self.frame.iloc[idx].to_dict()
            self._raw_row_cache[idx] = row
        stamp = int(row["time_ns"])
        age = (at_ns - stamp) / NS_SECOND
        age_ok = 0 <= age <= float(max_age_seconds)
        out.update(
            source_time_ns=stamp,
            source_time=row["timestamp"].isoformat(),
            age_seconds=age,
            MI09=age,
            age_valid=age_ok,
            same_segment=True,
            source_key=row["source_key"],
            source_id=row["source_id"],
            source_regime=row["source_regime"],
            source_members=row["source_members"],
            source_identity_known=bool(row["source_identity_known"]),
            conflict_fields=row["conflict_fields"],
            conflict_values=row["conflict_values"],
            raw_row_count=int(row["raw_row_count"]),
            unique_source_count=int(row["unique_source_count"]),
            duplicate_source_count=int(row["duplicate_source_count"]),
        )
        for f in NUMERIC_FIELDS:
            out[f] = _scalar(row[f])
            out[f + "_conflict"] = bool(row[f + "_conflict"])
        reasons = []
        if not age_ok:
            reasons.append("observation_age_exceeded")
        for side in ("bid", "ask"):
            price = side + "_price1"
            size = side + "_size1"
            price_positive = out[price] is not None and out[price] > 0
            size_positive = out[size] is not None and out[size] > 0
            out[side + "_price_valid"] = bool(age_ok and price_positive)
            out[side + "_size_valid"] = bool(age_ok and price_positive and size_positive)
            for f, valid in ((price, out[side + "_price_valid"]), (size, out[side + "_size_valid"])):
                why = []
                if out[f + "_conflict"]:
                    why.append("same_timestamp_field_conflict")
                elif out[f] is None:
                    why.append("missing_or_nonfinite")
                elif out[f] <= 0:
                    why.append("nonpositive_not_valid_queue" if f == size else "nonpositive_price")
                if f == size and not price_positive:
                    why.append("side_price_unavailable")
                if not age_ok:
                    why.append("observation_age_exceeded")
                out["field_reasons"][f] = why
                if valid:
                    out["usable_" + f] = out[f]
        both = out["bid_price_valid"] and out["ask_price_valid"]
        crossed = both and out["bid_price1"] > out["ask_price1"]
        out["pair_price_valid"] = bool(both and not crossed)
        out["pair_depth_valid"] = bool(
            out["pair_price_valid"] and out["bid_size_valid"] and out["ask_size_valid"]
        )
        if crossed:
            reasons.append("crossed_quote")
        if not out["pair_price_valid"] and not crossed:
            reasons.append("pair_price_unavailable")
        if not out["pair_depth_valid"]:
            reasons.append("pair_depth_unavailable")
        if out["conflict_fields"]:
            reasons.append("same_timestamp_field_conflict")
        for f in ("volume", "turnover", "last"):
            valid = (
                age_ok
                and out[f] is not None
                and (out[f] >= 0 if f in ("volume", "turnover") else out[f] > 0)
            )
            out[f + "_valid"] = bool(valid)
            out["usable_" + f] = out[f] if valid else None
        if out["pair_price_valid"]:
            mid = out["bid_price1"] / 2 + out["ask_price1"] / 2
            spread = out["ask_price1"] - out["bid_price1"]
            out.update(mid=mid, spread=spread, MI01=spread / mid, relative_spread=spread / mid)
            if _finite(tick_size) and float(tick_size) > 0:
                out["MI02"] = out["spread_ticks"] = spread / float(tick_size)
            if _finite(multiplier) and float(multiplier) > 0:
                value = spread / 2 * float(multiplier)
                out["MI16"] = out["half_spread_rmb"] = _scalar(value)
        if out["pair_depth_valid"]:
            depth = out["bid_size1"] + out["ask_size1"]
            if math.isfinite(depth) and depth > 0:
                imbalance = (out["bid_size1"] - out["ask_size1"]) / depth
                out.update(MI03=depth, depth=depth, MI04=imbalance, imbalance=imbalance)
            else:
                out["pair_depth_valid"] = False
                reasons.append("depth_sum_nonfinite")
        price_status = (
            "ok"
            if out["pair_price_valid"]
            else (
                "observation_age_exceeded"
                if not age_ok
                else ("crossed_quote" if crossed else "pair_price_unavailable")
            )
        )
        depth_status = (
            "ok"
            if out["pair_depth_valid"]
            else ("observation_age_exceeded" if not age_ok else "pair_depth_unavailable")
        )
        out["feature_status"] = {
            "MI01": price_status,
            "MI02": (
                "ok"
                if out["MI02"] is not None
                else (price_status if price_status != "ok" else "historical_tick_size_unavailable")
            ),
            "MI03": depth_status,
            "MI04": depth_status,
            "MI09": "ok",
            "MI16": (
                "ok"
                if out["MI16"] is not None
                else (price_status if price_status != "ok" else "historical_multiplier_unavailable")
            ),
        }
        out["reasons"] = list(dict.fromkeys(reasons))
        out["status"] = (
            "ok" if not reasons else ("stale_observation" if not age_ok else "partial_observation")
        )
        # Infinity is never a usable numeric feature, even with extreme raw data.
        for key in (
            "MI01",
            "MI02",
            "MI03",
            "MI04",
            "MI09",
            "MI16",
            "relative_spread",
            "spread_ticks",
            "depth",
            "imbalance",
            "mid",
            "spread",
            "half_spread_rmb",
        ):
            out[key] = _scalar(out[key])
        for feature in ("MI01", "MI02", "MI03", "MI04", "MI09", "MI16"):
            if out[feature] is None and out["feature_status"][feature] == "ok":
                out["feature_status"][feature] = "derived_value_nonfinite"
        return out
