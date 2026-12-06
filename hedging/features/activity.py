"""Causal endpoint activity and retained-snapshot OFI; no fitted parameters."""

from __future__ import annotations
from fractions import Fraction
import json
import numpy as np
import pandas as pd

NS = 1_000_000_000
BOOK = ["bid_price1", "ask_price1", "bid_size1", "ask_size1"]


def stamp(x):
    t = pd.Timestamp(x)
    if t.tzinfo is not None:
        t = t.tz_convert("Asia/Shanghai").tz_localize(None)
    return t


def ns(x):
    return int(stamp(x).value)


def bounds(segment_id):
    day, seg = segment_id.rsplit("-", 1)
    start, end = ("09:30:00", "11:30:00") if seg == "AM" else ("13:00:00", "15:00:00")
    if seg not in ("AM", "PM"):
        raise ValueError("A trading AM/PM segment is required")
    return ns(day + " " + start), ns(day + " " + end)


def number(x):
    return float(x) if x is not None and np.isfinite(x) else None


def history_target(at, segment_id, minutes, previous_trade_date, cutoff=None):
    """Subtract scheduled trading time, never expand to find good observations."""
    at_ns = ns(at)
    start, end = bounds(segment_id)
    effective = min(at_ns, end, ns(cutoff) if cutoff is not None else at_ns)
    w = int(minutes * 60 * NS)
    offset = effective - start
    if offset < 0:
        return None, None
    if offset >= w:
        return effective - w, segment_id
    remainder = w - offset
    day, seg = segment_id.rsplit("-", 1)
    if seg == "PM":
        return ns(day + " 11:30:00") - remainder, day + "-AM"
    if previous_trade_date is None:
        return None, None
    day = str(previous_trade_date)[:10]
    return ns(day + " 15:00:00") - remainder, day + "-PM"


def endpoint_changes(
    tape, at, segment_id, minutes, previous_trade_date, current_terms, previous_terms, cutoff=None
):
    target, hseg = history_target(at, segment_id, minutes, previous_trade_date, cutoff)
    age = 60
    cur = tape.snapshot(
        at,
        segment_id,
        age,
        tick_size=current_terms.get("tick_size"),
        multiplier=current_terms.get("multiplier"),
        cutoff=cutoff,
    )
    cross_day = bool(hseg and hseg[:10] != segment_id[:10])
    cross_session = bool(hseg and hseg != segment_id)
    prev = previous_terms or {}
    comparable = not cross_day or bool(prev.get("compatible", False))
    ht = (prev.get("terms") or {}) if cross_day else current_terms
    hist = (
        tape.snapshot(
            pd.Timestamp(target),
            hseg,
            age,
            tick_size=ht.get("tick_size"),
            multiplier=ht.get("multiplier"),
        )
        if target is not None
        else None
    )
    out = {
        "window_minutes": int(minutes),
        "history_target_ns": target,
        "history_segment_id": hseg,
        "cross_session": cross_session,
        "cross_day": cross_day,
        "terms_comparable": comparable,
        "current_source_time_ns": cur.get("source_time_ns"),
        "history_source_time_ns": hist.get("source_time_ns") if hist else None,
        "current_endpoint_age_seconds": cur.get("age_seconds"),
        "history_endpoint_age_seconds": hist.get("age_seconds") if hist else None,
        "current_source_key": cur.get("source_key"),
        "history_source_key": hist.get("source_key") if hist else None,
        "actual_interval_seconds": None,
        "volume_increment": None,
        "volume_observed_increment": None,
        "volume_valid": False,
        "volume_status": "missing",
        "retained_time_groups": 0,
        "volume_interval_error_seconds": None,
    }
    reasons = []
    if target is None:
        reasons.append("calendar_history_unavailable")
    if not comparable:
        reasons.append("historical_terms_not_comparable:" + str(prev.get("reason", "unknown")))
    ci = cur.get("source_index", -1)
    hi = hist.get("source_index", -1) if hist else -1
    distinct = (
        ci is not None
        and hi is not None
        and ci >= 0
        and hi >= 0
        and ci != hi
        and cur.get("source_key") != (hist.get("source_key") if hist else None)
    )
    if not distinct:
        reasons.append("missing_or_reused_endpoint")
    source_compatible = True
    if distinct and "source_regime" in tape.frame:
        source_compatible = str(tape.frame.iloc[ci]["source_regime"]) == str(
            tape.frame.iloc[hi]["source_regime"]
        )
        if not source_compatible:
            reasons.append("endpoint_record_regime_changed")
    names = {
        "spread_ticks": "delta_spread_ticks",
        "relative_spread": "delta_relative_spread",
        "depth": "delta_depth",
        "imbalance": "delta_imbalance",
    }
    for field, key in names.items():
        a = cur.get(field)
        b = hist.get(field) if hist else None
        good = (
            distinct
            and comparable
            and source_compatible
            and a is not None
            and b is not None
            and np.isfinite(a)
            and np.isfinite(b)
        )
        out[key] = float(a - b) if good else None
        out[key + "_valid"] = bool(good)
    if distinct:
        out["actual_interval_seconds"] = (int(cur["source_time_ns"]) - int(hist["source_time_ns"])) / NS
        out["volume_interval_error_seconds"] = out["actual_interval_seconds"] - minutes * 60
    start, end = bounds(segment_id)
    effective = min(ns(at), end, ns(cutoff) if cutoff is not None else ns(at))
    left = effective - int(minutes * 60 * NS)
    lo = int(np.searchsorted(tape.times, max(left, start), side="right"))
    right = int(np.searchsorted(tape.times, effective, side="right"))
    # A count of retained timestamp groups, not executions; input availability is attached by the runner.
    out["retained_time_groups"] = max(0, right - lo)
    v_reasons = []
    if distinct and comparable and source_compatible:
        a = cur.get("volume")
        b = hist.get("volume") if hist else None
        finite = (
            a is not None and b is not None and np.isfinite(a) and np.isfinite(b) and a >= 0 and b >= 0
        )
        if finite:
            out["volume_observed_increment"] = float(a - b)
        else:
            v_reasons.append("invalid_counter_endpoint")
        if (
            cur.get("age_seconds") is None
            or cur["age_seconds"] > 60
            or not hist
            or hist.get("age_seconds") is None
            or hist["age_seconds"] > 60
        ):
            v_reasons.append("counter_endpoint_stale")
        if cross_session:
            v_reasons.append("counter_window_crosses_session")
        if effective - start < minutes * 60 * NS:
            v_reasons.append("full_counter_window_not_elapsed")
        if hi >= ci:
            v_reasons.append("counter_time_not_increasing")
        if hi < ci:
            # Counter validity is independent of bid/ask/size validity and OFI gap limits.
            cache = getattr(tape, "_counter_cache", None)
            if cache is None:
                vv = tape.frame["volume"].to_numpy(dtype=float)
                invalid = ~np.isfinite(vv) | (vv < 0)
                decreases = np.r_[False, np.diff(vv) < 0]
                ids = (
                    tape.frame["source_id"].astype(str).to_numpy()
                    if "source_id" in tape.frame
                    else tape.frame["source_regime"].astype(str).to_numpy()
                )
                regimes = tape.frame["source_regime"].astype(str).to_numpy()
                changes = np.r_[False, (ids[1:] != ids[:-1]) | (regimes[1:] != regimes[:-1])]
                cache = {
                    k: np.r_[0, np.cumsum(v, dtype=np.int64)]
                    for k, v in [("invalid", invalid), ("decrease", decreases), ("source", changes)]
                }
                tape._counter_cache = cache
            if cache["invalid"][ci + 1] - cache["invalid"][hi] > 0:
                v_reasons.append("invalid_or_conflicting_counter_inside")
            if cache["decrease"][ci + 1] - cache["decrease"][hi + 1] > 0:
                v_reasons.append("counter_decrease_or_reset")
            if cache["source"][ci + 1] - cache["source"][hi + 1] > 0:
                v_reasons.append("counter_source_changed")
        if finite and a < b:
            v_reasons.append("negative_counter_increment")
        if finite and not v_reasons:
            out["volume_increment"] = float(a - b)
            out["volume_valid"] = True
            out["volume_status"] = "usable"
        elif finite:
            out["volume_status"] = "partial"
    else:
        v_reasons.append("counter_endpoints_unavailable_or_incomparable")
    out["volume_reasons_json"] = json.dumps(sorted(set(v_reasons)), ensure_ascii=False)
    out["reasons_json"] = json.dumps(sorted(set(reasons)), ensure_ascii=False)
    return out


class FlowIndex:
    """Prefix sums on original adjacent timestamp groups; invalid groups stay in place."""

    def __init__(self, tape):
        self.tape = tape
        self.t = tape.times
        f = tape.frame
        n = len(f)
        self.gaps = {}
        self._frac = {}
        self.start = np.r_[self.t[:1], self.t[:-1]] if n else np.array([], dtype=np.int64)
        self.dt = self.t - self.start
        vals = {k: f[k].to_numpy(dtype=float) for k in BOOK}
        b, a, qb, qa = [vals[k] for k in BOOK]

        def prev(v):
            return np.r_[v[:1], v[:-1]] if len(v) else v

        pb, pa, pqb, pqa = map(prev, [b, a, qb, qa])
        self.B = np.where(b > pb, qb, np.where(b < pb, -pqb, qb - pqb))
        self.A = np.where(a < pa, -qa, np.where(a > pa, pqa, pqa - qa))
        self.e = self.B + self.A
        now = (
            np.isfinite(b)
            & np.isfinite(a)
            & np.isfinite(qb)
            & np.isfinite(qa)
            & (b > 0)
            & (a > 0)
            & (b <= a)
            & (qb > 0)
            & (qa > 0)
        )
        book_ok = now & prev(now)
        seg = f["segment_id"].astype(str).to_numpy()
        same = (seg == prev(seg)) & np.array([x.endswith(("-AM", "-PM")) for x in seg], dtype=bool)
        src = (
            f["source_id"].astype(str).to_numpy()
            if "source_id" in f
            else f["source_regime"].astype(str).to_numpy()
        )
        regime = f["source_regime"].astype(str).to_numpy()
        source_ok = (src == prev(src)) & (regime == prev(regime))
        identities = f["source_key"].astype(str).to_numpy()
        distinct_identity = identities != prev(identities)
        conflict = np.zeros(n, dtype=bool)
        for k in BOOK:
            if k + "_conflict" in f:
                conflict |= f[k + "_conflict"].to_numpy(dtype=bool)
        conflict = conflict | prev(conflict)
        self.base = book_ok & same & source_ok & ~conflict & distinct_identity & (self.dt > 0)
        self.reason_masks = {
            "invalid_book": ~book_ok,
            "session_break": ~same,
            "source_change": ~source_ok,
            "book_conflict": conflict,
            "reused_source_identity": ~distinct_identity,
        }
        for gap in (30, 60, 120):
            self._prepare(gap)

    def _prepare(self, gap):
        if gap in self.gaps:
            return self.gaps[gap]
        valid = self.base & (self.dt <= gap * NS)
        idx = np.flatnonzero(valid)
        vstart = self.start[idx]
        vend = self.t[idx]
        durations = self.dt[idx]
        gaps = vstart[1:] - vend[:-1]
        pos = np.flatnonzero(gaps > 0) + 1
        data = {
            "indices": idx,
            "start": vstart,
            "end": vend,
            "duration": np.r_[np.int64(0), np.cumsum(durations, dtype=np.int64)],
            "net": np.r_[0.0, np.cumsum(self.e[idx])],
            "abs_net": np.r_[0.0, np.cumsum(abs(self.e[idx]))],
            "abs_side": np.r_[0.0, np.cumsum(abs(self.B[idx]) + abs(self.A[idx]))],
            "positive_gap_positions": pos,
            "positive_gap_durations": gaps[pos - 1],
            "reason_prefix": {
                k: np.r_[0, np.cumsum(v, dtype=np.int64)]
                for k, v in {**self.reason_masks, "gap_too_long": self.dt > gap * NS}.items()
            },
        }
        self.gaps[gap] = data
        return data

    def window(self, at, segment_id, minutes, gap_seconds=60, support_fraction=0.8, cutoff=None):
        at_ns = ns(at)
        segstart, segend = bounds(segment_id)
        invalid_query = not segstart <= at_ns <= segend + NS
        end = min(at_ns, segend, ns(cutoff) if cutoff is not None else at_ns)
        width = int(minutes * 60 * NS)
        left = end - width
        data = self._prepare(gap_seconds)
        # An edge belongs only if BOTH endpoints are inside the nominal window and current segment.
        first = int(np.searchsorted(self.t, max(left, segstart), side="left")) + 1
        last = int(np.searchsorted(self.t, end, side="right"))
        last = max(first, last)
        if invalid_query:
            first = last = 0
        l = int(np.searchsorted(data["indices"], first, side="left"))
        r = int(np.searchsorted(data["indices"], last, side="left"))
        count = r - l
        full = end - segstart >= width
        support_ns = int(data["duration"][r] - data["duration"][l])
        ratio = support_ns / width
        out = {
            "window_minutes": int(minutes),
            "gap_seconds": int(gap_seconds),
            "support_threshold": float(support_fraction),
            "window_left_ns": left,
            "window_right_ns": end,
            "asof_ns": at_ns,
            "full_window_elapsed": bool(full),
            "eligible_edges": int(count),
            "support_seconds": support_ns / NS,
            "support_fraction": ratio,
            "net_ofi": None,
            "abs_net_contributions": None,
            "abs_side_contributions": None,
            "first_source_time_ns": None,
            "last_source_time_ns": None,
            "tail_age_seconds": None,
            "head_gap_seconds": None,
            "tail_gap_seconds": None,
            "max_unsupported_seconds": minutes * 60.0,
            "proxy_usable": False,
            "observed_status": "missing",
            "reason": "no_eligible_edges",
        }
        if invalid_query:
            out.update(
                full_window_elapsed=False,
                reason="query_outside_requested_segment",
                invalid_edge_counts_json="{}",
                left_boundary_crossing_edge=False,
            )
            return out
        invalid = {
            k: int(v[min(last, len(v) - 1)] - v[min(first, len(v) - 1)])
            for k, v in data["reason_prefix"].items()
        }
        out["invalid_edge_counts_json"] = json.dumps(invalid, separators=(",", ":"))
        # Excluded first edge may cross the left boundary; it must never be apportioned.
        boundary_index = int(np.searchsorted(self.t, max(left, segstart), side="left"))
        out["left_boundary_crossing_edge"] = bool(
            0 < boundary_index < len(self.t)
            and self.start[boundary_index] < max(left, segstart) < self.t[boundary_index] <= end
        )
        if not count:
            return out
        fst = int(data["start"][l])
        lst = int(data["end"][r - 1])
        tail = end - lst
        head = fst - left
        pos = data["positive_gap_positions"]
        a = int(np.searchsorted(pos, l + 1))
        b = int(np.searchsorted(pos, r))
        inner = int(np.max(data["positive_gap_durations"][a:b])) if b > a else 0
        # Prefix cancellation can occur only at normal floating arithmetic precision; raw values remain unrounded.
        out.update(
            {
                "net_ofi": float(data["net"][r] - data["net"][l]),
                "abs_net_contributions": float(data["abs_net"][r] - data["abs_net"][l]),
                "abs_side_contributions": float(data["abs_side"][r] - data["abs_side"][l]),
                "first_source_time_ns": fst,
                "last_source_time_ns": lst,
                "tail_age_seconds": tail / NS,
                "head_gap_seconds": head / NS,
                "tail_gap_seconds": tail / NS,
                "max_unsupported_seconds": max(head, tail, inner) / NS,
            }
        )
        if support_fraction not in self._frac:
            self._frac[support_fraction] = Fraction(str(support_fraction))
        frac = self._frac[support_fraction]
        enough = support_ns * frac.denominator >= width * frac.numerator
        reasons = []
        if not full:
            reasons.append("full_window_not_elapsed")
        if not enough:
            reasons.append("insufficient_time_support")
        if tail > 60 * NS:
            reasons.append("stale_last_eligible_edge")
        usable = not reasons
        out["proxy_usable"] = usable
        out["observed_status"] = "usable" if usable else "partial"
        out["reason"] = "ok" if usable else "|".join(reasons)
        return out
