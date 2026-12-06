"""HD native-minute price admission and adjacent-return primitives.

This module has no training, RV aggregation, standardisation or order execution.
Records are supplied by the caller. Full bars become research-visible at the
later of bar_end + 1 second and an observed actual arrival timestamp. All naive
timestamps mean Asia/Shanghai civil time. A snapshot never exposes future rows,
including future quality flags, source identities or late-arrival diagnostics.
"""

from collections import defaultdict, OrderedDict
from datetime import date, datetime, time, timedelta, timezone
import json
import math

VERSION = "HD-PRICE-CONVENTIONS-20261002-v1"
PRODUCTS = {
    **{p: p for p in ("510050", "510300", "510500", "588000", "588080", "159915", "159919", "159922")},
    "IO": "000300",
    "HO": "000016",
    "MO": "000852",
}
SHANGHAI = timezone(timedelta(hours=8))
RESEARCH_DELAY_SECONDS = 1


def _null(value):
    if value is None or type(value).__name__ in ("NaTType", "NAType"):
        return True
    try:
        return bool(value != value)
    except (TypeError, ValueError):
        return False


def _dt(value):
    if _null(value):
        raise ValueError("Missing timestamp")
    result = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    if result.tzinfo is not None:
        result = result.astimezone(SHANGHAI).replace(tzinfo=None)
    return result


def _day(value):
    if isinstance(value, datetime):
        return _dt(value).date()
    return value if isinstance(value, date) else date.fromisoformat(str(value))


def _bool_flag(value):
    if _null(value):
        return None
    if isinstance(value, str):
        return {"true": True, "false": False, "1": True, "0": False}.get(value.lower())
    if value in (True, False, 0, 1):
        return bool(value)
    return None


def _records(value):
    if value is None:
        return []
    if hasattr(value, "to_pylist"):
        return value.to_pylist()
    if hasattr(value, "to_dict"):
        return value.to_dict("records")
    return list(value)


def bar_segment(stamp):
    """Session of an end-stamped complete one-minute bar, not order permission."""
    if stamp.second or stamp.microsecond or getattr(stamp, "nanosecond", 0):
        return None
    if time(9, 31) <= stamp.time() <= time(11, 30):
        return "AM"
    if time(13, 1) <= stamp.time() <= time(15, 0):
        return "PM"
    return None


def standard_bar_ends(trade_date):
    day = _day(trade_date)
    return [
        datetime.combine(day, origin) + timedelta(minutes=i)
        for origin in (time(9, 30), time(13, 0))
        for i in range(1, 121)
    ]


def _quality(row, product, stamp):
    if str(row.get("product_id")) != product:
        return "product_identity_mismatch"
    if str(row.get("underlying_id")) != PRODUCTS[product]:
        return "underlying_identity_mismatch"
    try:
        if _day(row.get("trade_date")) != stamp.date():
            return "trade_date_mismatch"
    except (ValueError, TypeError):
        return "trade_date_invalid"
    if bar_segment(stamp) is None:
        return "not_standard_minute_end"
    for name in ("datetime_date_valid", "standard_session_minute", "on_minute_grid"):
        if _bool_flag(row.get(name)) is False:
            return name + "_false"
    if row.get("time_semantics") not in (None, "minute_end_vendor_event_time"):
        return "time_semantics_not_admitted"
    if row.get("value_semantics") not in (None, "underlying_ohlc"):
        return "value_semantics_not_admitted"
    for name in ("known_adjustment_anomaly", "terms_anomaly", "known_adjustment_or_terms_conflict"):
        if _bool_flag(row.get(name)) is True:
            return "known_adjustment_or_terms_anomaly"
    adjustment = row.get("adjustment_status")
    if not _null(adjustment) and adjustment not in ("unknown", "unadjusted"):
        return "price_adjustment_basis_not_admitted"
    attrs = row.get("source_attributes_json")
    if _null(attrs):
        attrs = {}
    try:
        attrs = json.loads(attrs) if isinstance(attrs, str) else attrs
    except (TypeError, ValueError):
        return "source_attributes_unreadable"
    if not isinstance(attrs, dict):
        return "source_attributes_unreadable"
    if any(
        _bool_flag(x) is False
        for x in (row.get("is_analysis_eligible"), attrs.get("is_analysis_eligible"))
    ):
        return "source_price_ineligible"
    try:
        o, h, low, c = (float(row[k]) for k in ("open", "high", "low", "close"))
        if not all(math.isfinite(x) and x > 0 for x in (o, h, low, c)):
            return "invalid_ohlc"
        if not low <= min(o, c) <= max(o, c) <= h:
            return "invalid_ohlc_envelope"
    except (KeyError, TypeError, ValueError):
        return "invalid_ohlc"
    if _bool_flag(row.get("price_valid")) is False:
        return "price_flag_invalid"
    return None


class MinutePriceFeed:
    """Immutable supplied archive queried point-in-time.

    `source_basis_map` may join different files only when a caller has separately
    established compatible price bases. Omitting it never invents such evidence.
    An unbridged source change loses just the connecting return, not the bars.
    Untimed records are held in `offline_quarantine`, never included in snapshots.
    """

    def __init__(self, product_id, minute_rows, conflict_rows=(), source_basis_map=None):
        self.product_id = str(product_id)
        if self.product_id not in PRODUCTS:
            raise ValueError("Unknown option product: " + self.product_id)
        self.underlying_id = PRODUCTS[self.product_id]
        self.source_basis_map = dict(source_basis_map or {})
        if any(not str(k) or not isinstance(v, str) or not v for k, v in self.source_basis_map.items()):
            raise ValueError("Source basis groups require nonempty string values")
        self._events = []
        self.offline_quarantine = []
        for conflict, rows in ((False, minute_rows), (True, conflict_rows)):
            for original in _records(rows):
                row = dict(original)
                try:
                    stamp = _dt(row["bar_end"])
                    actual = None if _null(row.get("available_at")) else _dt(row["available_at"])
                except (ValueError, TypeError, KeyError, OverflowError):
                    self.offline_quarantine.append(
                        {
                            "reason": "unresolvable_event_or_arrival_time",
                            "source_id": row.get("source_id"),
                            "source_row": row.get("source_row"),
                            "diagnostic_only_not_policy_input": True,
                        }
                    )
                    continue
                known = stamp + timedelta(seconds=RESEARCH_DELAY_SECONDS)
                if actual is not None:
                    known = max(known, actual)
                source = None if _null(row.get("source_id")) else str(row["source_id"])
                basis = self.source_basis_map.get(source, "source:" + source if source else None)
                reason = _quality(row, self.product_id, stamp)
                if conflict:
                    reason = "declared_numerical_conflict"
                self._events.append(
                    {
                        "bar_end": stamp,
                        "research_available_at": known,
                        "actual_available_at": actual,
                        "availability_basis": (
                            "max_bar_end_plus_1s_and_actual_arrival"
                            if actual is not None
                            else "research_bar_end_plus_1s_actual_arrival_unknown"
                        ),
                        "product_id": self.product_id,
                        "underlying_id": self.underlying_id,
                        "source_id": source,
                        "source_row": None if _null(row.get("source_row")) else row["source_row"],
                        "source_price_basis": basis,
                        "adjustment_status": (
                            "unknown"
                            if _null(row.get("adjustment_status"))
                            else row["adjustment_status"]
                        ),
                        "reason": reason,
                        "status": "rejected" if reason else "usable",
                        "price": None if reason else float(row["close"]),
                        "is_declared_conflict": conflict,
                        # Only used for resolving identical repeated visible records.
                        "_ohlc": tuple(str(row.get(k)) for k in ("open", "high", "low", "close")),
                    }
                )
        self._events.sort(key=lambda e: (e["research_available_at"], e["bar_end"]))

    def _visible(self, as_of, day=None):
        groups = defaultdict(list)
        for event in self._events:
            if event["research_available_at"] > as_of:
                break
            if day is None or event["bar_end"].date() == day:
                groups[event["bar_end"]].append(event)
        return groups

    @staticmethod
    def _resolve(events):
        # Metadata of a later, not-yet-visible duplicate never participates.
        first = events[0]
        base = {k: v for k, v in first.items() if not k.startswith("_")}
        if any(e["is_declared_conflict"] for e in events):
            base.update(status="rejected", reason="declared_numerical_conflict", price=None)
        elif len(events) > 1 and any(e != first for e in events[1:]):
            base.update(status="rejected", reason="duplicate_observation_unresolved", price=None)
        base["visible_source_members"] = [
            {
                "source_id": e["source_id"],
                "source_row": e["source_row"],
                "research_available_at": e["research_available_at"],
            }
            for e in events
        ]
        # Preserve the first time at which rejection was knowable, even if its
        # current explanation also includes a subsequently observed duplicate.
        if base["status"] == "rejected" and len(events) > 1:
            rejection_times = [e["research_available_at"] for e in events if e["status"] == "rejected"]
            if any(e != first for e in events[1:]):
                rejection_times.append(
                    next(e["research_available_at"] for e in events[1:] if e != first)
                )
            base["research_available_at"] = min(rejection_times)
        return base

    def snapshot(self, trade_date, as_of):
        day, now = _day(trade_date), _dt(as_of)
        groups = self._visible(now, day)
        points = []
        grid = [
            t for t in standard_bar_ends(day) if t + timedelta(seconds=RESEARCH_DELAY_SECONDS) <= now
        ]
        for stamp in grid:
            point = (
                self._resolve(groups[stamp])
                if stamp in groups
                else dict(
                    product_id=self.product_id,
                    underlying_id=self.underlying_id,
                    bar_end=stamp,
                    status="missing",
                    reason="no_observation_available",
                    price=None,
                    source_id=None,
                    source_row=None,
                    research_available_at=None,
                    actual_available_at=None,
                    source_price_basis=None,
                    adjustment_status=None,
                )
            )
            point["segment"] = bar_segment(stamp)
            points.append(point)
        by_time = {p["bar_end"]: p for p in points}
        returns = []
        for right in points:
            end = right["bar_end"]
            start = end - timedelta(minutes=1)
            left = by_time.get(start)
            reason = None
            if left is None or bar_segment(start) != right["segment"]:
                reason = "session_start"
            elif "missing" in (left["status"], right["status"]):
                reason = "missing_endpoint"
            elif left["status"] != "usable" or right["status"] != "usable":
                reason = "rejected_endpoint"
            elif not left["source_price_basis"] or not right["source_price_basis"]:
                reason = "source_basis_unknown"
            elif left["source_price_basis"] != right["source_price_basis"]:
                reason = "unverified_source_boundary"
            elif left["adjustment_status"] != right["adjustment_status"]:
                reason = "adjustment_basis_changed"
            result = dict(
                interval_start=start,
                interval_end=end,
                segment=right["segment"],
                product_id=self.product_id,
                underlying_id=self.underlying_id,
                interval_seconds=60,
                status="unavailable" if reason else "usable",
                reason=reason,
                value=None,
                known_at=None,
            )
            if not reason:
                # Difference of logs avoids overflow of a/b at extreme positive prices.
                result.update(
                    value=math.log(right["price"]) - math.log(left["price"]),
                    known_at=max(left["research_available_at"], right["research_available_at"]),
                    left_price=left["price"],
                    right_price=right["price"],
                    left_source_id=left["source_id"],
                    right_source_id=right["source_id"],
                    left_source_row=left["source_row"],
                    right_source_row=right["source_row"],
                )
            returns.append(result)
        rejected_events = [
            self._resolve(group)
            for stamp, group in sorted(groups.items())
            if bar_segment(stamp) is None
        ]
        return dict(
            version=VERSION,
            product_id=self.product_id,
            underlying_id=self.underlying_id,
            trade_date=day,
            as_of=now,
            timezone="Asia/Shanghai",
            price_field="native_minute_close",
            actual_receipt_certified=False,
            adjustment_certified=False,
            points=points,
            returns=returns,
            visible_off_grid_events=rejected_events,
            return_semantics="adjacent_native_60s_close_log_return_not_frozen_RV_feature",
        )

    def latest_reference(self, as_of, max_age_seconds=300):
        """Current research price; separate from the historical return tape.

        The default 300 seconds inherits the existing ATM engineering basis. It
        is never permission to turn a stale quote into a new one-minute return.
        This interface does not alter the already-tested episode/ATM adapter.
        """
        if not math.isfinite(max_age_seconds) or max_age_seconds < 0:
            raise ValueError("Age limit must be finite and nonnegative")
        now = _dt(as_of)
        current_segment = (
            "AM"
            if time(9, 30) <= now.time() < time(11, 30)
            else "PM" if time(13, 0) <= now.time() < time(15, 0) else None
        )
        base = dict(
            version=VERSION,
            product_id=self.product_id,
            underlying_id=self.underlying_id,
            as_of=now,
            status="unavailable",
            price=None,
            age_limit_seconds=max_age_seconds,
            formal_causal_certification=False,
        )
        if not current_segment:
            return dict(base, reason="outside_trading_segment")
        groups = self._visible(now)
        if not groups:
            return dict(base, reason="no_observation_available")
        point = self._resolve(groups[max(groups)])
        stamp = point["bar_end"]
        base.update(
            bar_end=stamp,
            age_seconds=(now - stamp).total_seconds(),
            source_id=point["source_id"],
            source_row=point["source_row"],
        )
        if point["status"] != "usable":
            return dict(base, reason=point["reason"])
        if stamp.date() != now.date() or bar_segment(stamp) != current_segment:
            return dict(base, reason="not_current_trading_segment")
        if base["age_seconds"] > max_age_seconds:
            return dict(base, reason="underlying_stale")
        base.update(
            status="usable_research_reference",
            reason=None,
            price=point["price"],
            research_available_at=point["research_available_at"],
            actual_available_at=point["actual_available_at"],
            availability_basis=point["availability_basis"],
            adjustment_status=point["adjustment_status"],
            price_field="native_minute_close",
        )
        return base


class HDPriceInputDataset:
    """Connect the existing day reader to the price feed; cache feed, not snapshots."""

    def __init__(self, dataset_root, source_basis_map=None, max_cached_days=16):
        from .minute_data import HDMinuteDataset

        self.dataset = HDMinuteDataset(dataset_root)
        if self.dataset.products != PRODUCTS:
            raise ValueError("Dataset product mapping differs from the price-input contract")
        self.source_basis_map = source_basis_map
        if (
            not isinstance(max_cached_days, int)
            or isinstance(max_cached_days, bool)
            or max_cached_days < 1
        ):
            raise ValueError("max_cached_days must be a positive integer")
        self.max_cached_days = max_cached_days
        self._feeds = OrderedDict()

    def feed(self, product_id, trade_date):
        day = _day(trade_date).isoformat()
        key = (product_id, day)
        if key not in self._feeds:
            self._feeds[key] = MinutePriceFeed(
                product_id,
                self.dataset.load_day(product_id, day),
                self.dataset.load_conflicts(product_id, day),
                self.source_basis_map,
            )
            if len(self._feeds) > self.max_cached_days:
                self._feeds.popitem(last=False)
        self._feeds.move_to_end(key)
        return self._feeds[key]

    def snapshot(self, product_id, trade_date, as_of):
        return self.feed(product_id, trade_date).snapshot(trade_date, as_of)

    def clear_cache(self):
        self._feeds.clear()
