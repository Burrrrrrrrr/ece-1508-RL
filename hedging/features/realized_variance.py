"""Causal historical-return state features for HD, without forecasting or trading.

The provider owns immutable MinutePriceFeed archives. Every query uses only the
visible event prefix. Cache keys include that prefix, so querying a later time
first cannot alter a subsequent earlier query. Metadata remain outside the
explicit numeric observation adapter.
"""

from bisect import bisect_right
from collections import Counter, OrderedDict
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from pathlib import Path
import json
import math

HERE = Path(__file__).resolve().parent
from .prices import PRODUCTS, _day, _dt, standard_bar_ends

VERSION = "HD-RV-FEATURES-20261003-v1"
POLICY = json.loads((HERE / "policy.json").read_text(encoding="utf-8"))
EXCHANGE = {
    **dict.fromkeys(["510050", "510300", "510500", "588000", "588080"], "XSHG"),
    **dict.fromkeys(["159915", "159919", "159922"], "XSHE"),
    **dict.fromkeys(["IO", "MO", "HO"], "CFFEX"),
}
FEATURE_NAMES = (
    "return_15_bp",
    "return_60_bp",
    "log_intensity_15",
    "log_intensity_60",
    "downside_share_15",
    "downside_share_60",
    "background_1",
    "background_5",
    "background_22",
    "reopening_AM_bp",
    "reopening_PM_bp",
)


def load_trading_days(product_id, end="2024-12-19", calendar_dir=None):
    """Past session dates from already-reviewed annual exchange holiday evidence.

    Extends the prior option-associated calendar backwards within supported
    evidence. For pre-2019-12-23 equity-index history, use the independently
    sourced and identical SSE/SZSE sessions, not an invented full-year CFFEX
    calendar. This is an underlying-observation calendar, not execution dates.
    It never infers sessions from the existence of prices.
    """
    ex = EXCHANGE[product_id]
    folder = Path(calendar_dir) if calendar_dir is not None else HERE / "calendars"
    names = {
        "XSHG": ["sse_2015_2019_sources.json", "sse_2020_2024_sources.json"],
        "XSHE": ["szse_2019_2024_sources.json"],
        "CFFEX": ["cffex_2019_2024_sources.json"],
    }[ex]
    years = {}
    for name in names:
        source = json.loads((folder / name).read_text(encoding="utf-8-sig"))
        if source["exchange"] != ex:
            raise ValueError("Calendar source exchange mismatch")
        for year in source["years"]:
            years[year["year"]] = year
    stop = _day(end)
    if stop.year not in years:
        raise ValueError("No reviewed exchange calendar for requested end year")
    dates = []
    for year in range(min(years), stop.year + 1):
        if year not in years:
            raise ValueError("Calendar has an unsupported internal year")
        closed = set()
        for interval in years[year]["closed_intervals"]:
            first, last = _day(interval["start"]), _day(interval["end"])
            closed.update(first + timedelta(days=i) for i in range((last - first).days + 1))
        year_start = date(year, 1, 1)
        covered_start = _day(years[year].get("coverage_start", year_start.isoformat()))
        covered_end = _day(years[year].get("coverage_end", date(year, 12, 31).isoformat()))
        if covered_start > year_start and ex == "CFFEX" and year == 2019:
            prefix_end = min(stop, covered_start - timedelta(days=1))
            sse = [d for d in load_trading_days("510050", prefix_end, folder) if d.year == year]
            szse = [d for d in load_trading_days("159919", prefix_end, folder) if d.year == year]
            if sse != szse:
                raise ValueError("Equity-index prehistory calendars disagree")
            dates.extend(sse)
        d = covered_start
        while d.year == year and d <= stop:
            if d <= covered_end and d.weekday() < 5 and d not in closed:
                dates.append(d)
            d += timedelta(days=1)
    return dates


def _expected_return(stamp):
    return stamp.time() not in (time(9, 31), time(13, 1))


@lru_cache(maxsize=256)
def _grid(day):
    return tuple(standard_bar_ends(day))


def _aggregate(endpoints, returns, floor, latest_required):
    usable = []
    missing = Counter()
    longest = run = 0
    for endpoint in endpoints:
        item = returns.get(endpoint)
        if item and item["status"] == "usable":
            usable.append(item["value"])
            run = 0
        else:
            run += 1
            longest = max(longest, run)
            missing[(item or {}).get("reason") or "no_observation_available"] += 1
    expected, count = len(endpoints), len(usable)
    coverage = count / expected if expected else 0.0
    latest = bool(endpoints and returns.get(endpoints[-1], {}).get("status") == "usable")
    reasons = []
    # A tiny arithmetic tolerance only prevents binary representation turning
    # mathematically integral thresholds into one extra observation.
    minimum = math.ceil(floor * expected - 1e-12)
    if not expected:
        reasons.append("no_expected_returns")
    if not count or count < minimum:
        reasons.append("insufficient_coverage")
    if longest > POLICY["max_consecutive_missing_returns"]:
        reasons.append("consecutive_missing_exceeded")
    if latest_required and not latest:
        reasons.append("latest_expected_return_unavailable")
    complete = bool(expected and count == expected)
    valid = not reasons
    minus = math.fsum(r * r for r in usable if r < 0)
    plus = math.fsum(r * r for r in usable if r >= 0)
    observed = minus + plus
    intensity = observed / count if valid else None
    return dict(
        expected_count=expected,
        valid_count=count,
        coverage=coverage,
        minimum_valid_count=minimum,
        longest_missing=longest,
        latest_expected_valid=latest,
        complete=complete,
        volatility_valid=valid,
        return_valid=complete,
        rv_observed=observed,
        rv_complete=observed if complete else None,
        rs_minus_observed=minus,
        rs_plus_observed=plus,
        intensity=intensity,
        log_intensity=math.log1p(POLICY["squared_basis_point_scale"] * intensity) if valid else None,
        downside_share=(minus / observed if observed > 0 else 0.5) if valid else None,
        regular_return_bp=1e4 * math.fsum(usable) if complete else None,
        failure_reasons=reasons,
        unavailable_reasons=dict(missing),
        expected_endpoints=endpoints,
        window_start=endpoints[0] if endpoints else None,
        window_end=endpoints[-1] if endpoints else None,
    )


class RVFeatureEngine:
    """One product, fixed calendar, immutable source and point-in-time queries.

    provider.feed(product_id, date_iso) must return MinutePriceFeed. Cross-day
    evidence is optional and must itself be visible by the query time; its schema
    is specified in policy.json. Empty evidence never certifies ETF adjustments.
    """

    def __init__(self, product_id, provider, trading_days, cross_day_basis_evidence=()):
        if product_id not in PRODUCTS:
            raise ValueError("Unknown product")
        self.product_id = product_id
        self.provider = provider
        self.days = [_day(d) for d in trading_days]
        if self.days != sorted(set(self.days)) or not self.days:
            raise ValueError("Calendar must be nonempty, unique and ordered")
        self.positions = {d: i for i, d in enumerate(self.days)}
        self.evidence = [dict(e, known_at=_dt(e["known_at"])) for e in cross_day_basis_evidence]
        self._feeds, self._views, self._daily = OrderedDict(), OrderedDict(), OrderedDict()
        self._feed_times = {}

    def _feed(self, day):
        if day not in self._feeds:
            feed = self.provider.feed(self.product_id, day.isoformat())
            self._feeds[day] = feed
            self._feed_times[day] = [
                e["research_available_at"] for e in feed._events if e["bar_end"].date() == day
            ]
            if len(self._feeds) > 48:
                old, _ = self._feeds.popitem(last=False)
                self._feed_times.pop(old)
                # The provider may return a newly loaded immutable feed later.
                for cache in (self._views, self._daily):
                    for key in [k for k in cache if k[0] == old]:
                        del cache[key]
        self._feeds.move_to_end(day)
        return self._feeds[day]

    def _version(self, day, now):
        self._feed(day)
        grid = _grid(day)
        return (
            day,
            bisect_right(self._feed_times[day], now),
            bisect_right(grid, now - timedelta(seconds=1)),
        )

    @staticmethod
    def _put(cache, key, value, limit):
        cache[key] = value
        cache.move_to_end(key)
        if len(cache) > limit:
            cache.popitem(last=False)
        return value

    def _view(self, day, now):
        key = self._version(day, now)
        if key not in self._views:
            snapshot = self._feed(day).snapshot(day, now)
            self._put(
                self._views,
                key,
                {
                    "points": {p["bar_end"]: p for p in snapshot["points"]},
                    "returns": {r["interval_end"]: r for r in snapshot["returns"]},
                },
                32,
            )
        return self._views[key]

    def _require_calendar_day(self, day):
        if day not in self.positions:
            raise ValueError("Query date is outside the supplied trading calendar")

    def daily(self, trade_date, as_of):
        day, now = _day(trade_date), _dt(as_of)
        self._require_calendar_day(day)
        key = self._version(day, now)
        if key not in self._daily:
            endpoints = [t for t in _grid(day) if _expected_return(t)]
            item = _aggregate(
                endpoints, self._view(day, now)["returns"], POLICY["daily_coverage_floor"], False
            )
            if now < datetime.combine(day, time(15, 0, 1)):
                item = dict(
                    item,
                    volatility_valid=False,
                    return_valid=False,
                    intensity=None,
                    log_intensity=None,
                    downside_share=None,
                    regular_return_bp=None,
                    failure_reasons=item["failure_reasons"] + ["trading_day_not_complete"],
                )
            item["trade_date"] = day.isoformat()
            self._put(self._daily, key, item, 128)
        # Do not expose cache objects that a downstream caller could mutate.
        cached = self._daily[key]
        return dict(
            cached,
            expected_endpoints=list(cached["expected_endpoints"]),
            failure_reasons=list(cached["failure_reasons"]),
            unavailable_reasons=dict(cached["unavailable_reasons"]),
        )

    def _windows(self, day, now):
        position = self.positions[day]
        recent_days = self.days[max(0, position - 1) : position + 1]
        slots = [t for d in recent_days for t in _grid(d) if t + timedelta(seconds=1) <= now]
        output = {}
        for window in POLICY["rolling_minutes"]:
            selected = slots[-window:]
            endpoints = [t for t in selected if _expected_return(t)]
            returns = {}
            for d in sorted({t.date() for t in endpoints}):
                returns.update(self._view(d, now)["returns"])
            floor = POLICY["rolling_coverage_floors"][str(window)]
            item = _aggregate(endpoints, returns, floor, True)
            item.update(
                window_start=selected[0] if selected else None,
                window_end=selected[-1] if selected else None,
                requested_slots=window,
                actual_calendar_slots=len(selected),
                structural_exclusions=len(selected) - len(endpoints),
            )
            if len(selected) < window:
                item.update(
                    volatility_valid=False,
                    return_valid=False,
                    complete=False,
                    rv_complete=None,
                    intensity=None,
                    log_intensity=None,
                    downside_share=None,
                    regular_return_bp=None,
                )
                item["failure_reasons"].append("calendar_history_insufficient")
            output[str(window)] = item
        return output

    def _background(self, day, now):
        position = self.positions[day]
        prior = self.days[max(0, position - 22) : position]
        daily = {d: self.daily(d, now) for d in prior}
        result = {}
        for length in POLICY["background_days"]:
            dates = prior[-length:]
            items = [daily[d] for d in dates if daily[d]["volatility_valid"]]
            valid = len(items) >= POLICY["background_minimum_valid_days"][str(length)]
            # An incomplete calendar is not a calendar with proven missing data.
            reasons = []
            if len(dates) != length:
                reasons.append("calendar_history_insufficient")
            if not valid:
                reasons.append("insufficient_valid_days")
            valid = valid and len(dates) == length
            result[str(length)] = dict(
                value=math.fsum(i["log_intensity"] for i in items) / len(items) if valid else None,
                valid=valid,
                expected_days=length,
                valid_days=len(items),
                coverage=len(items) / length,
                dates=[d.isoformat() for d in dates],
                failure_reasons=reasons,
                day_details=[
                    dict(
                        day=d.isoformat(),
                        valid=daily[d]["volatility_valid"],
                        coverage=daily[d]["coverage"],
                        log_intensity=daily[d]["log_intensity"],
                        failure_reasons=daily[d]["failure_reasons"],
                    )
                    for d in dates
                ],
            )
        return result

    def _gap(self, day, now, segment):
        position = self.positions[day]
        right = datetime.combine(day, time(9, 31) if segment == "AM" else time(13, 1))
        left_day = self.days[position - 1] if segment == "AM" and position else day
        left = (
            datetime.combine(left_day, time(15))
            if segment == "AM"
            else datetime.combine(day, time(11, 30))
        )
        result = dict(
            value_bp=None,
            valid=False,
            reason=None,
            occurred=now >= right + timedelta(seconds=1),
            left_end=left if segment != "AM" or position else None,
            right_end=right,
            evidence_id=None,
        )
        if not result["occurred"]:
            return dict(result, reason="event_not_yet_observable")
        if segment == "AM" and not position:
            return dict(result, reason="calendar_history_insufficient")
        a = self._view(left_day, now)["points"].get(left)
        b = self._view(day, now)["points"].get(right)
        if not a or not b or a["status"] != "usable" or b["status"] != "usable":
            return dict(result, reason="fixed_endpoint_unavailable")
        if segment == "PM":
            if (
                not a["source_price_basis"]
                or a["source_price_basis"] != b["source_price_basis"]
                or a["adjustment_status"] != b["adjustment_status"]
            ):
                return dict(result, reason="intraday_price_basis_not_comparable")
        else:
            proof = next(
                (
                    e
                    for e in self.evidence
                    if e.get("product_id") == self.product_id
                    and e.get("left_date") == left_day.isoformat()
                    and e.get("right_date") == day.isoformat()
                    and e["known_at"] <= now
                    and e.get("left_source_id") == a["source_id"]
                    and e.get("right_source_id") == b["source_id"]
                    and e.get("basis_compatible") is True
                    and e.get("corporate_action_checked") is True
                    and e.get("evidence_id")
                ),
                None,
            )
            if not proof:
                return dict(result, reason="cross_day_basis_not_verified")
            result["evidence_id"] = proof["evidence_id"]
        return dict(
            result,
            valid=True,
            reason=None,
            value_bp=1e4 * (math.log(b["price"]) - math.log(a["price"])),
        )

    def snapshot(self, as_of):
        now = _dt(as_of)
        day = now.date()
        self._require_calendar_day(day)
        windows, background = self._windows(day, now), self._background(day, now)
        gaps = {s: self._gap(day, now, s) for s in ("AM", "PM")}
        features = {}
        for w in ("15", "60"):
            features["return_" + w + "_bp"] = windows[w]["regular_return_bp"]
            features["log_intensity_" + w] = windows[w]["log_intensity"]
            features["downside_share_" + w] = windows[w]["downside_share"]
        for w in ("1", "5", "22"):
            features["background_" + w] = background[w]["value"]
        for s in ("AM", "PM"):
            features["reopening_" + s + "_bp"] = gaps[s]["value_bp"]
        features = {name: features[name] for name in FEATURE_NAMES}
        masks = {name: value is not None for name, value in features.items()}
        coverages = {
            "15": windows["15"]["coverage"],
            "60": windows["60"]["coverage"],
            "days_5": background["5"]["coverage"],
            "days_22": background["22"]["coverage"],
        }
        return dict(
            version=VERSION,
            product_id=self.product_id,
            underlying_id=PRODUCTS[self.product_id],
            as_of=now,
            timezone="Asia/Shanghai",
            windows=windows,
            background=background,
            gaps=gaps,
            features=features,
            masks=masks,
            coverages=coverages,
            observation=dict(
                names=list(FEATURE_NAMES),
                values=[0.0 if features[n] is None else features[n] for n in FEATURE_NAMES],
                masks=[int(masks[n]) for n in FEATURE_NAMES],
                coverage_names=list(coverages),
                coverage_values=list(coverages.values()),
            ),
            scope="historical_underlying_return_observations_not_forecasts",
            actual_receipt_certified=False,
            cross_day_basis_assumed=False,
        )
