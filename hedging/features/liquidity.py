"""Frozen C4 minute-observation features and causal event prefixes.

No high-frequency interpolation, future event labels, or execution changes.
Input observations are explicit planned minute slots, including missing quotes.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import json
import math
import statistics

NS = 1_000_000_000
MINUTE = 60 * NS
FIELDS = ("spread", "depth")
FEATURES = (
    "spread_excess_ratio",
    "depth_shortfall_ratio",
    "spread_pullback_ticks",
    "depth_rebound_units",
)
VERSION = "HD-MICRO-C4-v1"


def _finite(x):
    return (
        x is not None and isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
    )


def _canonical(value):
    if value is None or value == "":
        return None
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def _identity(row):
    key = row.get("source_key")
    if (
        key is None
        or key == ""
        or row.get("source_identity_known") is False
        or str(key).startswith("unidentified@")
    ):
        return None
    return str(key)


def _value(row, field):
    return row.get("spread_ticks" if field == "spread" else "depth")


def _qualification(row, field):
    reasons = []
    value = _value(row, field)
    if not row.get("calendar_slot_known", True):
        reasons.append("calendar_slot_unknown")
    if not row.get(field + "_valid", False):
        reasons.append("current_field_input_invalid")
    if not _finite(value) or (
        value < 0 if field == "spread" and _finite(value) else (value <= 0 if _finite(value) else True)
    ):
        reasons.append("invalid_field_value")
    source = row.get("source_time_ns")
    age = row.get("age_seconds")
    if source is None or not isinstance(source, int):
        reasons.append("source_time_unknown")
    else:
        actual = (row["asof_ns"] - source) / NS
        if not 0 <= actual <= 60:
            reasons.append("source_age_outside_60_seconds")
    if not _finite(age) or not 0 <= age <= 60:
        reasons.append("declared_age_outside_60_seconds")
    if _identity(row) is None:
        reasons.append("independent_source_identity_unknown")
    return not reasons, reasons


def _compatibility_reasons(old, current, field):
    reasons = []
    a = _canonical(old.get(field + "_compatibility_key"))
    b = _canonical(current.get(field + "_compatibility_key"))
    if a is None or b is None:
        reasons.append("field_compatibility_unknown")
    elif a != b:
        reasons.append("field_version_or_scale_incompatible")
    a = _canonical(old.get("source_regime"))
    b = _canonical(current.get("source_regime"))
    if a is None or b is None:
        reasons.append("record_regime_unknown")
    elif a != b:
        reasons.append("record_regime_incompatible")
    return reasons


def _ns_from_iso(value):
    # Used only for scheduled whole-second local slot anchors.
    epoch = datetime(1970, 1, 1)
    d = datetime.fromisoformat(value) - epoch
    return (d.days * 86400 + d.seconds) * NS + d.microseconds * 1000


def _segment_bounds(segment):
    try:
        day, part = str(segment).rsplit("-", 1)
        if part not in ("AM", "PM"):
            return None
        start, end = ("09:30:00", "11:30:00") if part == "AM" else ("13:00:00", "15:00:00")
        return _ns_from_iso(day + "T" + start), _ns_from_iso(day + "T" + end)
    except (TypeError, ValueError):
        return None


def _missing_slot(previous, asof):
    row = {k: v for k, v in previous.items() if not k.startswith("_")}
    row.update(
        asof_ns=asof,
        request_id=str(previous.get("request_id", "")) + ":missing:" + str(asof),
        source_time_ns=None,
        source_key=None,
        source_id=None,
        source_regime=None,
        spread_ticks=None,
        depth=None,
        spread_valid=False,
        depth_valid=False,
        age_seconds=None,
        calendar_slot_known=True,
        closed_segment_observation=False,
        _internal_missing=True,
        _output=False,
    )
    bounds = _segment_bounds(row.get("segment_id"))
    if bounds and asof == bounds[1] + NS:
        row["closed_segment_observation"] = True
    return row


def _normalize(observations):
    rows = [dict(x) for x in observations]
    for row in rows:
        if not isinstance(row.get("asof_ns"), int):
            raise ValueError("asof_ns must be integer Shanghai-naive nanoseconds")
        row.setdefault("is_warmup", False)
        row.setdefault("calendar_slot_known", True)
        row["_output"] = not row["is_warmup"]
    rows.sort(key=lambda x: x["asof_ns"])
    if len({x["asof_ns"] for x in rows}) != len(rows):
        raise ValueError("Duplicate planned asof slot in one contract")
    identities = {(str(r.get("product_id")), str(r.get("contract_id"))) for r in rows}
    if len(identities) > 1:
        raise ValueError("process_contract requires one actual product/contract")
    expanded = []
    for row in rows:
        if expanded:
            previous = expanded[-1]
            same = row.get("segment_id") == previous.get("segment_id")
            bounds = _segment_bounds(previous.get("segment_id"))
            last_needed = (
                row["asof_ns"] - MINUTE if same else (bounds[1] + NS if bounds else previous["asof_ns"])
            )
            next_slot = previous["asof_ns"] + MINUTE
            # Fill only known elapsed slots, never extend beyond the final
            # supplied observation or fabricate the previous trading date.
            while next_slot <= last_needed and (same or next_slot < row["asof_ns"]):
                if bounds and next_slot > bounds[1] + NS:
                    break
                expanded.append(_missing_slot(previous, next_slot))
                next_slot += MINUTE
        expanded.append(row)
    for row in expanded:
        row["_qualified"] = {}
        row["_qualification_reasons"] = {}
        for field in FIELDS:
            valid, reasons = _qualification(row, field)
            row["_qualified"][field] = valid
            row["_qualification_reasons"][field] = reasons
    return expanded


def _source_support(rows):
    keys = sorted({_identity(r) for r in rows if _identity(r) is not None})
    times = sorted({r["source_time_ns"] for r in rows if r.get("source_time_ns") is not None})
    return {
        "source_keys": keys,
        "source_time_ns": times,
        "independent_sources": len(keys),
        "source_span_seconds": (
            (times[-1] - times[0]) / NS if len(times) > 1 else (0.0 if times else None)
        ),
    }


def _background(history, current, field):
    slots = history[-15:]
    included = []
    excluded = []
    current_key = _identity(current)
    for position, old in enumerate(slots):
        reasons = list(old["_qualification_reasons"][field]) + _compatibility_reasons(
            old, current, field
        )
        if current_key is not None and _identity(old) == current_key:
            reasons.append("same_source_as_current_excluded")
        if reasons:
            excluded.append(
                {
                    "position": position,
                    "asof_ns": old["asof_ns"],
                    "request_id": old.get("request_id"),
                    "reasons": list(dict.fromkeys(reasons)),
                }
            )
        else:
            included.append(old)
    support = _source_support(included)
    calendar_complete = len(slots) == 15 and all(x.get("calendar_slot_known", True) for x in slots)
    reasons = []
    if not calendar_complete:
        reasons.append("background_calendar_incomplete")
    if len(included) < 9:
        reasons.append("fewer_than_9_valid_slots")
    if support["independent_sources"] < 5:
        reasons.append("fewer_than_5_independent_sources")
    diagnostic = statistics.median(_value(x, field) for x in included) if included else None
    if field == "depth" and diagnostic is not None and diagnostic <= 0:
        reasons.append("nonpositive_depth_background")
    valid = not reasons
    return {
        "valid": valid,
        "value": diagnostic if valid else None,
        "baseline": diagnostic if valid else None,
        "diagnostic_median": diagnostic,
        "calendar_complete": calendar_complete,
        "planned_slots": 15,
        "available_grid_slots": len(slots),
        "valid_slots": len(included),
        **support,
        "slot_asof_ns": [x["asof_ns"] for x in slots],
        "support_asof_ns": [x["asof_ns"] for x in included],
        "support_request_ids": [x.get("request_id") for x in included],
        "support_versions": [x.get("terms_version_id") for x in included],
        "excluded_slots": excluded,
        "cross_session": any(x.get("segment_id") != current.get("segment_id") for x in included),
        "cross_day": any(str(x.get("trade_date")) != str(current.get("trade_date")) for x in included),
        "reason": reasons[0] if reasons else "ok",
        "reasons": reasons,
    }


def _path(history, current, field):
    segment = current.get("segment_id")
    slots = ([x for x in history[-4:] if x.get("segment_id") == segment] + [current])[-5:]
    bounds = _segment_bounds(segment)
    complete = (
        len(slots) == 5
        and bounds is not None
        and current["asof_ns"] >= bounds[0] + 5 * MINUTE + NS
        and all(slots[i]["asof_ns"] - slots[i - 1]["asof_ns"] == MINUTE for i in range(1, len(slots)))
    )
    included = []
    gaps = []
    for position, old in enumerate(slots):
        why = list(old["_qualification_reasons"][field]) + _compatibility_reasons(old, current, field)
        if why:
            gaps.append(
                {"position": position, "asof_ns": old["asof_ns"], "reasons": list(dict.fromkeys(why))}
            )
        else:
            included.append(old)
    support = _source_support(included)
    reasons = []
    if not complete:
        reasons.append("five_complete_same_segment_slots_unavailable")
    if not current["_qualified"][field]:
        reasons.append("current_field_invalid")
    if len(included) < 3:
        reasons.append("fewer_than_3_valid_slots")
    if support["independent_sources"] < 3:
        reasons.append("fewer_than_3_independent_sources")
    extreme = (max if field == "spread" else min)((_value(r, field) for r in included), default=None)
    tied = [r for r in included if _value(r, field) == extreme]
    last = (
        max(tied, key=lambda r: (r["source_time_ns"], r["asof_ns"], str(_identity(r))))
        if tied
        else None
    )
    spans = []
    for gap in gaps:
        if spans and gap["position"] == spans[-1]["last_position"] + 1:
            spans[-1].update(
                last_position=gap["position"],
                last_asof_ns=gap["asof_ns"],
                missing_slots=spans[-1]["missing_slots"] + 1,
            )
        else:
            spans.append(
                {
                    "first_position": gap["position"],
                    "last_position": gap["position"],
                    "first_asof_ns": gap["asof_ns"],
                    "last_asof_ns": gap["asof_ns"],
                    "missing_slots": 1,
                }
            )
    for span in spans:
        span["scheduled_missing_span_seconds"] = span["missing_slots"] * 60
    valid = not reasons
    return {
        "valid": valid,
        "value": extreme if valid else None,
        "observed_extreme": extreme if valid else None,
        "diagnostic_extreme": extreme,
        "full_window": complete,
        "planned_slots": 5,
        "available_grid_slots": len(slots),
        "valid_slots": len(included),
        **support,
        "slot_asof_ns": [x["asof_ns"] for x in slots],
        "support_asof_ns": [x["asof_ns"] for x in included],
        "extreme_source_key": _identity(last) if last else None,
        "extreme_source_time_ns": last.get("source_time_ns") if last else None,
        "tied_extreme_source_keys": sorted({_identity(r) for r in tied if _identity(r)}),
        "gap_positions": [x["position"] for x in gaps],
        "gaps": gaps,
        "gap_spans": spans,
        "observed_slot_span_seconds": (
            (slots[-1]["asof_ns"] - slots[0]["asof_ns"]) / NS if slots else None
        ),
        "reason": reasons[0] if reasons else "ok",
        "reasons": reasons,
    }


def _chain_reasons(previous, current, field):
    if previous is None:
        return ["no_previous_adjacent_observation"]
    reasons = []
    if previous.get("segment_id") != current.get("segment_id"):
        reasons.append("trading_segment_changed")
    if current["asof_ns"] - previous["asof_ns"] != MINUTE:
        reasons.append("missing_adjacent_minute_slot")
    if not previous["_qualified"][field]:
        reasons.append("previous_field_invalid")
    if not current["_qualified"][field]:
        reasons.extend(current["_qualification_reasons"][field])
    reasons.extend(_compatibility_reasons(previous, current, field))
    a = _canonical(previous.get("source_id"))
    b = _canonical(current.get("source_id"))
    if a is None or b is None:
        reasons.append("supplier_source_unknown")
    elif a != b:
        reasons.append("supplier_source_changed")
    if not current.get("_new_source", {}).get(field, False):
        reasons.append("reused_original_source")
    if not previous.get("_new_source", {}).get(field, False):
        reasons.append("previous_source_not_independent")
    old = previous.get("source_time_ns")
    new = current.get("source_time_ns")
    if old is not None and new is not None:
        if new <= old:
            reasons.append("source_time_not_increasing")
        elif new - old > 120 * NS:
            reasons.append("derived_source_interval_exceeds_120_seconds")
    return list(dict.fromkeys(reasons))


def _thresholds(field, baseline):
    if field == "spread":
        return max(2 * baseline, baseline + 2), baseline + max(0.2 * baseline, 1)
    return 0.5 * baseline, 0.8 * baseline


def _trigger(field, value, threshold):
    return value >= threshold if field == "spread" else value <= threshold


def _recovered(field, value, threshold):
    return value <= threshold if field == "spread" else value >= threshold


class _Events:
    def __init__(self, field):
        self.field = field
        self.active = None
        self.previous = None
        self.segment = None
        self.seen = set()
        self.sequence = 0
        self.finished = []
        self.previous_interrupted = None

    def _finish(self, current, end_type, reasons):
        event = self.active
        event.update(
            end_type=end_type,
            end_asof_ns=current["asof_ns"],
            known_at_ns=current["asof_ns"],
            state="interrupted" if end_type == "observation_interrupted" else end_type,
            end_reason=reasons[0] if reasons else end_type,
            end_reasons=list(reasons),
            observation_span_seconds=(event["last_qualified_asof_ns"] - event["detection_asof_ns"])
            / NS,
            detection_to_end_seconds=(current["asof_ns"] - event["detection_asof_ns"]) / NS,
        )
        if end_type == "recovered":
            event["recovery_confirmed_asof_ns"] = current["asof_ns"]
        else:
            self.previous_interrupted = event["event_id"]
        self.finished.append(deepcopy(event))
        self.active = None
        return event

    def _update(self, event, current):
        value = _value(current, self.field)
        fn = max if self.field == "spread" else min
        extreme = fn(event["observed_extreme"], value)
        if extreme == value:
            event.update(
                observed_extreme_source_key=_identity(current),
                observed_extreme_source_time_ns=current["source_time_ns"],
            )
        changed = event.get("last_bid_price1") != current.get("bid_price1") or event.get(
            "last_ask_price1"
        ) != current.get("ask_price1")
        event.update(
            last_qualified_asof_ns=current["asof_ns"],
            last_qualified_source_time_ns=current["source_time_ns"],
            last_qualified_source_key=_identity(current),
            observed_extreme=extreme,
            last_bid_price1=current.get("bid_price1"),
            last_ask_price1=current.get("ask_price1"),
            best_price_changed_this_slot=changed,
            known_at_ns=current["asof_ns"],
        )
        event["best_price_change_observations"] += int(changed)
        if not _recovered(self.field, value, event["recovery_threshold"]):
            event["last_unrecovered_asof_ns"] = current["asof_ns"]
            event["last_unrecovered_source_time_ns"] = current["source_time_ns"]

    def step(self, current, background):
        field = self.field
        asof = current["asof_ns"]
        segment = current.get("segment_id")
        changed_segment = self.segment != segment
        if changed_segment:
            self.seen = set()
            self.segment = segment
        key = _identity(current)
        is_new = key is not None and key not in self.seen
        current.setdefault("_new_source", {})[field] = is_new
        if key is not None:
            self.seen.add(key)
        value = _value(current, field)
        closed = []
        terminal = None
        started = False
        chain_reasons = _chain_reasons(self.previous, current, field)
        if self.active is not None:
            if chain_reasons:
                terminal = self._finish(current, "observation_interrupted", chain_reasons)
                closed.append(terminal["event_id"])
            else:
                self._update(self.active, current)
                if _recovered(field, value, self.active["recovery_threshold"]):
                    if self.active["state"] == "recovery_pending":
                        self.active["recovery_confirmations"] = 2
                        self.active["state"] = "recovered"
                        terminal = self._finish(current, "recovered", [])
                        closed.append(terminal["event_id"])
                    else:
                        self.active.update(
                            state="recovery_pending",
                            pending_asof_ns=asof,
                            pending_source_key=key,
                            pending_source_time_ns=current["source_time_ns"],
                            recovery_confirmations=1,
                        )
                else:
                    if self.active["state"] == "recovery_pending":
                        self.active["cancelled_recovery_candidates"].append(
                            {
                                "first_recovery_asof_ns": self.active["pending_asof_ns"],
                                "cancelled_asof_ns": asof,
                            }
                        )
                    self.active.update(
                        state="active",
                        pending_asof_ns=None,
                        pending_source_key=None,
                        pending_source_time_ns=None,
                        recovery_confirmations=0,
                    )
        candidate = False
        if current["_qualified"][field] and background["valid"]:
            threshold, _ = _thresholds(field, background["value"])
            candidate = _trigger(field, value, threshold)
        # A completed recovery is retained for this slot; only the NEXT slot
        # may start a new event. After an interruption, an independent current
        # abnormal quote may immediately start an onset-unknown fragment.
        if (
            self.active is None
            and candidate
            and is_new
            and not (terminal and terminal["end_type"] == "recovered")
        ):
            baseline = background["value"]
            trigger, recovery = _thresholds(field, baseline)
            if chain_reasons:
                onset = "onset_unknown"
            elif _trigger(field, _value(self.previous, field), trigger):
                onset = "already_stressed"
            else:
                onset = "observed_crossing"
            self.sequence += 1
            eid = ":".join(
                (
                    VERSION,
                    str(current.get("product_id")),
                    str(current.get("contract_id")),
                    str(segment),
                    field,
                    str(self.sequence),
                )
            )
            self.active = {
                "event_id": eid,
                "version": VERSION,
                "product_id": current.get("product_id"),
                "trade_date": current.get("trade_date"),
                "contract_id": current.get("contract_id"),
                "branch": field,
                "segment_id": segment,
                "terms_version_id": current.get("terms_version_id"),
                "compatibility_key": current.get(field + "_compatibility_key"),
                "source_id": current.get("source_id"),
                "source_regime": current.get("source_regime"),
                "detection_asof_ns": asof,
                "detection_source_time_ns": current["source_time_ns"],
                "detection_source_key": key,
                "onset_evidence": onset,
                "onset_reasons": chain_reasons,
                "frozen_baseline": baseline,
                "trigger_threshold": trigger,
                "recovery_threshold": recovery,
                "baseline_support_source_keys": list(background["source_keys"]),
                "last_qualified_asof_ns": asof,
                "last_qualified_source_time_ns": current["source_time_ns"],
                "last_qualified_source_key": key,
                "last_unrecovered_asof_ns": asof,
                "last_unrecovered_source_time_ns": current["source_time_ns"],
                "observed_extreme": value,
                "observed_extreme_source_key": key,
                "observed_extreme_source_time_ns": current["source_time_ns"],
                "pending_asof_ns": None,
                "pending_source_key": None,
                "pending_source_time_ns": None,
                "recovery_confirmations": 0,
                "cancelled_recovery_candidates": [],
                "related_interrupted_event_id": self.previous_interrupted,
                "state": "active",
                "known_at_ns": asof,
                "end_type": None,
                "end_asof_ns": None,
                "end_reason": None,
                "last_bid_price1": current.get("bid_price1"),
                "last_ask_price1": current.get("ask_price1"),
                "best_price_changed_this_slot": False,
                "best_price_change_observations": 0,
            }
            started = True
        bounds = _segment_bounds(segment)
        is_close = bool(current.get("closed_segment_observation")) or bool(
            bounds and asof == bounds[1] + NS
        )
        if self.active is not None and is_close:
            self.active["state"] = "session_end_incomplete"
            terminal = self._finish(
                current,
                "session_end_incomplete",
                ["trading_segment_ended_without_recovery_confirmation"],
            )
            closed.append(terminal["event_id"])
        if self.active is not None:
            prefix = deepcopy(self.active)
            prefix["observation_span_seconds"] = (asof - prefix["detection_asof_ns"]) / NS
        elif terminal is not None:
            prefix = deepcopy(terminal)
            if terminal["end_type"] == "observation_interrupted":
                prefix["state"] = "interrupted"
        else:
            known = current["_qualified"][field] and background["valid"] and is_new
            prefix = {
                "state": "no_active" if known else "unknown",
                "event_id": None,
                "known_at_ns": asof,
                "reason": (
                    "no_trigger" if known else "current_background_or_independent_source_unavailable"
                ),
            }
        prefix.update(
            trigger_candidate=candidate,
            new_independent_source=is_new,
            event_started=started,
            closed_event_ids=closed,
            background_currently_valid=background["valid"],
            current_field_valid=current["_qualified"][field],
        )
        self.previous = current
        return prefix

    def ledger(self):
        result = deepcopy(self.finished)
        if self.active is not None:
            event = deepcopy(self.active)
            event.update(
                end_type="open_at_input_end",
                end_reason="input_prefix_ended_without_observed_terminal",
                observation_span_seconds=(event["last_qualified_asof_ns"] - event["detection_asof_ns"])
                / NS,
            )
            result.append(event)
        return result


def process_contract(observations):
    """Return (non-warmup minute rows, final ledger); never mutate inputs.

    A prefix call may yield an open_at_input_end ledger row. This is NOT a
    recovered or interrupted event. Minute prefixes never borrow that result.
    """
    timeline = _normalize(observations)
    history = []
    output = []
    trackers = {field: _Events(field) for field in FIELDS}
    for current in timeline:
        backgrounds = {field: _background(history, current, field) for field in FIELDS}
        paths = {field: _path(history, current, field) for field in FIELDS}
        values = {k: None for k in FEATURES}
        valids = {k: False for k in FEATURES}
        s = _value(current, "spread")
        d = _value(current, "depth")
        signed_s = (
            s - backgrounds["spread"]["value"]
            if current["_qualified"]["spread"] and backgrounds["spread"]["valid"]
            else None
        )
        signed_d = (
            d - backgrounds["depth"]["value"]
            if current["_qualified"]["depth"] and backgrounds["depth"]["valid"]
            else None
        )
        if signed_s is not None:
            values["spread_excess_ratio"] = max(signed_s, 0) / max(backgrounds["spread"]["value"], 1)
        if signed_d is not None:
            values["depth_shortfall_ratio"] = max(-signed_d, 0) / backgrounds["depth"]["value"]
        if paths["spread"]["valid"]:
            values["spread_pullback_ticks"] = paths["spread"]["value"] - s
        if paths["depth"]["valid"]:
            values["depth_rebound_units"] = d - paths["depth"]["value"]
        for name, value in values.items():
            valids[name] = _finite(value)
            if not valids[name]:
                values[name] = None
        prefixes = {}
        if not current.get("is_warmup", False):
            for field in FIELDS:
                prefixes[field] = trackers[field].step(current, backgrounds[field])
        if current["_output"]:
            row = {k: v for k, v in current.items() if not k.startswith("_")}
            row.update(version=VERSION, **values)
            row.update({name + "_valid": valid for name, valid in valids.items()})
            row.update(
                spread_minus_background_ticks=signed_s,
                depth_minus_background_units=signed_d,
                spread_current_valid=current["_qualified"]["spread"],
                depth_current_valid=current["_qualified"]["depth"],
                spread_current_reasons=current["_qualification_reasons"]["spread"],
                depth_current_reasons=current["_qualification_reasons"]["depth"],
                spread_background=backgrounds["spread"],
                depth_background=backgrounds["depth"],
                spread_path=paths["spread"],
                depth_path=paths["depth"],
                spread_event=prefixes["spread"],
                depth_event=prefixes["depth"],
            )
            output.append(row)
        history.append(current)
        # All numerical context uses at most 15 prior slots. Event trackers
        # separately retain their own causal prefix and source identities.
        if len(history) > 15:
            history = history[-15:]
    ledger = trackers["spread"].ledger() + trackers["depth"].ledger()
    ledger.sort(key=lambda e: (e["detection_asof_ns"], e["branch"], e["event_id"]))
    return output, ledger
