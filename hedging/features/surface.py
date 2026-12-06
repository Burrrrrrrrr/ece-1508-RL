"""Deterministic B2 actual-expiry IV summaries; no fitting or imputation.

Inputs are the already causal B1 chain-panel rows, one pool/minute/age at a
time. Each evidence layer is independent. Missing numbers are JSON ``None``
(Parquet numeric null/NaN); tensor conversion alone fills missing values with
zero and includes validity masks. This module never changes leg IV/Greeks,
execution, account state, or the input evidence gates.

The sensitivity intervals hold F, D, tau, node selection and interpolation
weights fixed. They are independent-node quotation perturbation envelopes,
not confidence intervals or a recomputed surface under a changed forward.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Any, Iterable, Mapping

EPS = 1e-12
MAX_LOCAL_GAP = 0.05
IMPLEMENTATION_VERSION = "HD-surface-B2-linear-IV-v1"
POOL_IDENTITY = (
    "product_id",
    "trade_date",
    "asof",
    "age_limit_seconds",
    "pool_id",
    "pool_kind",
    "expiry_date",
    "multiplier",
    "adjustment_series",
    "deliverable_mapping",
    "pool_effective_epoch",
)
FACTORS = ("level", "skew", "curvature")
from .greeks import black_price


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        x = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return x if math.isfinite(x) else None


def _positive(value: Any) -> float | None:
    x = _finite(value)
    return x if x is not None and x > 0 else None


def _plain(value: Any) -> Any:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "item"):
        return _plain(value.item())
    return value


def _canon(value: Any) -> str:
    return json.dumps(_plain(value), sort_keys=True, ensure_ascii=False, allow_nan=False)


def _timestamp_ns(value: Any) -> int | None:
    """Shanghai civil timestamp in ns, as in A5/B1 (not UTC epoch ns)."""
    if value is None:
        return None
    try:
        text = value.isoformat() if hasattr(value, "isoformat") else str(value)
        match = re.search(r"\.(\d+)", text)
        tail_ns = int((match.group(1) + "000000000")[:9]) % 1000 if match else 0
        stamp = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if stamp.tzinfo is not None:
            stamp = stamp.astimezone(timezone(timedelta(hours=8))).replace(tzinfo=None)
        delta = stamp - datetime(1970, 1, 1)
        return (delta.days * 86400 + delta.seconds) * 1_000_000_000 + stamp.microsecond * 1000 + tail_ns
    except (TypeError, ValueError, OverflowError):
        return None


def _integer_ns(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = int(value)
        return number if number == value else None
    except (ValueError, TypeError, OverflowError):
        return None


def _consistent_positive(rows: list[Mapping[str, Any]], key: str) -> float | None:
    values = [_positive(r.get(key)) for r in rows]
    available = [v for v in values if v is not None]
    if not available:
        return None
    first = available[0]
    if any(abs(v - first) > EPS * max(1.0, abs(first), abs(v)) for v in available[1:]):
        raise ValueError(f"one pool contains inconsistent {key}")
    return first


def _source_checks(
    row: Mapping[str, Any], asof_ns: int | None, segment: str | None, age_limit: float | None
) -> tuple[int | None, float | None, list[str]]:
    reasons = []
    stored = _integer_ns(row.get("source_time_ns"))
    parsed = _timestamp_ns(row.get("source_time"))
    source = stored if stored is not None else parsed
    if stored is not None and parsed is not None and stored != parsed:
        reasons.append("source_timestamp_fields_disagree")
    age = None
    if source is None or asof_ns is None:
        reasons.append("source_or_asof_timestamp_missing")
    else:
        age = (asof_ns - source) / 1e9
        if source > asof_ns:
            reasons.append("future_source")
        if age_limit is None or age_limit < 0 or age > age_limit + EPS:
            reasons.append("quote_age_exceeds_configuration")
        day_ns = 86_400_000_000_000
        if source // day_ns != asof_ns // day_ns:
            reasons.append("source_not_current_trade_date")
        seconds = (source % day_ns) / 1e9
        valid_segment = (segment == "AM" and 9.5 * 3600 <= seconds <= 11.5 * 3600) or (
            segment == "PM" and 13 * 3600 <= seconds <= 15 * 3600
        )
        if not valid_segment:
            reasons.append("source_not_current_segment")
        recorded_age = _finite(row.get("quote_age_seconds"))
        if recorded_age is not None and abs(recorded_age - age) > 1e-6:
            reasons.append("quote_age_fields_disagree")
    return source, age, reasons


def build_nodes(rows: Iterable[Mapping[str, Any]], layer: str) -> dict[str, Any]:
    """Choose one qualifying OTM-first IV node per exact K, retaining both sides.

    Mixed pool identities or inconsistent finite F/D/tau raise ValueError.
    Individual inadmissible, future, or invalid rows are retained diagnostically
    and cannot supply a node. Repeated same-K/same-side contracts are resolved
    by deterministic contract/version ordering, never by future or spread data.
    """
    if layer not in ("diagnostic", "research"):
        raise ValueError("layer must be diagnostic or research")
    records = list(rows)
    if not records:
        raise ValueError("cannot construct nodes from empty pool")
    metadata = {key: _plain(records[0].get(key)) for key in POOL_IDENTITY}
    metadata.update(
        layer=layer,
        segment=records[0].get("segment"),
        first_15_minutes=bool(records[0].get("first_15_minutes", False)),
    )
    for row in records[1:]:
        if any(_canon(row.get(key)) != _canon(metadata[key]) for key in POOL_IDENTITY):
            raise ValueError("build_nodes crosses pool identity boundaries")
        if row.get("segment") != metadata["segment"]:
            raise ValueError("one pool contains inconsistent segment")
    f_key = "F_audit" if layer == "diagnostic" else "F_formal"
    iv_key = "diagnostic_mid_iv" if layer == "diagnostic" else "formal_mid_iv"
    k_key = "k_diagnostic" if layer == "diagnostic" else "k_research"
    flag_key = "diagnostic_usable" if layer == "diagnostic" else "formal_complete"
    metadata.update(
        F=_consistent_positive(records, f_key),
        D=_consistent_positive(records, "D"),
        tau=_consistent_positive(records, "tau"),
    )
    asof_ns = _timestamp_ns(metadata["asof"])
    age_limit = _finite(metadata["age_limit_seconds"])
    by_strike = defaultdict(lambda: {"C": [], "P": []})
    excluded = []
    failure_counts = Counter()
    eligible_rows = 0
    for row in records:
        strike = _positive(row.get("K"))
        side = str(row.get("option_type", "")).upper()
        source, age, reasons = _source_checks(row, asof_ns, metadata["segment"], age_limit)
        iv, k, F = _positive(row.get(iv_key)), _finite(row.get(k_key)), _positive(row.get(f_key))
        if not bool(row.get("quote_eligible", False)):
            reasons.append("quote_ineligible")
        if not bool(row.get(flag_key, False)):
            reasons.append("layer_ineligible")
        if not bool(row.get("model_scope_ok", False)):
            reasons.append("model_scope_ineligible")
        if layer == "research" and row.get("terms_formal_eligible") is False:
            reasons.append("terms_evidence_ineligible")
        bid, ask = _positive(row.get("bid")), _positive(row.get("ask"))
        if bid is None or ask is None or bid > ask:
            reasons.append("invalid_two_sided_quote")
        if any(v is None for v in (strike, iv, F, _positive(row.get("D")), _positive(row.get("tau")))):
            reasons.append("missing_positive_pricing_input")
        if k is None:
            reasons.append("k_missing")
        elif strike is not None and F is not None and abs(k - math.log(strike / F)) > EPS:
            reasons.append("k_forward_inconsistent")
        if side not in ("C", "P"):
            reasons.append("invalid_option_side")
        reasons = sorted(set(reasons))
        diagnostic = {
            "contract_id": str(row.get("contract_id")),
            "terms_version_id": _plain(row.get("terms_version_id")),
            "side": side,
            "K": strike,
            "k": k,
            "iv": iv,
            "eligible": not reasons,
            "reasons": reasons,
            "source_time_ns": source,
            "quote_age_seconds": age,
            "bid": bid,
            "ask": ask,
            "bid_iv": _positive(row.get(f"bid_iv_{layer}")),
            "ask_iv": _positive(row.get(f"ask_iv_{layer}")),
            "half_tick_minus_iv": _positive(row.get(f"half_tick_minus_iv_{layer}")),
            "half_tick_plus_iv": _positive(row.get(f"half_tick_plus_iv_{layer}")),
            "upstream_quote_status": row.get("quote_status"),
            "upstream_failure_reasons_json": row.get("failure_reasons_json"),
            "research_unavailable_reason": row.get("research_unavailable_reason"),
        }
        failure_counts.update(reasons)
        eligible_rows += int(not reasons)
        if strike is not None and side in ("C", "P"):
            by_strike[strike][side].append(diagnostic)
        else:
            excluded.append(diagnostic)
    nodes, same_k_diagnostics = [], []
    for strike in sorted(by_strike):
        sides = by_strike[strike]
        for values in sides.values():
            values.sort(key=lambda r: (r["contract_id"], str(r["terms_version_id"]), _canon(r)))
        choices = {s: next((r for r in sides[s] if r["eligible"]), None) for s in ("C", "P")}
        F = metadata["F"]
        preferred = "P" if F is not None and strike < F else "C"
        other = "C" if preferred == "P" else "P"
        chosen = choices[preferred] or choices[other]
        both = choices["C"] is not None and choices["P"] is not None
        same_k_diagnostics.append(
            {
                "K": strike,
                "preferred_side": preferred,
                "selected_side": chosen["side"] if chosen else None,
                "fallback": bool(chosen and chosen["side"] != preferred),
                "call_put_iv_difference": choices["C"]["iv"] - choices["P"]["iv"] if both else None,
                "both_sides_eligible": both,
                "duplicate_side_candidates": {
                    s: len(sides[s]) for s in ("C", "P") if len(sides[s]) > 1
                },
                "sides": sides,
            }
        )
        if chosen is None:
            continue
        node = {
            key: chosen[key]
            for key in (
                "K",
                "k",
                "iv",
                "contract_id",
                "terms_version_id",
                "source_time_ns",
                "quote_age_seconds",
                "bid_iv",
                "ask_iv",
                "half_tick_minus_iv",
                "half_tick_plus_iv",
            )
        }
        node.update(
            node_id=str(strike),
            selected_side=chosen["side"],
            preferred_side=preferred,
            fallback=chosen["side"] != preferred,
            sides=sides,
        )
        nodes.append(node)
    nodes.sort(key=lambda n: (n["k"], n["K"]))
    # Cache the real-node grid prices once for both wing configurations.
    grid = []
    for node in nodes:
        try:
            price = black_price(
                float(metadata["F"]),
                node["K"],
                float(metadata["D"]),
                float(metadata["tau"]),
                node["iv"],
                "call",
            )
            grid.append(
                {
                    "K": node["K"],
                    "k": node["k"],
                    "iv": node["iv"],
                    "call_price": price,
                    "source": "selected_actual_node",
                    "node_id": node["node_id"],
                }
            )
        except (ValueError, ArithmeticError, OverflowError, TypeError):
            grid.append(
                {
                    "K": node["K"],
                    "k": node["k"],
                    "iv": node["iv"],
                    "call_price": None,
                    "source": "selected_actual_node",
                    "node_id": node["node_id"],
                }
            )
    return {
        "metadata": metadata,
        "nodes": nodes,
        "actual_node_price_grid": grid,
        "diagnostics": {
            "input_rows": len(records),
            "eligible_rows": eligible_rows,
            "selected_node_count": len(nodes),
            "fallback_node_count": sum(n["fallback"] for n in nodes),
            "duplicate_same_k_side_count": sum(
                max(0, len(values) - 1) for sides in by_strike.values() for values in sides.values()
            ),
            "same_k_diagnostics": same_k_diagnostics,
            "invalid_identity_rows": excluded,
            "row_exclusion_reason_counts": dict(sorted(failure_counts.items())),
        },
    }


def _target(nodes: list[dict[str, Any]], target: float) -> dict[str, Any]:
    result = {
        "target_k": target,
        "valid": False,
        "value": None,
        "reason": None,
        "mode": "none",
        "support": [],
        "gap": None,
    }
    exact = [n for n in nodes if abs(n["k"] - target) <= EPS]
    if exact:
        chosen = min(exact, key=lambda n: (abs(n["k"] - target), n["k"], n["node_id"]))
        support = [{"node_id": chosen["node_id"], "K": chosen["K"], "k": chosen["k"], "weight": 1.0}]
        return {
            **result,
            "valid": True,
            "value": chosen["iv"],
            "mode": "exact",
            "support": support,
            "gap": 0.0,
        }
    left = [n for n in nodes if n["k"] < target - EPS]
    right = [n for n in nodes if n["k"] > target + EPS]
    if not left or not right:
        return {**result, "reason": "no_bracket_no_extrapolation"}
    lo, hi = left[-1], right[0]
    gap = hi["k"] - lo["k"]
    result["gap"] = gap
    if gap > MAX_LOCAL_GAP + EPS:
        return {**result, "reason": "local_gap_exceeds_limit"}
    w_hi = (target - lo["k"]) / gap
    support = [
        {"node_id": n["node_id"], "K": n["K"], "k": n["k"], "weight": w}
        for n, w in ((lo, 1 - w_hi), (hi, w_hi))
    ]
    return {
        **result,
        "valid": True,
        "value": (1 - w_hi) * lo["iv"] + w_hi * hi["iv"],
        "mode": "linear_interpolation",
        "support": support,
    }


def _coefficients(targets: Mapping[str, Any], target_scales: Mapping[str, float]) -> dict[str, float]:
    terms = defaultdict(list)
    for target, scale in target_scales.items():
        for endpoint in targets[target]["support"]:
            terms[endpoint["node_id"]].append(scale * endpoint["weight"])
    combined = {node: math.fsum(values) for node, values in terms.items()}
    return {node: value for node, value in sorted(combined.items()) if abs(value) > EPS}


def _sensitivity(
    nodes: list[dict[str, Any]], coefficients: dict[str, dict[str, float]], valid: dict[str, bool]
) -> dict[str, Any]:
    lookup = {n["node_id"]: n for n in nodes}
    output = {
        "_interpretation": "Independent-node perturbation envelopes, not confidence intervals; "
        "F,D,tau,node selection and interpolation weights fixed. "
        "Shared node coefficients are combined before interval propagation."
    }
    for source, fields in (
        ("bid_ask", ("bid_iv", "ask_iv")),
        ("half_tick", ("half_tick_minus_iv", "half_tick_plus_iv")),
    ):
        factors = {}
        for factor in FACTORS:
            item = {"lower": None, "upper": None, "span": None, "complete": False, "reasons": []}
            if not valid[factor]:
                item["reasons"] = ["factor_unavailable"]
                factors[factor] = item
                continue
            low, high = [], []
            for node_id, coefficient in coefficients[factor].items():
                node = lookup[node_id]
                lower, upper = node[fields[0]], node[fields[1]]
                if lower is None or upper is None:
                    item["reasons"].append(f"missing_endpoint:{node_id}")
                elif lower > upper:
                    item["reasons"].append(f"reversed_interval:{node_id}")
                elif lower > node["iv"] + EPS or upper < node["iv"] - EPS:
                    item["reasons"].append(f"mid_outside_interval:{node_id}")
                else:
                    low.append(coefficient * (lower if coefficient >= 0 else upper))
                    high.append(coefficient * (upper if coefficient >= 0 else lower))
            if not item["reasons"]:
                lower, upper = math.fsum(low), math.fsum(high)
                item.update(lower=lower, upper=upper, span=upper - lower, complete=True)
            factors[factor] = item
        output[source] = factors
    return output


def _price_diagnostics(bundle: Mapping[str, Any], targets: Mapping[str, Any]) -> dict[str, Any]:
    """Finite-grid call-price checks only; failures never mask IV factors."""
    meta = bundle["metadata"]
    points = [dict(p) for p in bundle["actual_node_price_grid"]]
    failures = []
    if not all(_positive(meta.get(k)) is not None for k in ("F", "D", "tau")):
        return {
            "status": "missing_pricing_input",
            "n_points": 0,
            "n_intervals": 0,
            "n_convexity_triples": 0,
            "monotonicity_violations": 0,
            "convexity_violations": 0,
            "slope_bound_violations": 0,
            "price_bound_violations": 0,
            "points": [],
            "intervals": [],
            "convexity_checks": [],
            "notes": ["Finite-grid diagnostics unavailable; absence of checks is not a pass."],
        }
    F, D, tau = meta["F"], meta["D"], meta["tau"]
    for name, target in targets.items():
        if not target["valid"] or target["mode"] == "exact":
            continue
        k, iv = target["target_k"], target["value"]
        K = F * math.exp(k)
        try:
            price = black_price(F, K, D, tau, iv, "call")
        except (ValueError, ArithmeticError, OverflowError):
            failures.append(name)
            continue
        points.append(
            {
                "K": K,
                "k": k,
                "iv": iv,
                "call_price": price,
                "source": f"interpolated_target_{name}",
                "node_id": None,
            }
        )
    failed_actual = [p["node_id"] for p in points if p["call_price"] is None]
    points = sorted((p for p in points if p["call_price"] is not None), key=lambda p: p["K"])
    intervals, convexity_checks, bounds = [], [], 0
    for point in points:
        K, price = point["K"], point["call_price"]
        price_tol = 128 * math.ulp(1.0) * max(1.0, abs(D * F), abs(D * K), abs(price))
        violated = price < D * max(F - K, 0) - price_tol or price > D * F + price_tol
        point["price_bounds_violated"] = bool(violated)
        point["price_tolerance"] = price_tol
        bounds += int(violated)
    for left, right in zip(points, points[1:]):
        gap = right["K"] - left["K"]
        if gap <= 0:
            raise ValueError("price diagnostics received duplicate strike")
        difference = right["call_price"] - left["call_price"]
        tol = max(left["price_tolerance"], right["price_tolerance"])
        slope = difference / gap
        intervals.append(
            {
                "left_K": left["K"],
                "right_K": right["K"],
                "slope": slope,
                "monotonicity_violated": difference > tol,
                "slope_bound_violated": difference < -D * gap - tol or difference > tol,
                "slope_tolerance": tol / gap,
            }
        )
    for previous, current in zip(intervals, intervals[1:]):
        tol = previous["slope_tolerance"] + current["slope_tolerance"]
        convexity_checks.append(
            {
                "left_K": previous["left_K"],
                "middle_K": previous["right_K"],
                "right_K": current["right_K"],
                "slope_change": current["slope"] - previous["slope"],
                "tolerance": tol,
                "violated": current["slope"] < previous["slope"] - tol,
            }
        )
    return {
        "status": "numeric_failure" if failures or failed_actual else ("ok" if points else "no_nodes"),
        "n_points": len(points),
        "n_intervals": len(intervals),
        "n_convexity_triples": len(convexity_checks),
        "monotonicity_violations": sum(p["monotonicity_violated"] for p in intervals),
        "convexity_violations": sum(p["violated"] for p in convexity_checks),
        "slope_bound_violations": sum(p["slope_bound_violated"] for p in intervals),
        "price_bound_violations": bounds,
        "points": points,
        "intervals": intervals,
        "convexity_checks": convexity_checks,
        "numeric_failures": {"targets": failures, "actual_node_ids": failed_actual},
        "notes": [
            "Fixed F,D,tau Black call prices on selected nodes and valid targets only.",
            "Checks are not a continuous-strike or cross-maturity arbitrage certificate.",
            "Diagnostics never change factor eligibility.",
        ],
    }


def summarize(nodes_bundle: Mapping[str, Any], a: float) -> dict[str, Any]:
    """Return actual-expiry Level, left-minus-right Skew, and wing-average C."""
    a = _positive(a)
    if a is None:
        raise ValueError("wing distance must be finite and positive")
    nodes = nodes_bundle["nodes"]
    targets = {"left": _target(nodes, -a), "atm": _target(nodes, 0.0), "right": _target(nodes, a)}
    valid = {
        "level": targets["atm"]["valid"],
        "skew": targets["left"]["valid"] and targets["right"]["valid"],
    }
    all_targets = all(t["valid"] for t in targets.values())
    used_ids = {e["node_id"] for t in targets.values() for e in t["support"]} if all_targets else set()
    used_nodes = [n for n in nodes if n["node_id"] in used_ids]
    interior = [n["node_id"] for n in used_nodes if -a + EPS < n["k"] < a - EPS]
    valid["curvature"] = all_targets and len(used_nodes) >= 3 and bool(interior)
    reasons = {
        "level": None if valid["level"] else "atm_target_unavailable",
        "skew": None if valid["skew"] else "wing_target_unavailable",
        "curvature": (
            None
            if valid["curvature"]
            else (
                "target_unavailable"
                if not all_targets
                else (
                    "insufficient_distinct_support_nodes"
                    if len(used_nodes) < 3
                    else "no_interior_support_node"
                )
            )
        ),
    }
    scales = {
        "level": {"atm": 1.0},
        "skew": {"left": 1.0, "right": -1.0},
        "curvature": {"left": 0.5, "right": 0.5, "atm": -1.0},
    }
    coefficients = {f: _coefficients(targets, scales[f]) if valid[f] else {} for f in FACTORS}
    lookup = {n["node_id"]: n for n in nodes}
    values = {
        f: (
            math.fsum(c * lookup[node]["iv"] for node, c in coefficients[f].items())
            if valid[f]
            else None
        )
        for f in FACTORS
    }
    output = {
        **nodes_bundle["metadata"],
        "a": a,
        "maximum_local_gap": MAX_LOCAL_GAP,
        "implementation_version": IMPLEMENTATION_VERSION,
        **values,
        **{f + "_valid": valid[f] for f in FACTORS},
        **{f + "_reason": reasons[f] for f in FACTORS},
        "tau_valid": _positive(nodes_bundle["metadata"].get("tau")) is not None,
        "pool_present": True,
        "targets": targets,
        "factor_coefficients": coefficients,
        "curvature_support": {
            "distinct_node_count": len(used_nodes),
            "used_node_ids": sorted(used_ids),
            "interior_node_ids": interior,
            "identifiable": valid["curvature"],
        },
        "selected_node_lineage": [{k: v for k, v in node.items() if k != "sides"} for node in nodes],
        "node_counts": {"selected": len(nodes), "fallback": sum(n["fallback"] for n in nodes)},
        "sensitivity": _sensitivity(nodes, coefficients, valid),
        "price_diagnostics": _price_diagnostics(nodes_bundle, targets),
    }
    return output


def tensor_row(summary: Mapping[str, Any] | None) -> dict[str, Any]:
    """Economic-unit tensor row; no fitted scaling is applied by this module.

    A real pool with no IV differs from padding through pool_present. A future
    fitted transform must be applied to valid observations before zero-fill.
    """
    if summary is None or not summary.get("pool_present", True):
        return {"values": [0.0] * 4, "valid_masks": [False] * 4, "pool_present": False}
    keys = ("tau", "level", "skew", "curvature")
    masks = [bool(summary.get("tau_valid", _positive(summary.get("tau")) is not None))]
    masks.extend(bool(summary.get(f + "_valid", False)) for f in FACTORS)
    numbers = [_finite(summary.get(key)) for key in keys]
    masks = [mask and number is not None for mask, number in zip(masks, numbers)]
    return {
        "values": [number if mask else 0.0 for number, mask in zip(numbers, masks)],
        "valid_masks": masks,
        "pool_present": True,
    }
