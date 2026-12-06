"""C6 transparent state blocks. Pure frozen-dict reads; no actor or optimizer.

The caller owns account event processing, time publication, and candidate
registration. This module never queries a live account or searches a menu.
Civil nanoseconds follow the existing Asia/Shanghai, timezone-naive panels.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone, timedelta
from decimal import Decimal
import math
from typing import Mapping

VERSION = "HD-C6-STATE-v1"
PRODUCTS = (
    "510050",
    "510300",
    "510500",
    "588000",
    "588080",
    "159915",
    "159919",
    "159922",
    "HO",
    "IO",
    "MO",
)
ACTIONS = ("buy_open", "buy_close", "sell_open", "sell_close")
STATUSES = ("pass", "fail", "unknown", "not_evaluated")
CATEGORIES = {
    "product": PRODUCTS,
    "initial_direction": ("long", "short"),
    "authority": ("A", "B"),
    "mode": ("ordinary", "risk_reduction", "residual_cleanup", "unified_exit", "waiting", "closed"),
    "session": ("AM", "PM"),
    "option_type": ("C", "P"),
    "pool_kind": ("standard", "adjusted"),
    "price_unit": ("cny_per_underlying_unit", "index_points"),
    "settlement_kind": ("physical", "cash"),
    "action": ACTIONS,
    "order_phase": ("activation_delay", "active_pending", "cancel_requested"),
}
GLOBAL_NAMES = (
    "log_initial_capital_100000",
    "nav_over_E0",
    "available_over_E0",
    "margin_over_E0",
    "reserve_over_E0",
    "freeze_over_E0",
    "remaining_management_minutes",
    "civil_minute_of_day",
    "cleanup_remaining_minutes",
)
LEG_NAMES = (
    "log_moneyness_F",
    "tau_years",
    "log1p_multiplier",
    "log1p_long",
    "log1p_short",
    "log1p_closeable_long",
    "log1p_closeable_short",
    "log1p_locked_long",
    "log1p_locked_short",
    "log1p_reserved_long",
    "log1p_reserved_short",
)
ROLES = ("held", "candidate", "order_ref", "core_ref", "observation_only")
CORE_NAMES = ("log1p_initial_long", "log1p_initial_short")
ORDER_NAMES = (
    "log1p_remaining",
    "freeze_over_E0",
    "activation_remaining_minutes",
    "elapsed_wait_minutes",
    "deadline_remaining_minutes",
)
RISK_NAMES = (
    "mid_iv",
    "unit_delta_shock_over_E0",
    "unit_gamma_shock_over_E0",
    "unit_vega_shock_over_E0",
)
SURFACE_NAMES = ("tau", "level", "skew", "curvature")
RV_NAMES = (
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
RV_COVERAGES = ("15", "60", "days_5", "days_22")
LIVE_STATUSES = frozenset(("pending", "activation_delay", "active_pending", "cancel_requested"))


def plain(value):
    """Detach dataclasses while retaining exact Decimal/int facts."""
    if is_dataclass(value):
        return plain(asdict(value))
    if isinstance(value, Mapping):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    return deepcopy(value)


def number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def ns(value):
    if isinstance(value, datetime):
        if value.tzinfo:
            value = value.astimezone(timezone(timedelta(hours=8))).replace(tzinfo=None)
        delta = value - datetime(1970, 1, 1)
        return (delta.days * 86400 + delta.seconds) * 10**9 + delta.microseconds * 1000
    if isinstance(value, str):
        try:
            return ns(datetime.fromisoformat(value))
        except ValueError:
            return None
    if value is None or isinstance(value, bool):
        return None
    # Preserve exact integer nanoseconds; never pass int64 through float.
    try:
        result = int(value)
        return result if result == value else None
    except (ValueError, TypeError, OverflowError):
        return None


def dt(value):
    return datetime(1970, 1, 1) + timedelta(microseconds=value // 1000)


def session_id(value):
    t = dt(value)
    sec = t.hour * 3600 + t.minute * 60 + t.second + t.microsecond / 1e6
    # Session IDs are calendar-clock labels, not certification of an open day.
    part = "AM" if 34200 <= sec <= 41400 else "PM" if 46800 <= sec <= 54000 else None
    return None if part is None else t.date().isoformat() + "-" + part


def _nonnegative(value):
    v = number(value)
    return v if v is not None and v >= 0 else None


def _flag(value):
    if value is None:
        return False
    try:
        return bool(value) if math.isfinite(float(value)) else False
    except (TypeError, ValueError):
        return False


def _qty(value):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, Decimal):
        return (
            int(value)
            if value.is_finite() and value >= 0 and value == value.to_integral_value()
            else None
        )
    # NumPy integer scalars expose __index__, preserving exact account integers.
    if hasattr(value, "__index__"):
        exact = value.__index__()
        return exact if exact >= 0 else None
    v = _nonnegative(value)
    return int(v) if v is not None and v == int(v) else None


def _logq(value):
    v = _qty(value)
    return None if v is None else math.log1p(v)


def _ratio(value, capital):
    v = number(value)
    return None if v is None or capital is None else v / capital


def _vector(names, values, categories=None):
    values = [number(v) for v in values]
    masks = [v is not None for v in values]
    encoded = [v if ok else 0.0 for v, ok in zip(values, masks)]
    flat_names, flat = [], []
    for name, value, valid in zip(names, encoded, masks):
        flat_names.extend((name, name + "_valid"))
        flat.extend((value, float(valid)))
    cats = {}
    for name, label in (categories or {}).items():
        labels = CATEGORIES[name]
        valid = label in labels
        one_hot = [float(valid and label == x) for x in labels]
        cats[name] = {"labels": list(labels), "label": label, "known": valid, "one_hot": one_hot}
        flat_names.extend(name + "=" + x for x in labels)
        flat_names.append(name + "_known")
        flat.extend(one_hot + [float(valid)])
    return {
        "names": list(names),
        "values": encoded,
        "masks": masks,
        "categories": cats,
        "flat_names": flat_names,
        "flat_values": flat,
        "width": len(flat),
    }


def _visible(record, at):
    for key in ("known_at_ns", "published_ns", "effective_from_ns", "numeric_terms_visible_from_ns"):
        stamp = ns(record.get(key))
        if stamp is not None and stamp > at:
            return False
    return True


def select_snapshot(snapshots, decision_ns):
    """Select ONE published slot, never the last non-null value per component."""
    decision = ns(decision_ns)
    if decision is None:
        raise ValueError("exact decision_ns required")
    eligible = []
    for raw in snapshots:
        row = plain(raw)
        at = ns(row.get("asof_ns"))
        published = ns(row.get("published_ns", row.get("asof_ns")))
        if at is not None and published is not None and at <= published <= decision:
            eligible.append((at, published, row))
    if not eligible:
        return None
    eligible.sort(key=lambda x: (x[0], x[1]))
    latest = eligible[-1]
    if sum((a, b) == latest[:2] for a, b, _ in eligible) > 1:
        raise ValueError("duplicate common publication slot")
    return latest[2]


def _component(record, slot, decision):
    """Require exact common-slot binding and reject declared future sources."""
    if not isinstance(record, Mapping) or slot is None:
        return None
    if "asof_ns" in record and ns(record["asof_ns"]) != slot:
        return None
    for key in ("source_time_ns", "selection_cutoff_ns", "known_at_ns"):
        stamp = ns(record.get(key))
        if stamp is not None and stamp > slot:
            return None
    published = ns(record.get("published_ns"))
    if published is not None and published > decision:
        return None
    return plain(record)


def _micro(record, current_segment):
    """Preserve encoded history; invalidate only current-book fields on reopening."""
    if record is None:
        return None
    result = plain(record)
    names = list(result.get("names", ()))
    values = list(result.get("values", ()))
    if len(names) != len(values) or not all(number(v) is not None for v in values):
        raise ValueError("micro names/finite encoded values mismatch")
    if not current_segment:
        current = (
            "relative_spread",
            "spread_ticks",
            "bid_size1",
            "ask_size1",
            "age_seconds",
            "bid_price",
            "ask_price",
            "buy_price",
            "sell_price",
        )
        # The engine provides current_field_names when exact transform names differ.
        declared = set(result.get("current_field_names", ()))
        for i, name in enumerate(names):
            if name in declared or any(name.startswith(x) for x in current):
                values[i] = 0.0
        # C6 frozen M0 layout: 5 alternating value/mask pairs + 2 side bits.
        if len(values) in (12, 24, 38, 46):
            values[:12] = [0.0] * 12
    result.update(
        names=names,
        values=values,
        current_book_same_segment=current_segment,
        historical_feature_rules_unchanged=True,
    )
    return result


def _actions(record, current_segment):
    if record is None:
        return {"status": "not_evaluated", "reason": "component_missing_at_common_slot"}
    out = plain(record)
    out["current_book_same_segment"] = current_segment
    out["execution_recheck_required"] = True
    if not current_segment:
        for action in ACTIONS:
            out[action + "_cost_known"] = False
            for field in ("premium_cashflow", "estimated_fee", "estimated_cash_delta"):
                out[action + "_" + field] = None
        for side in ("buy", "sell"):
            out[side + "_quote_status"] = "fail"
            out[side + "_quote_reason"] = "not_current_open_segment"
            for field in (
                "necessary_price",
                "necessary_depth",
                "tick_value",
                "estimated_impact",
                "spread_cost_vs_mid_diagnostic",
            ):
                out[side + "_" + field] = None
        if isinstance(out.get("actions"), Mapping):
            for action in out["actions"].values():
                action["cost_known"] = False
                action.setdefault("status", {})["quote"] = {
                    "status": "fail",
                    "reason": "not_current_open_segment",
                }
                for field in (
                    "necessary_price",
                    "necessary_depth",
                    "estimated_impact",
                    "premium_cashflow",
                    "estimated_fee",
                    "estimated_cash_delta",
                ):
                    action[field] = None
    return out


def _surface(record):
    record = record or {}
    values = [record.get(k) for k in SURFACE_NAMES]
    # Accept the existing B2 tensor_row form without reinterpreting its masks.
    if "values" in record and "valid_masks" in record:
        if len(record["values"]) != 4 or len(record["valid_masks"]) != 4:
            raise ValueError("B2 surface width must be four values/four masks")
        values = [v if m else None for v, m in zip(record["values"], record["valid_masks"])]
    else:
        values = [
            v if record.get(k + "_valid", k == "tau" and number(v) is not None) else None
            for k, v in zip(SURFACE_NAMES, values)
        ]
    return _vector(SURFACE_NAMES, values)


def _rv(record):
    record = record or {}
    source = record.get("observation", record)
    if "names" in source:
        if (
            tuple(source["names"]) != RV_NAMES
            or len(source.get("values", ())) != 11
            or len(source.get("masks", ())) != 11
        ):
            raise ValueError("RV component must use existing eleven-field order")
        values = [number(v) if bool(m) else None for v, m in zip(source["values"], source["masks"])]
        coverage_map = dict(zip(source.get("coverage_names", ()), source.get("coverage_values", ())))
    else:
        fields = source.get("features", {})
        masks = source.get("masks", {})
        values = [fields.get(k) if masks.get(k, fields.get(k) is not None) else None for k in RV_NAMES]
        coverage_map = source.get("coverages", {})
    numeric = _vector(RV_NAMES, values)
    coverage = [number(coverage_map.get(k)) for k in RV_COVERAGES]
    # Original adapter is 26 positions. Missing component invalidates the block;
    # unavailable coverage remains explicitly marked, not claimed as observed zero.
    return {
        **numeric,
        "coverage_names": list(RV_COVERAGES),
        "coverage_values": [v if v is not None else 0.0 for v in coverage],
        "coverage_known": [v is not None for v in coverage],
        "flat_names": numeric["flat_names"] + ["coverage_" + x for x in RV_COVERAGES],
        "flat_values": numeric["flat_values"] + [v if v is not None else 0.0 for v in coverage],
        "width": 26,
        "component_present": bool(record),
    }


def _risk(record, meta, capital):
    record = record or {}
    # Never fall back from formal fields to diagnostic fields.
    iv = number(record.get("formal_mid_iv", record.get("mid_iv")))
    formal = _flag(record.get("research_eligible", record.get("formal_complete", True)))
    if not formal:
        iv = None
    F = number(record.get("F_formal", record.get("F")))
    mult = number(meta.get("multiplier"))
    values = [iv]
    raw_units = {}
    for name, power, scale in (
        ("delta_f", 1, 0.01),
        ("gamma_f", 2, 0.5 * 0.01**2),
        ("vega_raw", 0, 0.01),
    ):
        g = number(record.get("formal_" + name, record.get(name))) if formal else None
        valid = (
            g is not None and mult is not None and mult > 0 and (power == 0 or F is not None and F > 0)
        )
        unit = g * mult * ((F**power) if power else 1) * scale if valid else None
        raw_units[name] = unit
        values.append(None if unit is None or capital is None else unit / capital)
    return {
        **_vector(RISK_NAMES, values),
        "unit_shock_cny": raw_units,
        "raw_source": plain(record),
        "normalized_only_if_E0_known": True,
    }


def _portfolio(legs, capital):
    result = {}
    held = [r for r in legs if r["roles"]["held"]]
    for name in ("delta_f", "gamma_f", "vega_raw"):
        amounts, missing = [], []
        for leg in held:
            pos = leg["exact_inventory"]
            long, short = _qty(pos.get("long")), _qty(pos.get("short"))
            unit = leg["risk"]["unit_shock_cny"][name]
            if long is None or short is None:
                missing.append(leg["contract_id"])
            elif long == short:
                amounts.append(0.0)  # Exact net-zero risk, while gross inventory survives.
            elif unit is None:
                missing.append(leg["contract_id"])
            else:
                amounts.append((long - short) * unit)
        partial = math.fsum(amounts)
        complete = None if missing else partial
        result[name] = {
            "known_partial_cny": partial,
            "complete_cny": complete,
            "known_partial_over_E0": _ratio(partial, capital),
            "complete_over_E0": _ratio(complete, capital),
            "missing_contract_ids": missing,
            "complete_valid": not missing,
            "structural_zero": not held,
        }
    return result


def build_state(
    decision_ns,
    product_id,
    *,
    account_facts=None,
    account_summary=None,
    core_reference=(),
    candidates=(),
    metadata=None,
    observed_contracts=(),
    snapshots=(),
    branch="J",
    h_previews=(),
    j_solver_output=None,
    decision_segment_id=None,
    market_open=None,
):
    """Build detached transparent blocks; see STATE_API.md for all input contracts."""
    decision = ns(decision_ns)
    if decision is None or branch not in ("J", "H"):
        raise ValueError("exact decision and J/H branch required")
    if j_solver_output is not None or branch == "J" and h_previews:
        raise ValueError("J actor cannot receive this-decision solver results")
    product = str(product_id)
    facts = plain(account_facts) if account_facts is not None else None
    if facts is not None and not isinstance(facts, dict):
        raise TypeError("account_facts must be a frozen mapping, not a live account")
    facts = facts or {}
    has_account = account_facts is not None
    if has_account and any(
        not isinstance(facts.get(k), Mapping) for k in ("positions", "orders", "registrations")
    ):
        raise ValueError("frozen account requires complete positions/orders/registrations tables")
    if has_account and str(facts.get("product", product)) != product:
        raise ValueError("account/product mismatch")
    fact_at = ns(facts.get("asof_ns", facts.get("now")))
    if has_account and fact_at != decision:
        raise ValueError("account facts must be frozen after events at decision time")
    summary = plain(account_summary or {})
    if summary and ns(summary.get("asof_ns")) != decision:
        raise ValueError("account summary must be bound to decision time")
    if summary and not has_account:
        raise ValueError("no-account state cannot fabricate an account summary")
    capital = number(facts.get("initial_capital"))
    if has_account and (capital is None or capital <= 0):
        raise ValueError("E0 must be positive")
    snapshot = select_snapshot(snapshots, decision)
    slot = ns(snapshot.get("asof_ns")) if snapshot else None
    if snapshot and str(snapshot.get("product_id", product)) != product:
        raise ValueError("snapshot/product mismatch")
    dsegment = (
        decision_segment_id
        if decision_segment_id is not None
        else facts.get("session", session_id(decision))
    )
    is_open = (
        bool(facts.get("market_open", session_id(decision) is not None))
        if market_open is None
        else bool(market_open)
    )
    same_segment = bool(
        snapshot
        and dsegment
        and snapshot.get("segment_id") == dsegment
        and is_open
        and not snapshot.get("closed_segment_observation", False)
    )
    lag = None if slot is None else (decision - slot) / 1e9
    smeta = plain(metadata or {})
    for cid, contract in facts.get("contracts", {}).items():
        smeta[str(cid)] = {**plain(contract), **smeta.get(str(cid), {})}
    smeta = {str(k): v for k, v in smeta.items()}
    positions = {str(k): plain(v) for k, v in facts.get("positions", {}).items()}
    orders = [plain(v) for v in facts.get("orders", {}).values()]
    orders = sorted(
        (o for o in orders if o.get("status") in LIVE_STATUSES), key=lambda o: str(o["order_id"])
    )
    candidates = sorted(
        (plain(c) for c in candidates),
        key=lambda c: (str(c["contract_id"]), str(c.get("candidate_id", c.get("template_id", "")))),
    )
    cores = sorted((plain(c) for c in core_reference), key=lambda c: str(c["contract_id"]))
    roles, registrations = {}, {}

    def add(cid, role):
        cid = str(cid)
        roles.setdefault(cid, set()).add(role)

    for cid, p in positions.items():
        # An existing position with an unknown side is not a known empty
        # position. Keep its identity so portfolio risk cannot become a false
        # structural zero merely because both quantity fields are missing.
        if _qty(p.get("long")) != 0 or _qty(p.get("short")) != 0:
            add(cid, "held")
    for candidate in candidates:
        if not _visible(candidate, decision):
            continue
        cid = str(candidate["contract_id"])
        add(cid, "candidate")
        registrations.setdefault(cid, []).append(candidate)
    for order in orders:
        add(order["contract_id"], "order_ref")
    for core in cores:
        if not _visible(core, decision):
            raise ValueError("future initial-core reference supplied")
        add(core["contract_id"], "core_ref")
    for observed in observed_contracts:
        record = {"contract_id": observed} if isinstance(observed, str) else plain(observed)
        if record.get("is_observed_member", True) and _visible(record, decision):
            add(record["contract_id"], "observation_only")
    ids = sorted(roles)
    indices = {cid: i for i, cid in enumerate(ids)}
    # Exact integer resource facts from the frozen engine tables only.
    locked, reserved = {}, {}
    for reg in facts.get("registrations", {}).values():
        for side in ("long", "short"):
            for cid, quantity in reg.get(side + "_locks", ()):
                q = _qty(quantity)
                if q is None:
                    raise ValueError("invalid frozen registration quantity")
                key = (str(cid), side)
                locked[key] = locked.get(key, 0) + q
    for order in orders:
        remaining = _qty(order.get("remaining"))
        if remaining is None:
            raise ValueError("invalid live order remaining quantity")
        if order["action"] in ("buy_close", "sell_close"):
            side = "short" if order["action"] == "buy_close" else "long"
            key = (str(order["contract_id"]), side)
            reserved[key] = reserved.get(key, 0) + remaining
    # A malformed registration can name a contract absent from the identity
    # union. Complete positions certify absent inventory as zero, so validate
    # every reserved resource before per-leg construction can skip it.
    for cid, side in locked.keys() | reserved.keys():
        q = _qty(positions[cid].get(side)) if cid in positions else 0
        unavailable = locked.get((cid, side), 0) + reserved.get((cid, side), 0)
        if q is not None and unavailable > q:
            raise ValueError("negative exact closeable quantity; reconcile frozen ledger")
    legs = []
    contract_components = snapshot.get("contracts", {}) if snapshot else {}
    for cid in ids:
        meta = smeta.get(cid, {})
        meta_known = _visible(meta, decision) and _flag(meta.get("compatibility_valid", True))
        # Unknown metadata is kept for auditing but cannot supply economic values.
        numeric_meta = meta if meta_known else {}
        row = _component(contract_components.get(cid), slot, decision)
        r = row or {}
        risk_source = _component(r.get("iv_risk"), slot, decision)
        risk = _risk(risk_source if meta_known else None, numeric_meta, capital)
        inventory = {}
        for side in ("long", "short"):
            q = (
                _qty(positions[cid].get(side))
                if has_account and cid in positions
                else 0 if has_account else None
            )
            lock = locked.get((cid, side), 0) if has_account else None
            pend = reserved.get((cid, side), 0) if has_account else None
            close = q - lock - pend if q is not None and lock is not None and pend is not None else None
            if close is not None and close < 0:
                raise ValueError("negative exact closeable quantity; reconcile frozen ledger")
            inventory.update(
                {side: q, "locked_" + side: lock, "reserved_" + side: pend, "closeable_" + side: close}
            )
        F = number((risk_source or {}).get("F_formal", (risk_source or {}).get("F")))
        K = number(numeric_meta.get("strike", numeric_meta.get("K")))
        moneyness = math.log(K / F) if K is not None and K > 0 and F is not None and F > 0 else None
        tau = number((risk_source or {}).get("tau")) if meta_known else None
        multiplier = number(numeric_meta.get("multiplier"))
        num = [
            moneyness,
            tau,
            math.log1p(multiplier) if multiplier is not None and multiplier > 0 else None,
        ] + [
            _logq(inventory.get(k))
            for k in (
                "long",
                "short",
                "closeable_long",
                "closeable_short",
                "locked_long",
                "locked_short",
                "reserved_long",
                "reserved_short",
            )
        ]
        categories = {
            "product": numeric_meta.get("product_id", numeric_meta.get("product")),
            "option_type": numeric_meta.get("option_type"),
            "pool_kind": numeric_meta.get("pool_kind"),
            "price_unit": numeric_meta.get("price_unit"),
            "settlement_kind": numeric_meta.get("settlement_kind"),
        }
        identity = _vector(LEG_NAMES, num, categories)
        role_flags = {k: k in roles[cid] for k in ROLES}
        identity["flat_names"].extend("role_" + k for k in ROLES)
        identity["flat_values"].extend(float(role_flags[k]) for k in ROLES)
        identity["width"] += len(ROLES)
        pool = numeric_meta.get("pool_id")
        legs.append(
            {
                "row_present": True,
                "contract_id": cid,
                "leg_index": indices[cid],
                "pool_id": None if pool is None else str(pool),
                "roles": role_flags,
                "identity": identity,
                "exact_inventory": inventory,
                "metadata": plain(meta),
                "candidate_registrations": registrations.get(cid, []),
                "micro": _micro(_component(r.get("micro"), slot, decision), same_segment),
                "risk": risk,
                "action_context": _actions(
                    _component(r.get("action_context"), slot, decision), same_segment
                ),
                "context_present": row is not None,
                "observation_is_permission": False,
            }
        )
    pools = []
    for pid in sorted({leg["pool_id"] for leg in legs if leg["pool_id"] is not None}):
        p = _component((snapshot.get("pools", {}) if snapshot else {}).get(pid), slot, decision)
        source = p or {}
        indices_in_pool = [i for i, leg in enumerate(legs) if leg["pool_id"] == pid]
        surface = _component(source.get("surface"), slot, decision)
        chain = _component(source.get("micro"), slot, decision)
        pools.append(
            {
                "row_present": True,
                "pool_id": pid,
                "leg_indices": indices_in_pool,
                "surface": _surface(surface),
                "micro": plain(chain),
                "context_present": p is not None,
                "risk": (
                    _portfolio([legs[i] for i in indices_in_pool], capital) if has_account else None
                ),
            }
        )
    pool_indices = {p["pool_id"]: i for i, p in enumerate(pools)}
    for leg in legs:
        leg["pool_index"] = pool_indices.get(leg["pool_id"])
    core_rows = []
    for core in cores:
        core_rows.append(
            {
                "row_present": True,
                "contract_id": str(core["contract_id"]),
                "leg_index": indices[str(core["contract_id"])],
                "raw": core,
                "numeric": _vector(
                    CORE_NAMES, [_logq(core.get("initial_long")), _logq(core.get("initial_short"))]
                ),
            }
        )
    order_rows = []
    for order in orders:
        submitted = ns(order.get("submitted_at_ns", order.get("submitted_at")))
        deadline = ns(order.get("deadline_ns", order.get("deadline")))
        if submitted is not None and submitted > decision:
            raise ValueError("future submitted order in frozen account")
        activate = None if submitted is None else max(0, (submitted + 10**9 - decision) / (60 * 10**9))
        elapsed = None if submitted is None else (decision - submitted) / (60 * 10**9)
        wait = None if deadline is None else (deadline - decision) / (60 * 10**9)
        phase = (
            "cancel_requested"
            if order.get("cancel_requested")
            else None if activate is None else "activation_delay" if activate > 0 else "active_pending"
        )
        order_rows.append(
            {
                "row_present": True,
                "order_id": str(order["order_id"]),
                "contract_id": str(order["contract_id"]),
                "leg_index": indices[str(order["contract_id"])],
                "raw": order,
                "numeric": _vector(
                    ORDER_NAMES,
                    [
                        _logq(order["remaining"]),
                        _ratio(order.get("freeze"), capital),
                        activate,
                        elapsed,
                        wait,
                    ],
                    {"action": order.get("action"), "order_phase": phase},
                ),
            }
        )
    minute = (decision % (86400 * 10**9)) / (60 * 10**9)
    glob = _vector(
        GLOBAL_NAMES,
        [None if capital is None else math.log(capital / 100000)]
        + [
            _ratio(summary.get(k), capital)
            for k in ("nav", "available_cash", "margin", "reserve", "order_freeze")
        ]
        + [
            summary.get("remaining_management_minutes"),
            minute,
            summary.get("cleanup_remaining_minutes"),
        ],
        {
            "product": product,
            "initial_direction": summary.get("initial_direction"),
            "authority": summary.get("authority"),
            "mode": summary.get("mode"),
            "session": None if not dsegment else dsegment.rsplit("-", 1)[-1],
        },
    )
    previews = []

    def contains_forbidden_future(value):
        if isinstance(value, Mapping):
            forbidden = (
                "future_actual",
                "future_price",
                "future_return",
                "realized_future",
                "terminal_pnl",
                "final_recovery",
                "hindsight",
            )
            return any(
                any(part in str(k).lower() for part in forbidden) or contains_forbidden_future(v)
                for k, v in value.items()
            )
        return isinstance(value, (list, tuple)) and any(contains_forbidden_future(v) for v in value)

    for preview in h_previews:
        preview = plain(preview)
        if (
            ns(preview.get("asof_ns", preview.get("snapshot_at"))) != decision
            or not _visible(preview, decision)
            or preview.get("actual_execution", False)
            or preview.get("future_data_read", False)
            or preview.get("future_fill_guaranteed", False)
            or contains_forbidden_future(preview)
        ):
            raise ValueError("H candidate preview must use frozen current information only")
        previews.append(preview)
    rv = _component(snapshot.get("rv"), slot, decision) if snapshot else None
    relations = []
    for rid, reg in sorted(facts.get("registrations", {}).items()):
        relations.append(
            {
                "registration_id": str(rid),
                "raw": plain(reg),
                "long_locks": [
                    {"leg_index": indices.get(str(cid)), "contract_id": str(cid), "quantity": q}
                    for cid, q in reg.get("long_locks", ())
                ],
                "short_locks": [
                    {"leg_index": indices.get(str(cid)), "contract_id": str(cid), "quantity": q}
                    for cid, q in reg.get("short_locks", ())
                ],
                "margin_discount_inferred": False,
            }
        )
    return {
        "version": VERSION,
        "branch": branch,
        "product_id": product,
        "decision_ns": decision,
        "clock": {
            "snapshot_asof_ns": slot,
            "snapshot_lag_seconds": lag,
            "lag_valid": lag is not None,
            "decision_segment_id": dsegment,
            "snapshot_segment_id": snapshot.get("segment_id") if snapshot else None,
            "current_book_same_segment": same_segment,
            "market_open": is_open,
        },
        "global_account": {
            "numeric": glob,
            "account_present": has_account,
            "summary_present": bool(summary),
        },
        "core_reference": core_rows,
        "legs": legs,
        "orders": order_rows,
        "expiry_pools": pools,
        "inventory_relations": relations,
        "market_rv": _rv(rv),
        "portfolio_risk": _portfolio(legs, capital) if has_account else None,
        "action_context": {
            "candidates": [c for values in registrations.values() for c in values],
            "h_current_previews": previews,
            "optimizer_implemented": False,
            "permission_inferred_from_membership": False,
        },
        "exact_ledger_facts": plain(facts) if has_account else None,
        "account_summary_raw": plain(summary),
        "network_implemented": False,
        "combination_margin_privilege_inferred": False,
    }


def pad_states(states, *, capacities=None):
    """Ragged-state batching. Padding is explicit; too-small capacity raises."""
    names = ("legs", "orders", "expiry_pools", "core_reference")
    states = [plain(s) for s in states]
    widths = {name: max((len(s[name]) for s in states), default=0) for name in names}
    for name, requested in (capacities or {}).items():
        if name not in widths or not isinstance(requested, int) or requested < widths[name]:
            raise ValueError("padding capacity cannot truncate real objects")
        widths[name] = requested
    for state in states:
        for name in names:
            state[name] += [{"row_present": False} for _ in range(widths[name] - len(state[name]))]
    return {"states": states, "capacities": widths, "padding_has_no_identity_or_permission": True}


def block_schema():
    """Machine-readable field order; widths are per object, never total RL size."""

    def schema(names, cats=(), roles=()):
        demo = _vector(names, [None] * len(names), {key: None for key in cats})
        return {
            "numeric_names": list(names),
            "value_mask_order": "interleaved",
            "category_order": list(cats),
            "role_bits": list(roles),
            "flat_names": demo["flat_names"] + ["role_" + r for r in roles],
            "width": demo["width"] + len(roles),
        }

    return {
        "version": VERSION,
        "category_dictionaries": {k: list(v) for k, v in CATEGORIES.items()},
        "global_account": schema(
            GLOBAL_NAMES, ("product", "initial_direction", "authority", "mode", "session")
        ),
        "leg_identity": schema(
            LEG_NAMES, ("product", "option_type", "pool_kind", "price_unit", "settlement_kind"), ROLES
        ),
        "core_reference": schema(CORE_NAMES),
        "order": schema(ORDER_NAMES, ("action", "order_phase")),
        "leg_unit_risk": schema(RISK_NAMES),
        "expiry_surface": schema(SURFACE_NAMES),
        "market_rv": {
            "numeric_names": list(RV_NAMES),
            "coverage_names": list(RV_COVERAGES),
            "width": 26,
            "coverage_known_sidecar": True,
            "source_fields_unchanged": True,
        },
        "micro_per_leg": {
            "M0": 12,
            "M1": 24,
            "M2": 38,
            "M3": 46,
            "producer": "C6 micro encoding engine",
        },
        "micro_per_pool": {"M3": 8},
        "clock": {"values": ["snapshot_lag_seconds"], "masks": ["lag_valid"], "width": 2},
        "row_present_and_relations": "separate structural sidecars, no Top-K truncation",
        "action_context": "structured external registrations/cost parameters/status; no invented fixed action width",
        "risk_aggregation": "complete and known partial separate; exact net-zero does not erase gross inventory",
        "exact_ledger": "detached facts, never replaced by transformed numbers",
        "fit_parameters": None,
        "total_RL_width_frozen": False,
        "neural_architecture_implemented": False,
    }
