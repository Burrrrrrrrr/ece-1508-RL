"""Independent cash, objective and control checks for J's frozen snapshots."""

import math


TOLERANCE = 1e-6
RISK_NAMES = ("delta", "gamma", "vega")


def _quote_available(leg, side):
    depth = leg.get(f"{side}_depth")
    fee = leg.get(f"{side}_fee_cny")
    return type(depth) is int and depth > 0 and fee is not None and math.isfinite(fee) and fee >= 0


def _permission_limits(leg, core_pools):
    current = leg["quantity"]
    closeable = leg["closeable"]
    if leg.get("cover_id"):
        lo = -math.inf if leg["covered_open_allowed"] else 0
        hi = closeable
    elif leg["role"] == "core":
        lo = -closeable if current > 0 else 0
        hi = closeable if current < 0 else 0
    elif leg["role"] == "auxiliary" and current >= 0:
        lo = -closeable
        hi = math.inf if leg["pool_id"] in core_pools else 0
    else:
        raise ValueError(f"Invalid inventory role for {leg['contract_id']}")
    if not _quote_available(leg, "sell"):
        lo = 0
    if not _quote_available(leg, "buy"):
        hi = 0
    return lo, hi


def _trade_cash_components(leg, lots, side):
    """Return signed execution premium plus separately measured friction."""
    halfspread = leg["halfspread_cny"]
    depth = leg[f"{side}_depth"]
    consumed = leg[f"{side}_consumed"]
    fee = lots * leg[f"{side}_fee_cny"]
    before = max(consumed - depth, 0.0)
    after = max(consumed + lots - depth, 0.0)
    impact = (after * math.sqrt(after) - before * math.sqrt(before)) * (
        2.0 * leg["tick_cny"] / (3.0 * math.sqrt(depth))
    )
    sign = 1 if side == "buy" else -1
    premium = sign * lots * (leg["mid_cny"] + sign * halfspread)
    return premium, lots * halfspread, fee, impact


def coverage_error(legs, quantities):
    used = {}
    current = {
        leg["contract_id"]: leg["quantity"] + quantities.get(leg["contract_id"], 0) for leg in legs
    }
    for leg in legs:
        cover = leg.get("cover_id")
        if cover is not None:
            used[cover] = used.get(cover, 0) + max(0, -current[leg["contract_id"]])
    return max([0.0, *(x - current[cid] for cid, x in used.items())])


def evaluate_point(row, quantities, controls, scales):
    """Re-evaluate one signed trade using the accepted inputs and plain Python."""
    snapshot = row["snapshot"]
    legs = snapshot["legs"]
    e0 = snapshot["E0"]
    low, high = (row["bounds_lots"][key] for key in ("low", "high"))
    ids = {leg["contract_id"] for leg in legs}
    if len(ids) != len(legs) or not ids.issuperset(quantities):
        raise ValueError("Quantities must refer to unique registered contracts.")
    if len(low) != len(legs) or len(high) != len(legs):
        raise ValueError("Incomplete registered quantity bounds.")
    trade = {leg["contract_id"]: float(quantities.get(leg["contract_id"], 0.0)) for leg in legs}
    if not all(map(math.isfinite, trade.values())):
        raise ValueError("Non-finite signed trade quantity.")
    core_pools = {leg["pool_id"] for leg in legs if leg["role"] == "core"}
    trade_cash = []
    position_pairs = []
    bound_violations = []
    direction_violations = []
    missing_quotes = []
    bound_slack = {}
    for leg, bound_lo, bound_hi in zip(legs, low, high, strict=True):
        cid = leg["contract_id"]
        amount = trade[cid]
        position_pairs.append((leg, leg["quantity"] + amount))
        permitted_lo, permitted_hi = _permission_limits(leg, core_pools)
        direction_violations.append(max(0.0, permitted_lo - amount, amount - permitted_hi))
        bound_violations.append(max(0.0, bound_lo - amount, amount - bound_hi))
        bound_slack[cid] = {"lower": amount - bound_lo, "upper": bound_hi - amount}
        if amount == 0.0:
            continue
        side = "buy" if amount > 0 else "sell"
        if not _quote_available(leg, side):
            missing_quotes.append({"contract_id": cid, "side": side})
            continue
        trade_cash.append(_trade_cash_components(leg, abs(amount), side))

    inventory_violation = max(coverage_error(legs, trade), *bound_violations, *direction_violations)
    if missing_quotes:
        return {
            "objective": None,
            "feasible": False,
            "quantities": trade,
            "inventory_violation_lots": inventory_violation,
            "missing_trade_quotes": missing_quotes,
        }
    premium = math.fsum(part[0] for part in trade_cash)
    spread = math.fsum(part[1] for part in trade_cash)
    fee = math.fsum(part[2] for part in trade_cash)
    impact = math.fsum(part[3] for part in trade_cash)
    cost = math.fsum((spread, fee, impact))
    cash = math.fsum((snapshot["cash"], -premium, -fee, -impact))
    margin = math.fsum(
        max(-remaining, 0.0) * leg["short_margin_cny"] for leg, remaining in position_pairs
    )
    available = math.fsum((cash, -snapshot["fee_payable"], -snapshot["freeze"], -margin))
    slacks = {"cash": cash, "reserve": available - 0.05 * e0, "margin": 0.5 * snapshot["nav"] - margin}
    funding_violation = max(0.0, -min(slacks.values()))

    risk = [
        math.fsum(remaining * leg["unit_risk"][i] for leg, remaining in position_pairs)
        for i in range(3)
    ]
    risk_scales = scales["risk_scales"]
    targets = [2.0 * scale * z for scale, z in zip(risk_scales, controls[:3], strict=True)]
    target_residual = [value - target for value, target in zip(risk, targets, strict=True)]
    mismatch = (
        math.fsum((r / scale) ** 2 for r, scale in zip(target_residual, risk_scales, strict=True)) / 3.0
    )
    scenario_loss = {
        name: math.fsum(
            coef * remaining for coef, (_, remaining) in zip(scenario, position_pairs, strict=True)
        )
        for name, scenario in zip(snapshot["scenario_names"], snapshot["scenario_losses"], strict=True)
    }
    worst_loss = max([0.0, *scenario_loss.values()])
    pool_risk = {
        pool: [
            math.fsum(
                remaining * leg["unit_risk"][i]
                for leg, remaining in position_pairs
                if leg["pool_id"] == pool
            )
            for i in range(3)
        ]
        for pool in sorted({leg["pool_id"] for leg in legs})
    }
    pool_gross = (
        math.fsum(
            abs(value) / scale
            for values in pool_risk.values()
            for value, scale in zip(values, risk_scales, strict=True)
        )
        / 3.0
    )
    stress = 0.5 * (worst_loss / scales["stress_scale"] + pool_gross)
    cost_term = cost / (e0 * scales["cost_scale"])
    margin_term = margin / (0.5 * e0)
    regularization = scales["epsilon"] * math.fsum(n**2 for n in trade.values())
    u = controls[3] * scales["intervention_max"]
    pressure_weight = controls[4] * scales["stress_max"]
    margin_weight = controls[5] * scales["margin_max"]
    objective = math.fsum(
        (
            cost_term,
            regularization,
            u * mismatch,
            u * pressure_weight * stress,
            u * margin_weight * margin_term,
        )
    )
    complete = all(map(math.isfinite, (objective, cash, available, margin, *risk)))
    return {
        "objective": objective,
        "feasible": complete
        and inventory_violation <= TOLERANCE
        and funding_violation / e0 <= TOLERANCE,
        "quantities": trade,
        "e_after": risk,
        "e_target": targets,
        "target_residual": target_residual,
        "risk_mismatch": mismatch,
        "stress_term": stress,
        "loss_max": worst_loss,
        "loss_max_cny": worst_loss * e0,
        "loss_by_scenario": scenario_loss,
        "pool_gross": pool_gross,
        "pool_risk": pool_risk,
        "margin_after": margin,
        "margin_term": margin_term,
        "cost_cny": cost,
        "cost_term": cost_term,
        "spread_cny": spread,
        "trade_fee_cny": fee,
        "impact_cny": impact,
        "signed_execution_premium_cny": premium,
        "regularizer": regularization,
        "cash_after": cash,
        "available_after": available,
        "constraint_slacks_cny": slacks,
        "bound_slack_lots": bound_slack,
        "inventory_violation_lots": inventory_violation,
        "funding_violation_cny": funding_violation,
        "funding_violation_over_E0": funding_violation / e0,
    }
