"""Bounded J integer plans and independently scored exact-account previews.

The search is deterministic and local. No historical forward prices, actor
outputs other than the registered six controls, or policy returns enter it.
"""

from __future__ import annotations

from itertools import permutations, product
import math
from .integer_score import coverage_error, evaluate_point

MAX_PLANS = 32
MAX_SEQUENCES = 4
LOT_TOL = 1e-6
OBJECTIVE_TOL = 1e-6


def configured_scales(scales):
    """The accepted engineering caps are explicit even in standalone fixtures."""
    return {"epsilon": 1e-6, "intervention_max": 10.0, "stress_max": 4.0, "margin_max": 4.0, **scales}


def _snap(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("finite quantities required")
    return float(round(value)) if abs(value - round(value)) <= LOT_TOL else value


def _sparse(q):
    return {cid: int(amount) for cid, amount in sorted(q.items()) if int(amount)}


def plan_id(q):
    return "|".join(f"{cid}:{int(n):+d}" for cid, n in sorted(q.items()) if n) or "HOLD"


def _bounds(row):
    return {
        leg["contract_id"]: (math.ceil(lo - LOT_TOL), math.floor(hi + LOT_TOL))
        for leg, lo, hi in zip(
            row["snapshot"]["legs"], row["bounds_lots"]["low"], row["bounds_lots"]["high"], strict=True
        )
    }


def _valid(q, bounds):
    return set(q).issubset(bounds) and all(
        bounds[cid][0] <= n <= bounds[cid][1] for cid, n in q.items()
    )


def _best_nonzero_one_lot(row, controls, scales):
    possibilities = []
    for leg in row["snapshot"]["legs"]:
        cid = leg["contract_id"]
        for n in (-1, 1):
            score = evaluate_point(row, {cid: n}, controls, scales)
            if score["feasible"]:
                possibilities.append(
                    (score["objective"], score["cost_cny"], plan_id({cid: n}), {cid: n})
                )
    return min(possibilities)[-1] if possibilities else None


def build_candidates(row, continuous_quantities, controls, scales):
    """Return HOLD plus at most32 unique nonzero plans, including anchors.

    Only quantity-domain impossibilities are removed before the account audit.
    Static funding is a ranking diagnostic, never the sequential admission.
    """
    scales = configured_scales(scales)
    bounds = _bounds(row)
    if not set(continuous_quantities).issubset(bounds):
        raise ValueError("continuous quantities contain unknown contracts")
    continuous = {cid: _snap(continuous_quantities.get(cid, 0)) for cid in bounds}
    active = sorted(cid for cid, value in continuous.items() if abs(value) > LOT_TOL)
    hold = {
        "id": "HOLD",
        "quantities": {},
        "source": ["hold"],
        "static": evaluate_point(row, {}, controls, scales),
    }
    if not active:
        hold["source"].append("direct_nearest")
        hold.update(search_pool_size=0, nonzero_budget=MAX_PLANS, budget_truncated=False)
        return [hold]
    pool = {}

    def add(q, source):
        q = _sparse(q)
        if not q or not _valid(q, bounds) or coverage_error(row["snapshot"]["legs"], q) > LOT_TOL:
            return
        identity = plan_id(q)
        if identity not in pool:
            pool[identity] = {
                "id": identity,
                "quantities": q,
                "source": [],
                "static": evaluate_point(row, q, controls, scales),
            }
        if source not in pool[identity]["source"]:
            pool[identity]["source"].append(source)

    # Python's tie-to-even rule is deterministic; exact integer snapping above
    # is essential for36-ulp cases before either floor or ceil is applied.
    nearest = {cid: min(max(round(continuous[cid]), bounds[cid][0]), bounds[cid][1]) for cid in active}
    if not any(nearest.values()):
        hold["source"].append("direct_nearest")
    add(nearest, "direct_nearest")
    reference = _best_nonzero_one_lot(row, controls, scales)
    if reference is not None:
        add(reference, "best_nonzero_single_lot")
    bases = []
    for values in product(
        *(
            sorted({math.floor(continuous[cid]), math.ceil(continuous[cid]), round(continuous[cid])})
            for cid in active
        )
    ):
        base = dict(zip(active, values, strict=True))
        if _valid(base, bounds):
            bases.append(base)
            add(base, "floor_ceil")
    if not bases:
        bases = [nearest]
    core_ids = sorted(leg["contract_id"] for leg in row["snapshot"]["legs"] if leg["role"] == "core")
    for base in bases:
        for cid in active:
            for step in (-1, 1):
                adjusted = dict(base)
                adjusted[cid] = adjusted.get(cid, 0) + step
                add(adjusted, "active_plus_minus_one")
        if len(core_ids) == 2:
            # Compare one paired core increment in either direction. Inventory
            # bounds retain the actual closing direction and avoid reopenings.
            for step in (-1, 1):
                adjusted = dict(base)
                for cid in core_ids:
                    adjusted[cid] = adjusted.get(cid, 0) + step
                add(adjusted, "paired_core_compensation")

    def rank(item):
        score = item["static"]
        objective = score.get("objective")
        return (
            float("inf") if objective is None else objective,
            score.get("cost_cny", float("inf")),
            item["id"],
        )

    anchors = sorted(
        (
            p
            for p in pool.values()
            if any(s in p["source"] for s in ("direct_nearest", "best_nonzero_single_lot"))
        ),
        key=rank,
    )
    anchor_ids = {p["id"] for p in anchors}
    remainder = sorted((p for p in pool.values() if p["id"] not in anchor_ids), key=rank)
    chosen = anchors + remainder[: max(0, MAX_PLANS - len(anchors))]
    assert len(chosen) <= MAX_PLANS
    for item in [hold, *chosen]:
        item.update(
            search_pool_size=len(pool), nonzero_budget=MAX_PLANS, budget_truncated=len(pool) > MAX_PLANS
        )
    return [hold, *chosen]


def sequences(row, q):
    """At most4 stable orderings; two nonzero legs get both permutations."""
    ids = sorted(cid for cid, n in q.items() if n)
    if len(ids) <= 2:
        return [list(x) for x in permutations(ids)]
    legs = {leg["contract_id"]: leg for leg in row["snapshot"]["legs"]}

    def release(cid):
        leg, n = legs[cid], q[cid]
        fee = leg["buy_fee_cny"] if n > 0 else leg["sell_fee_cny"]
        # A deterministic ordering proxy, not a feasibility test. Full impacts
        # and per-prefix reserve/freeze are evaluated only in the real ledger.
        cash = -n * leg["mid_cny"] - abs(n) * (leg["halfspread_cny"] + (fee or 0))
        margin_release = n * leg["short_margin_cny"] if leg["quantity"] < 0 else 0
        return cash + margin_release

    proposals = [
        ids,
        list(reversed(ids)),
        sorted(ids, key=lambda cid: (-release(cid), cid)),
        sorted(ids, key=lambda cid: (release(cid), cid)),
    ]
    result = []
    for seq in proposals:
        if seq not in result:
            result.append(seq)
    return result[:MAX_SEQUENCES]


def exact_score(row, quantities, controls, scales, cost_cny, margin_after=None):
    """Reconcile J at identical risk inputs, with Decimal ledger friction.

    Static feasibility is retained separately: path-rechecked money and rounded
    execution costs do not imply an identical continuous feasible set.
    """
    scales = configured_scales(scales)
    score = evaluate_point(row, quantities, controls, scales)
    if score.get("objective") is None:
        raise ValueError("Cannot score a plan with missing physical price inputs")
    money = float(cost_cny)
    if not math.isfinite(money) or money < -1e-8:
        raise ValueError("Ledger friction must be finite and nonnegative")
    margin = score["margin_after"] if margin_after is None else float(margin_after)
    exact = score["objective"] + (money - score["cost_cny"]) / (
        row["snapshot"]["E0"] * scales["cost_scale"]
    )
    exact += (
        controls[3]
        * scales["intervention_max"]
        * controls[5]
        * scales["margin_max"]
        * (margin - score["margin_after"])
        / (0.5 * row["snapshot"]["E0"])
    )
    return {
        "objective": exact,
        "continuous_formula_integer_objective": score["objective"],
        "cost_cny": money,
        "continuous_cost_cny": score["cost_cny"],
        "ledger_cost_rounding_difference_cny": money - score["cost_cny"],
        "margin_after": margin,
        "static_continuous_constraints_satisfied": score["feasible"],
        "e_after": score["e_after"],
        "target_residual": score["target_residual"],
        "risk_mismatch": score["risk_mismatch"],
        "stress_term": score["stress_term"],
        "pool_gross": score["pool_gross"],
        "loss_max_cny": score["loss_max_cny"],
        "regularizer": score["regularizer"],
    }
