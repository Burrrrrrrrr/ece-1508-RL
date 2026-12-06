"""J ordinary continuous planning problem on frozen inputs.

Signed quantities, incremental transaction friction, and affine repriced
scenario losses. Integer quantities, dynamic reserve and execution sit outside
this prototype.
"""

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class Leg:
    contract_id: str
    pool_id: str
    role: str
    quantity: int
    closeable: int
    mid_cny: float
    halfspread_cny: float
    buy_fee_cny: float | None
    sell_fee_cny: float | None
    buy_depth: int | None
    sell_depth: int | None
    buy_consumed: int
    sell_consumed: int
    tick_cny: float
    short_margin_cny: float
    unit_risk: tuple[float, float, float]
    cover_id: str | None = None
    covered_open_allowed: bool = False


@dataclass(frozen=True)
class Snapshot:
    E0: float
    cash: float
    fee_payable: float
    freeze: float
    nav: float
    legs: tuple[Leg, ...]
    scenario_losses: tuple[tuple[float, ...], ...]
    scenario_names: tuple[str, ...]
    lower: tuple[float, ...] = ()
    upper: tuple[float, ...] = ()


@dataclass(frozen=True)
class ControlConfig:
    risk_scales: tuple[float, float, float]
    cost_scale: float
    stress_scale: float
    intervention_max: float = 10.0
    stress_max: float = 4.0
    margin_max: float = 4.0
    epsilon: float = 1e-6


def finite(value):
    return isinstance(value, (int, float, np.number)) and math.isfinite(value)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def has_side(leg, side):
    fee = getattr(leg, side + "_fee_cny")
    depth = getattr(leg, side + "_depth")
    return finite(fee) and fee >= 0 and type(depth) is int and depth > 0


def coefficients(snapshot):
    """Validate numerical units and construct bounded position/quantity maps."""
    s = snapshot
    require(
        all(finite(v) for v in (s.E0, s.cash, s.fee_payable, s.freeze, s.nav))
        and s.E0 > 0
        and s.nav > 0
        and min(s.cash, s.fee_payable, s.freeze) >= 0,
        "invalid capital, NAV, cash, payable or freeze",
    )
    require(
        bool(s.legs) and len({l.contract_id for l in s.legs}) == len(s.legs),
        "unique contract rows required",
    )
    leg_by_id = {l.contract_id: l for l in s.legs}
    for l in s.legs:
        require(
            l.role in ("core", "auxiliary") and bool(l.pool_id) and bool(l.contract_id),
            "supported atomic role and identified pool required",
        )
        require(
            type(l.quantity) is int
            and type(l.closeable) is int
            and 0 <= l.closeable <= abs(l.quantity),
            "closeable quantity must fit signed inventory",
        )
        if l.cover_id is not None:
            core = leg_by_id.get(l.cover_id)
            require(
                l.role == "auxiliary"
                and l.quantity <= 0
                and l.short_margin_cny > 0
                and core is not None
                and core.role == "core"
                and core.quantity > 0
                and core.pool_id == l.pool_id,
                "invalid covered auxiliary or naked margin",
            )
        else:
            require(l.role != "auxiliary" or l.quantity >= 0, "uncovered auxiliary short")
        require(l.role != "core" or l.quantity != 0, "core row must represent remaining inventory")
        require(
            all(finite(x) for x in (l.mid_cny, l.halfspread_cny, l.tick_cny, l.short_margin_cny))
            and l.mid_cny > l.halfspread_cny >= 0
            and l.tick_cny > 0
            and l.short_margin_cny >= 0,
            "invalid cash price, half-spread, tick value or margin",
        )
        require(
            l.quantity < 0 or l.cover_id is not None or l.short_margin_cny == 0,
            "short margin needs an incumbent short or approved covering core",
        )
        require(
            len(l.unit_risk) == 3 and all(finite(x) for x in l.unit_risk),
            "finite Delta/Gamma/Vega per-lot vector required",
        )
        require(
            all(type(x) is int and x >= 0 for x in (l.buy_consumed, l.sell_consumed)),
            "actual tick-side consumption must be nonnegative integer",
        )
        for side in ("buy", "sell"):
            fee = getattr(l, side + "_fee_cny")
            depth = getattr(l, side + "_depth")
            require(fee is None or finite(fee) and fee >= 0, "invalid directional fee")
            require(depth is None or type(depth) is int and depth > 0, "invalid directional depth")

    q = np.array([l.quantity for l in s.legs], dtype=float)
    risk = np.array([l.unit_risk for l in s.legs], dtype=float).T
    pool_ids = sorted({l.pool_id for l in s.legs})
    surviving_pools = {l.pool_id for l in s.legs if l.role == "core"}
    # Upper bound for a long open: even ignoring all fees and impact, no
    # purchase can exceed original cash plus eligible long-close proceeds.
    max_cash = s.cash + sum(
        l.closeable * (l.mid_cny - l.halfspread_cny)
        for l in s.legs
        if l.quantity > 0 and has_side(l, "sell")
    )
    lower, upper = [], []
    for l in s.legs:
        if l.cover_id is not None:
            core = leg_by_id[l.cover_id]
            lower.append(
                -max(0, core.quantity + l.quantity)
                if l.covered_open_allowed and has_side(l, "sell")
                else 0
            )
            upper.append(l.closeable if has_side(l, "buy") else 0)
            continue
        lower.append(-float(l.closeable) if l.quantity > 0 and has_side(l, "sell") else 0.0)
        if l.role == "core":
            upper.append(float(l.closeable) if l.quantity < 0 and has_side(l, "buy") else 0.0)
        elif l.pool_id in surviving_pools and has_side(l, "buy"):
            upper.append(max_cash / (l.mid_cny + l.halfspread_cny))
        else:
            upper.append(0.0)
    loss = np.array(s.scenario_losses, dtype=float)
    if not len(s.scenario_losses):
        loss = np.empty((0, len(q)))
    require(
        loss.shape == (len(s.scenario_names), len(q))
        and np.isfinite(loss).all()
        and len(set(s.scenario_names)) == len(s.scenario_names),
        "invalid frozen scenario coefficients",
    )
    if s.lower or s.upper:
        require(len(s.lower) == len(s.upper) == len(q), "incomplete registered trade bounds")
        require(np.isfinite(s.lower).all() and np.isfinite(s.upper).all(), "nonfinite trade bounds")
        lower, upper = np.maximum(lower, s.lower), np.minimum(upper, s.upper)
        require(np.all(lower <= 0) and np.all(upper >= 0), "zero must remain in every lot domain")
    cover_groups = {
        i: [j for j, leg in enumerate(s.legs) if leg.cover_id == core.contract_id]
        for i, core in enumerate(s.legs)
        if any(l.cover_id == core.contract_id for l in s.legs)
    }
    return dict(
        q=q,
        risk=risk,
        losses=loss,
        lo=np.array(lower),
        hi=np.array(upper),
        cover_groups=cover_groups,
        pools={
            p: np.array([i for i, l in enumerate(s.legs) if l.pool_id == p], dtype=int)
            for p in pool_ids
        },
        mid=np.array([l.mid_cny for l in s.legs]),
        mu=np.array([l.short_margin_cny for l in s.legs]),
        reserve_floor=0.05 * s.E0,
        margin_cap=0.5 * s.nav,
    )


def controls_in_units(controls, config):
    z = list(controls)
    require(
        len(z) == 6
        and all(finite(v) for v in z)
        and all(-1 <= v <= 1 for v in z[:3])
        and all(0 <= v <= 1 for v in z[3:]),
        "six controls in [-1,1]^3 x [0,1]^3 required",
    )
    k = config
    require(
        len(k.risk_scales) == 3
        and all(finite(v) and v > 0 for v in (*k.risk_scales, k.cost_scale, k.stress_scale)),
        "explicit positive scales required",
    )
    require(
        all(finite(v) and v >= 0 for v in (k.intervention_max, k.stress_max, k.margin_max, k.epsilon)),
        "nonnegative control caps and regularizer required",
    )
    return (
        2 * np.asarray(k.risk_scales) * z[:3],
        z[3] * k.intervention_max,
        z[4] * k.stress_max,
        z[5] * k.margin_max,
    )


def _numeric_side_cost(leg, side, n):
    if n <= 0:
        return 0.0, 0.0
    fee = getattr(leg, side + "_fee_cny")
    depth = getattr(leg, side + "_depth")
    consumed = getattr(leg, side + "_consumed")
    if not has_side(leg, side):
        # Numerical signed residue from a fixed zero bound may be clipped by
        # the caller. A meaningful trade on a disallowed side is invalid.
        raise ValueError("cost requested on unavailable side")
    base = max(consumed - depth, 0)
    impact = (
        2 * leg.tick_cny / (3 * math.sqrt(depth)) * (max(consumed + n - depth, 0) ** 1.5 - base**1.5)
    )
    return (leg.halfspread_cny + fee) * n, impact


def evaluate(snapshot, cf, x, controls, config):
    """Independent NumPy/float reconciliation in physical units."""
    s = snapshot
    target, u, lam, eta = controls_in_units(controls, config)
    q = cf["q"] + x
    cost_parts = [
        _numeric_side_cost(l, "buy" if v >= 0 else "sell", abs(float(v))) for l, v in zip(s.legs, x)
    ]
    spread_fee = sum(p[0] for p in cost_parts)
    impact = sum(p[1] for p in cost_parts)
    cost = spread_fee + impact
    cash = s.cash - float(cf["mid"] @ x) - cost
    margin = float(-(cf["mu"] @ q))
    available = cash - s.fee_payable - s.freeze - margin
    risk = cf["risk"] @ q
    pool_risk = {p: (cf["risk"][:, idx] @ q[idx]).tolist() for p, idx in cf["pools"].items()}
    stress = cf["losses"] @ q
    loss_max = max(0.0, *stress.tolist()) if len(stress) else 0.0
    pool_gross = (
        sum(float(np.abs(np.array(v) / config.risk_scales).sum()) for v in pool_risk.values()) / 3
    )
    risk_mismatch = float(np.mean(((risk - target) / config.risk_scales) ** 2))
    stress_penalty = 0.5 * (loss_max / config.stress_scale + pool_gross)
    cost_term = cost / (s.E0 * config.cost_scale)
    margin_term = margin / (0.5 * s.E0)
    regularizer = float(config.epsilon * (x @ x))
    value = cost_term + u * (risk_mismatch + lam * stress_penalty + eta * margin_term) + regularizer
    inventory_error = max(0.0, float(np.max(cf["lo"] - x)), float(np.max(x - cf["hi"])))
    cash_error = max(0.0, -cash, cf["reserve_floor"] - available, margin - cf["margin_cap"])
    coverage_error = max(
        (float(-q[ids].sum() - q[core]) for core, ids in cf["cover_groups"].items()), default=0.0
    )
    return dict(
        objective=value,
        e_after=risk.tolist(),
        target=target.tolist(),
        target_residual=(risk - target).tolist(),
        pool_risk=pool_risk,
        loss_max=loss_max,
        loss_by_scenario=dict(zip(s.scenario_names, stress.tolist())),
        pool_gross=pool_gross,
        cost_cny=cost,
        spread_and_fee_cny=spread_fee,
        impact_cny=impact,
        cash_after=cash,
        available_after=available,
        margin_after=margin,
        reserve_floor=cf["reserve_floor"],
        margin_cap=cf["margin_cap"],
        cost_term=cost_term,
        risk_mismatch=risk_mismatch,
        stress_term=stress_penalty,
        margin_term=margin_term,
        regularizer=regularizer,
        core_remaining=float(sum(abs(v) for l, v in zip(s.legs, q) if l.role == "core")),
        max_scaled_violation=max(inventory_error, cash_error / s.E0, coverage_error),
    )


def _cvx_cost(cp, cf, x, legs):
    terms = []
    for i, leg in enumerate(legs):
        for side, enabled, n in (
            ("buy", cf["hi"][i] > 0, cp.pos(x[i])),
            ("sell", cf["lo"][i] < 0, cp.pos(-x[i])),
        ):
            if not enabled:
                continue
            fee = getattr(leg, side + "_fee_cny")
            depth = getattr(leg, side + "_depth")
            consumed = getattr(leg, side + "_consumed")
            factor = 2 * leg.tick_cny / (3 * math.sqrt(depth))
            increment = cp.power(cp.pos(consumed + n - depth), 1.5) - max(consumed - depth, 0) ** 1.5
            terms.append((leg.halfspread_cny + fee) * n + factor * increment)
    return sum(terms, cp.Constant(0.0))


def solve(snapshot, controls, config):
    """Solve one continuous program and accept only reconciled results."""
    import cvxpy as cp

    s = snapshot
    cf = coefficients(s)
    target, u, lam, eta = controls_in_units(controls, config)
    x = cp.Variable(len(s.legs), name="signed_trade_lots")
    q = cf["q"] + x
    risk = cf["risk"] @ q
    C = _cvx_cost(cp, cf, x, s.legs)
    cash = s.cash - cf["mid"] @ x - C
    margin = -cf["mu"] @ q
    available = cash - s.fee_payable - s.freeze - margin
    bounds = [
        x >= cf["lo"],
        x <= cf["hi"],
        cash / s.E0 >= 0,
        available / s.E0 >= 0.05,
        margin / s.E0 <= cf["margin_cap"] / s.E0,
    ]
    bounds.extend(-cp.sum(q[ids]) <= q[core] for core, ids in cf["cover_groups"].items())
    mismatch = cp.sum_squares(cp.multiply(1 / np.asarray(config.risk_scales), risk - target)) / 3
    max_loss = cp.maximum(0, cp.max(cf["losses"] @ q)) if len(s.scenario_names) else 0.0
    gross = (
        sum(
            cp.norm1(cp.multiply(1 / np.asarray(config.risk_scales), cf["risk"][:, idx] @ q[idx]))
            for idx in cf["pools"].values()
        )
        / 3
    )
    J = (
        C / (s.E0 * config.cost_scale)
        + u
        * (
            mismatch
            + lam * 0.5 * (max_loss / config.stress_scale + gross)
            + eta * margin / (0.5 * s.E0)
        )
        + config.epsilon * cp.sum_squares(x)
    )
    problem = cp.Problem(cp.Minimize(J), bounds)
    if not problem.is_dcp():
        raise ValueError("J ordinary prototype must satisfy the DCP rules")
    try:
        problem.solve(
            solver=cp.CLARABEL,
            max_iter=200,
            tol_feas=1e-9,
            tol_gap_abs=1e-9,
            tol_gap_rel=1e-9,
            time_limit=2.0,
        )
    except cp.error.SolverError as exc:
        return dict(status="solver_error", detail=str(exc), dcp=True, continuous_only=True)
    status = problem.status
    common = dict(
        backend="CVXPY+Clarabel",
        solver_status=status,
        dcp=True,
        continuous_only=True,
        iterations=problem.solver_stats.num_iters,
        solve_seconds=problem.solver_stats.solve_time,
    )
    if status != cp.OPTIMAL:
        return dict(status=status, **common)
    raw_x = np.array(x.value, dtype=float)
    raw_violation = max(0.0, float(np.max(cf["lo"] - raw_x)), float(np.max(raw_x - cf["hi"])))
    if not np.isfinite(raw_x).all() or raw_violation > 1e-6:
        return dict(status="numerical_bound_failure", **common)
    actual_x = np.clip(raw_x, cf["lo"], cf["hi"])
    # Snap to zero only within the lot noise tolerance. Also choose exact
    # HOLD in the zero-intervention tie when it is mathematically feasible.
    actual_x[np.abs(actual_x) < 1e-8] = 0.0
    if u == 0:
        zero = evaluate(s, cf, np.zeros_like(actual_x), controls, config)
        if zero["max_scaled_violation"] == 0:
            actual_x[:] = 0.0
    checked = evaluate(s, cf, actual_x, controls, config)
    gap = abs(checked["objective"] - float(problem.value))
    if checked["max_scaled_violation"] > 1e-6 or gap > 1e-6 * max(1, abs(checked["objective"])):
        return dict(
            status="numeric_reconciliation_failed",
            **common,
            diagnostics=checked,
            solver_objective_gap=gap
        )
    return dict(
        status="optimal",
        **common,
        quantities=dict(zip((l.contract_id for l in s.legs), actual_x.tolist())),
        objective=checked["objective"],
        solver_objective=float(problem.value),
        solver_objective_gap=gap,
        diagnostics=checked
    )
