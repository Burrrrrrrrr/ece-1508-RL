"""Reprice all four policies from the frozen market seed and their saved integer positions.

The only imported simulator operation is market generation. Cash, transaction
friction, the tail metric and the Delta comparator are reconstructed here.
"""

import csv
import json
from itertools import product
from math import log, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np

from .market import generate


METHODS = ("j", "h", "hold", "delta")
MULTIPLIER = 100
CAPITAL = 1_000_000
TO_BP = 10_000 / CAPITAL
CORE = np.array([-10, -10])
METRICS = ("mean_net_bp", "loss_cvar95_bp", "score_bp")


def require(condition, message):
    if not np.all(condition):
        raise ValueError(message)


def charges(size, spread, depth):
    """Cash spread, yuan-per-contract commission, and integrated marginal impact."""
    lots = np.abs(size)
    overflow = np.maximum(lots - depth, 0)
    impact = (2 / 3) * (0.01 * MULTIPLIER) * overflow * np.sqrt(overflow / depth)
    return lots * (spread * MULTIPLIER + 1.0) + impact


def funding(snap, cash, initial_wings, targets):
    spot = snap.spot
    call_requirement = snap.mid[:, 0] + np.maximum(0.12 * spot - np.maximum(100 - spot, 0), 0.07 * spot)
    put_requirement = np.minimum(
        100, snap.mid[:, 1] + np.maximum(0.12 * spot - np.maximum(spot - 100, 0), 7)
    )
    margin = 10 * MULTIPLIER * (call_requirement + put_requirement)
    core_value = snap.mid[:, :2] @ CORE * MULTIPLIER
    nav = cash + core_value + (initial_wings * snap.mid[:, 2:]).sum(axis=1) * MULTIPLIER
    require(margin <= 0.5 * nav, "Core exceeds the pre-trade margin limit.")
    wing_change = targets - initial_wings
    fees = charges(wing_change, snap.half_spread[:, 2:], snap.depth[:, 2:])
    flow = -wing_change * snap.mid[:, 2:] * MULTIPLIER - fees
    free = cash - margin
    require(free >= 0.05 * CAPITAL, "Opening available cash is below the reserve.")
    for sells in (True, False):
        for leg in (0, 1):
            traded = wing_change[:, leg] < 0 if sells else wing_change[:, leg] > 0
            free += np.where(traded, flow[:, leg], 0.0)
            nav -= np.where(traded, fees[:, leg], 0.0)
            require(margin <= 0.5 * nav, "Core exceeds the margin limit after a wing execution.")
            require(free >= 0.05 * CAPITAL, "Reserve violated during wing execution.")


def reconstruct(market, positions, n):
    holdings = np.zeros((n, 4), dtype=int)
    cash = np.full(n, CAPITAL, dtype=float)
    costs = np.zeros(n)
    core = np.broadcast_to(CORE, (n, 2))
    targets = [np.column_stack((core, wings)) for wings in positions]
    targets.append(np.zeros_like(holdings))
    for t, (snap, target) in enumerate(zip(market.snapshots, targets)):
        change = target - holdings
        if t < 2:
            cash_after_core = cash.copy()
            if t == 0:
                fees = charges(core, snap.half_spread[:, :2], snap.depth[:, :2]).sum(axis=1)
                cash_after_core -= (core * snap.mid[:, :2]).sum(axis=1) * MULTIPLIER + fees
            funding(snap, cash_after_core, holdings[:, 2:], target[:, 2:])
        friction = charges(change, snap.half_spread, snap.depth).sum(axis=1)
        cash -= (change * snap.mid).sum(axis=1) * MULTIPLIER + friction
        costs += friction
        holdings = target
        require(np.isfinite(cash) & (cash >= 0), "A trade produced negative or undefined cash.")
    return (cash - CAPITAL) * TO_BP, costs * TO_BP


def same_metric(actual, expected, name):
    error = float(np.max(np.abs(actual - expected)))
    require(np.isfinite(error) and error <= 1e-8, f"{name} has maximum absolute error {error!r} bp.")
    return error


def check_delta(market, positions, n):
    """Test every integer pair on a regular grid across the price ranks of each date.

    Testing against the whole bounded menu is stronger than testing only
    affordable trades whenever the chosen holding also passes the funding checks.
    """
    menu = np.array(list(product(range(11), repeat=2)))
    gaussian = NormalDist()
    previous = np.zeros((n, 2), dtype=int)
    evaluated = 0
    for snap, chosen in zip(market.snapshots, positions):
        order = np.argsort(snap.spot, kind="stable")
        sample = order[np.linspace(0, n - 1, 257, dtype=int)]
        for i in sample:
            tau = snap.days_remaining / 365.0
            iv = snap.iv[i]
            unit_delta = []
            for strike, is_call in ((100, True), (100, False), (105, True), (95, False)):
                d1 = (log(snap.spot[i] / strike) + (0.015 + iv * iv / 2) * tau) / (iv * sqrt(tau))
                unit_delta.append(gaussian.cdf(d1) - (0 if is_call else 1))
            require(
                np.allclose(unit_delta, snap.delta[i], atol=5e-15, rtol=0),
                f"Delta inputs disagree at path {i}.",
            )
            delta = np.abs(np.dot(unit_delta[:2], CORE) + menu @ unit_delta[2:])
            in_play = delta <= np.min(delta) + 1e-12
            change = menu - previous[i]
            cost = charges(change, snap.half_spread[i, 2:], snap.depth[i, 2:]).sum(axis=1)
            in_play &= cost <= np.min(cost[in_play]) + 1e-10
            turnover = np.abs(change).sum(axis=1)
            in_play &= turnover == np.min(turnover[in_play])
            expected = menu[np.flatnonzero(in_play)[0]]
            require(np.array_equal(expected, chosen[i]), f"Delta comparator disagrees at path {i}.")
            evaluated += 1
        previous = chosen
    return {"decision_points": evaluated, "integer_portfolios_per_point": len(menu)}


def audit(output):
    directory = Path(output)
    protocol = json.loads((Path(__file__).with_name("protocol.json")).read_text(encoding="utf-8"))
    n, seed = protocol["evaluation_paths"], protocol["evaluation_market_seed"]
    require(n == 10_000 and seed == 20261202, "Unexpected evaluation universe.")
    market = generate(n, seed)
    require(len(market.snapshots) == 3, "Expected two decisions and one liquidation.")
    for snap in market.snapshots:
        require(snap.mid.shape == (n, 4), "Wrong market panel shape.")
        require(np.isfinite(snap.mid) & (snap.mid >= 0), "Bad option mid.")
        require(np.isfinite(snap.half_spread) & (snap.half_spread >= 0), "Bad half-spread.")
        require(np.isfinite(snap.depth) & (snap.depth > 0), "Bad displayed size.")
    result = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    summary = result["methods"]
    require(
        result["n"] == n and result["seed"] == seed, "Output does not identify the registered universe."
    )
    with (directory / "ranking.csv").open(encoding="utf-8-sig", newline="") as stream:
        table = {row["method"]: row for row in csv.DictReader(stream)}
    require(set(table) == set(METHODS), "Ranking does not cover the four registered strategies.")
    findings = {
        "paths_per_method": n,
        "market_seed": seed,
        "common_initial_core": CORE.tolist(),
        "initial_capital_cny": CAPITAL,
        "methods": {},
    }
    independent = {}
    with np.load(directory / "evaluation.npz", allow_pickle=False) as saved:
        require(np.array_equal(saved["path_id"], np.arange(n)), "Unexpected path identities.")
        for t, snap in enumerate(market.snapshots):
            for field in ("spot", "iv", "alert"):
                require(
                    np.array_equal(saved[f"s{t}_{field}"], getattr(snap, field)),
                    f"Saved shared market changed at t{t} {field}.",
                )
        for method in METHODS:
            weights = [saved[f"{method}_w{t}"] for t in (0, 1)]
            for w in weights:
                require(w.shape == (n, 2), f"{method} has missing or excess positions.")
                require(
                    np.isfinite(w) & (w == np.rint(w)) & (w >= 0) & (w <= 10),
                    f"{method} violates the lot grid.",
                )
            if method == "hold":
                require(all((w == 0).all() for w in weights), "HOLD traded a wing.")
            if method == "delta":
                findings["delta_menu_enumeration"] = check_delta(market, weights, n)
            returns, friction = reconstruct(market, weights, n)
            for suffix in ("net_bp", "cost_bp"):
                require(
                    saved[f"{method}_{suffix}"].shape == (n,),
                    f"Wrong path count for {method} {suffix}.",
                )
            pnl_gap = same_metric(returns, saved[f"{method}_net_bp"], f"{method} net return")
            cost_gap = same_metric(friction, saved[f"{method}_cost_bp"], f"{method} transaction cost")
            mean = float(np.mean(returns))
            tail = -float(np.mean(np.sort(returns)[:500]))
            independent[method] = dict(zip(METRICS, (mean, tail, mean - tail)))
            for metric, expected in zip(METRICS, (mean, tail, mean - tail)):
                same_metric(float(summary[method][metric]), expected, f"{method} {metric} JSON")
                same_metric(float(table[method][metric]), expected, f"{method} {metric} CSV")
            w0, w1 = weights
            findings["methods"][method] = {
                "max_net_discrepancy_bp": pnl_gap,
                "max_friction_discrepancy_bp": cost_gap,
                "distinct_targets_by_date": [len(np.unique(w, axis=0)) for w in weights],
                "distinct_t1_lot_changes": len(np.unique(w1 - w0, axis=0)),
                "distinct_two_decision_paths": len(np.unique(np.column_stack((w0, w1)), axis=0)),
                "t1_unchanged_count": int(np.all(w0 == w1, axis=1).sum()),
            }
            if method == "h":
                by_date = []
                for w in weights:
                    targets, counts = np.unique(w, axis=0, return_counts=True)
                    by_date.append(
                        [
                            {"target": pair.tolist(), "paths": int(count)}
                            for pair, count in zip(targets, counts)
                        ]
                    )
                findings["methods"][method]["target_frequencies_by_date"] = by_date
    for metric in METRICS:
        outcomes = {k: independent[k][metric] for k in METHODS}
        best = (min if metric == "loss_cvar95_bp" else max)(outcomes.values())
        winners = [m for m, v in outcomes.items() if abs(v - best) <= 1e-10]
        require(set(result["winners"][metric]) == set(winners), f"JSON winner mismatch for {metric}.")
        for method in METHODS:
            require(
                table[method][f"best_{metric}"].lower() == str(method in winners).lower(),
                f"CSV winner mismatch for {metric} {method}.",
            )
    findings["passed"] = True
    output = directory / "audit.json"
    output.write_text(json.dumps(findings, indent=2) + "\n", encoding="utf-8")
    print(output.read_text(encoding="utf-8"))
