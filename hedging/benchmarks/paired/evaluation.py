"""Run the preregistered four-policy test on matched synthetic option paths."""

import csv
from dataclasses import fields, replace
import json
from pathlib import Path

import numpy as np

from . import market
from .policy import load_policy

SPEC = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf8"))
KEYS = ("j", "h", "hold", "delta")
METRICS = ("mean_net_bp", "loss_cvar95_bp", "score_bp")


def subset(record, sl, size):
    values = {
        f.name: getattr(record, f.name)[sl]
        for f in fields(record)
        if isinstance(getattr(record, f.name), np.ndarray)
        and getattr(record, f.name).ndim
        and getattr(record, f.name).shape[0] == size
    }
    return replace(record, **values)


def delta_neutral(snapshot, account):
    # Current-book spot deltas. Equal multipliers on all four contracts cancel out in argmin.
    lots = np.arange(11, dtype=int)
    grid = np.stack(np.meshgrid(lots, lots, indexing="ij"), axis=-1).reshape(-1, 2)
    n = len(account.cash)
    positions = np.empty((n, 2), dtype=int)
    for lo in range(0, n, 256):
        sl = slice(lo, min(lo + 256, n))
        a, s = subset(account, sl, n), subset(snapshot, sl, n)
        targets = np.broadcast_to(grid, (len(a.cash), len(grid), 2))
        ok = market.feasible(a, s, targets)
        old = a.wings
        cost = market.preview_cost(s, old, targets)
        turnover = np.abs(targets - old[:, None, :]).sum(axis=2)
        exposure = -10 * s.delta[:, :2].sum(axis=1)[:, None] + s.delta[:, 2:] @ grid.T
        residual = np.where(ok, np.abs(exposure), np.inf)
        candidates = ok & (residual <= residual.min(axis=1, keepdims=True) + 1e-12)
        best_cost = np.where(candidates, cost, np.inf).min(axis=1, keepdims=True)
        candidates &= cost <= best_cost + 1e-10
        least_turnover = np.where(candidates, turnover, 999).min(axis=1, keepdims=True)
        candidates &= turnover == least_turnover
        assert candidates.any(axis=1).all()
        positions[sl] = grid[candidates.argmax(axis=1)]
    return positions


def score(values):
    n = len(values)
    tail_n = n // 20
    assert n % 20 == 0
    avg = float(np.mean(values))
    loss = float(-np.partition(values, tail_n - 1)[:tail_n].mean())
    return dict(mean_net_bp=avg, loss_cvar95_bp=loss, score_bp=avg - loss)


def bootstrap(matrix):
    """Paired resamples. Each resampled policy distribution gets its own worst 5%."""
    cfg = SPEC["paired_uncertainty"]
    rng = np.random.default_rng(cfg["seed"])
    n = len(matrix)
    out = np.empty((cfg["bootstrap_replicates"], len(KEYS), len(METRICS)))
    for i in range(len(out)):
        sample = matrix[rng.integers(n, size=n)]
        means = sample.mean(axis=0)
        losses = -np.partition(sample, n // 20 - 1, axis=0)[: n // 20].mean(axis=0)
        out[i] = np.stack((means, losses, means - losses), axis=1)
    result = {}
    for i, key in enumerate(KEYS):
        for j in range(i + 1, len(KEYS)):
            lo, hi = np.quantile(out[:, i] - out[:, j], [0.025, 0.975], axis=0)
            result[key + "_minus_" + KEYS[j]] = {
                m: [float(l), float(h)] for m, l, h in zip(METRICS, lo, hi)
            }
    return result


def evaluate(output, checkpoint=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    n = SPEC["evaluation_paths"]
    # Load the predeclared checkpoints before constructing any evaluation inputs.
    models = {k: load_policy(k.upper(), SPEC["primary_training_seed"], checkpoint) for k in ("j", "h")}
    paths = market.generate(n, SPEC["evaluation_market_seed"])
    results = {}
    arrays = {"path_id": np.arange(n)}
    for t, snap in enumerate(paths.snapshots):
        for field in ("spot", "iv", "alert"):
            arrays[f"s{t}_{field}"] = getattr(snap, field)
    for k in KEYS:
        a = market.open_account(paths.snapshots[0])
        old = a.wings.copy()
        total_volume = np.zeros(n)
        for t in (0, 1):
            snap = paths.snapshots[t]
            if k == "hold":
                pos = np.zeros_like(old)
            elif k == "delta":
                pos = delta_neutral(snap, a)
            else:
                pos = models[k].targets(snap, a, t)
            pos = np.asarray(pos)
            assert (
                pos.shape == (n, 2)
                and np.equal(pos, np.rint(pos)).all()
                and market.feasible(a, snap, pos).all()
            )
            a = market.rebalance(a, snap, pos)
            assert np.array_equal(a.wings, pos)
            total_volume += np.abs(pos - old).sum(axis=1)
            old = pos.copy()
            arrays[f"{k}_w{t}"] = old.astype(np.int16)
        outcome = market.settle(a, paths.snapshots[2])
        net = np.asarray(outcome.net_bp)
        cost = np.asarray(outcome.cost_bp)
        assert (
            net.shape == (n,)
            and np.isfinite(net).all()
            and np.isfinite(cost).all()
            and (cost >= 0).all()
        )
        arrays[f"{k}_net_bp"], arrays[f"{k}_cost_bp"] = net, cost
        results[k] = score(net) | dict(
            mean_cost_bp=float(cost.mean()),
            mean_wing_volume_including_close=float((total_volume + old.sum(axis=1)).mean()),
        )
    winners = {}
    for metric in METRICS:
        vals = [v[metric] for v in results.values()]
        best = min(vals) if metric == "loss_cvar95_bp" else max(vals)
        winners[metric] = [k for k in KEYS if abs(results[k][metric] - best) <= 1e-10]
    ci = bootstrap(np.column_stack([arrays[f"{k}_net_bp"] for k in KEYS]))
    np.savez_compressed(output / "evaluation.npz", **arrays)
    summary = dict(
        experiment=SPEC["id"],
        n=n,
        seed=SPEC["evaluation_market_seed"],
        primary_training_seed=SPEC["primary_training_seed"],
        methods=results,
        winners=winners,
        paired_intervals=ci,
    )
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    with (output / "ranking.csv").open("w", newline="", encoding="utf8") as f:
        names = ["method", *results["j"], *("best_" + m for m in METRICS)]
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        for k in KEYS:
            writer.writerow(
                dict(method=k) | results[k] | {"best_" + m: k in winners[m] for m in METRICS}
            )
    print(
        json.dumps({"methods": results, "winners": winners, "J_minus_H_CI": ci["j_minus_h"]}, indent=2)
    )
