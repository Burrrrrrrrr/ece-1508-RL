"""Paired evaluation on a single, common set of complete test requests.

Call run(root) after all root/test/*.npz blocks have passed their ledger checks.
All returns, costs, tail losses and scores are in basis points. Each fitted
policy is scored first. Averaging paths across seeds before taking a tail
would instead evaluate a portfolio of policies.
"""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from market import FAMILIES, PRODUCTS, KINDS

BOOT_SEED = 870031
META = "block lane family product hold side kind tier capital groups month iv0".split()
OUTCOME = "net cost turnover decisions managed exit risk rejections margin minutes".split()
METRICS = (
    "mean_bp",
    "cvar95_bp",
    "score_bp",
    "cost_bp",
    "turnover",
    "decisions",
    "managed",
    "exit_rate",
    "risk_rate",
    "rejections",
    "margin",
    "minutes",
)
CONTROLS = ("hold", "delta", "fixed")
LEARNED = ("j", "h", "mc", "ddqn", "sac", "qr")
TRAINED = LEARNED + ("jh", "hh")
ABLATIONS = ("jh", "hh", "je", "he")
PRIMARY = [(m, b) for m in ("j", "h") for b in ("hold", "delta")]


def _read(folder):
    paths = sorted(folder.glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No test blocks in {folder}")
    with np.load(paths[0]) as first:
        seeds = sorted(int(k[2:]) for k in first.files if k.startswith("j_"))
    if not seeds:
        raise ValueError("No fitted seeds")
    groups = {}
    keys = []
    for method in CONTROLS + LEARNED + ABLATIONS + tuple("last_" + m for m in TRAINED):
        suffixes = [0] if method in CONTROLS else seeds
        groups[method] = slice(len(keys), len(keys) + len(suffixes))
        keys.extend(method if method in CONTROLS else f"{method}_{s}" for s in suffixes)
    meta, blocks = [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            rows = f["meta"]
            if set(f.files) != {"meta", *keys} or rows.shape != (len(rows), len(META)):
                raise ValueError(f"Unexpected test schema in {path}")
            data = np.stack([f[k] for k in keys])
            if data.shape != (len(keys), len(rows), len(OUTCOME)):
                raise ValueError(f"Unpaired paths in {path}")
            if not (np.isfinite(rows).all() and np.isfinite(data).all()):
                raise ValueError(f"Nonfinite test inputs in {path}")
            meta.append(rows)
            blocks.append(data)
    rows = np.concatenate(meta)
    if not len(rows) or len(np.unique(rows[:, :2], axis=0)) != len(rows):
        raise ValueError("Missing or duplicated (block, lane) identities")
    # Stable order also when the last test block has fewer paths.
    x = np.concatenate(blocks, axis=1, dtype=np.float64)
    del blocks
    order = np.lexsort((rows[:, 1], rows[:, 0]))
    if np.any(order != np.arange(len(rows))):
        rows, x = rows[order], x[:, order, :].copy(order="C")
    return dict(zip(META, rows.T)), np.ascontiguousarray(x), groups, seeds


def _scores(x):
    """Empirical CVaR with fractional boundary weight for fractional tail counts."""
    n = x.shape[1]
    mass, k = n / 20.0, (n + 19) // 20
    means = x.mean(axis=1, dtype=np.float64)
    tail = np.partition(x[:, :, 0], k - 1, axis=1)[:, :k]
    total = tail.sum(axis=1)
    if n % 20:
        total -= (k - mass) * tail[:, -1]
    loss = -total / mass
    return np.column_stack((means[:, 0], loss, means[:, 0] - loss, means[:, 1:]))


def _tables(x, groups, seeds, **tag):
    stats = _scores(x)
    overall, individual = [], []
    for name, sl in groups.items():
        values = stats[sl]
        sd = float(values[:, 2].std(ddof=1)) if len(values) > 1 else 0.0
        mean = dict(zip(METRICS, values.mean(axis=0).tolist()))
        overall.append(
            dict(**tag, method=name, n=x.shape[1], seeds=len(values), **mean, score_sd_bp=sd)
        )
        for seed, row in zip([0] if name in CONTROLS else seeds, values):
            individual.append(
                dict(
                    **tag, method=name, seed=seed, n=x.shape[1], **dict(zip(METRICS, row.tolist()))
                )
            )
    return overall, individual, stats


def _subsets(meta):
    labels = {
        "family": FAMILIES,
        "product": PRODUCTS,
        "kind": KINDS,
        "side": {-1: "short", 1: "long"},
    }
    for dim in ("family", "product", "hold", "tier", "side", "kind", "month", "opened"):
        col = meta[dim] if dim != "opened" else (meta["groups"] > 0)
        for value in np.unique(col):
            label = labels[dim][int(value)] if dim in labels else int(value)
            yield dim, label, col == value


def _difference(x, stats, groups, method, baseline):
    a, b = groups[method], groups[baseline]
    # The one deterministic reference broadcasts to each seed of the policy.
    d = stats[a] - stats[b]
    delta = dict(zip(("delta_" + k for k in METRICS), d.mean(axis=0).tolist()))
    wins = x[a, :, 0] > x[b, :, 0]
    ties = x[a, :, 0] == x[b, :, 0]
    return dict(
        method=method,
        baseline=baseline,
        n=x.shape[1],
        seeds=len(d),
        **delta,
        pair_win_rate=float(wins.mean()),
        pair_tie_rate=float(ties.mean()),
        seeds_better=int((d[:, 2] > 0).sum()),
    )


@torch.no_grad()
def _bootstrap(net, groups, repeats, device):
    """Resample entire accounts, sharing every draw across policies and seeds.

    Inputs are float64 arrays [fit, path]. Each chunk materializes only the
    four primary methods (two deterministic, two with all trained seeds).
    The RNG stream is shared across CPU/CUDA and independent of chunk size.
    """
    if repeats < 2:
        raise ValueError("At least two bootstrap replicates are required")
    n = net.shape[1]
    k, mass = (n + 19) // 20, n / 20.0
    vals = np.concatenate([net[groups[m]] for m in ("hold", "delta", "j", "h")])
    tape = torch.as_tensor(vals, dtype=torch.float64, device=device)
    rng = np.random.default_rng(BOOT_SEED)
    # Bound peak draw memory to about 600 MiB on CUDA or 64 MiB on CPU.
    budget = 80_000_000 if tape.is_cuda else 8_000_000
    chunk = min(256, max(1, budget // vals.size))
    effects = torch.empty((repeats, 4), dtype=torch.float64, device=device)
    for i in range(0, repeats, chunk):
        size = min(chunk, repeats - i)
        idx = rng.integers(n, size=size * n, dtype=np.int32)
        sample = tape.index_select(1, torch.as_tensor(idx, device=device)).view(len(vals), size, n)
        worst = sample.topk(k, dim=-1, largest=False, sorted=False).values
        total = worst.sum(-1)
        if n % 20:
            total -= (k - mass) * worst.amax(-1)
        score = sample.mean(-1) + total / mass
        learned = score[2:].reshape(2, -1, size).mean(1)
        differences = learned[:, None, :] - score[None, :2, :]
        effects[i : i + size] = differences.reshape(4, size).T
        del sample, worst
    quantiles = np.quantile(effects.cpu().numpy(), [0.025, 0.975, 0.025 / 4, 1 - 0.025 / 4], axis=0)
    return [
        dict(zip(("lo95_bp", "hi95_bp", "lo9875_bp", "hi9875_bp"), row.tolist()))
        for row in quantiles.T
    ]


def _csv(folder, file, rows):
    with (folder / file).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(root, repeats=5000, device="cuda"):
    """Write analysis tables, returning the same content as summary.json."""
    root = Path(root)
    meta, x, groups, seeds = _read(root / "test")
    folder = root / "analysis"
    folder.mkdir(exist_ok=True)
    overall, by_seed, stats = _tables(x, groups, seeds)
    subgroups, sub_seed = [], []
    for dim, level, mask in _subsets(meta):
        rows, individual, _ = _tables(x[:, mask, :], groups, seeds, dimension=dim, level=level)
        subgroups.extend(rows)
        sub_seed.extend(individual)
    ci = _bootstrap(x[:, :, 0], groups, repeats, device)
    primary = [
        dict(**_difference(x, stats, groups, m, b), **limits) for (m, b), limits in zip(PRIMARY, ci)
    ]

    contrasts = [(m, b) for m in LEARNED + ABLATIONS for b in CONTROLS]
    contrasts.append(("j", "h"))
    for m in ("j", "h"):
        contrasts.extend(((m, m + "h"), (m, m + "e"), (m + "h", m + "e")))
    contrasts.extend((m, "last_" + m) for m in TRAINED)
    comparisons = [_difference(x, stats, groups, m, b) for m, b in contrasts]
    for name, rows in (
        ("overall", overall),
        ("by_seed", by_seed),
        ("subgroups", subgroups),
        ("subgroups_by_seed", sub_seed),
        ("primary", primary),
        ("comparisons", comparisons),
    ):
        _csv(folder, name + ".csv", rows)

    ranked = [row for row in overall if row["method"] in LEARNED + CONTROLS]
    ranked.sort(key=lambda r: -r["score_bp"])
    result = dict(
        n=x.shape[1],
        seeds=seeds,
        opened=int((meta["groups"] > 0).sum()),
        bootstrap_seed=BOOT_SEED,
        bootstrap_repeats=int(repeats),
        estimand="Mean across fitted seeds of mean(net) minus CVaR95(-net), in bp. Includes flat paths.",
        intervals="Paired path percentiles conditional on the fitted seeds. 98.75% adjusts four score comparisons by Bonferroni.",
        attribution="jh/hh retrain with hedge only. je/he disable hedging during replay. These contrasts can interact and do not add up to a profit decomposition.",
        ranking=ranked,
        primary=primary,
        clears_both_adjusted={
            m: all(r["lo9875_bp"] > 0 for r in primary if r["method"] == m) for m in ("j", "h")
        },
    )
    (folder / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return result
