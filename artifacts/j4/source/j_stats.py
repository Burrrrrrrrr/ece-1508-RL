"""Paired J comparisons, conditional on the five fitted policies per method."""

from pathlib import Path

import numpy as np
import torch

from design import FIELDS, META, SEEDS, csv_out, read, save
from statistics_v3 import BOOT_SEED, CONTROLS, _difference, _tables


NEW = ("jmc", "jsac", "jmp", "jqr")
POLICIES = ("j", *NEW)
REPLAY = tuple(m + "e" for m in POLICIES)
LAST = tuple("last_" + m for m in NEW)


def _read(root):
    files = sorted((root / "test").glob("*.npz"))
    if not files:
        raise FileNotFoundError("No J test blocks")
    config = root / "protocol_v3.json"
    allocation = read(config).get("allocation", {}).get("test") if config.exists() else None
    keys, groups = [], {}
    for name in CONTROLS + POLICIES + REPLAY + LAST:
        start = len(keys)
        keys.extend([name] if name in CONTROLS else [f"{name}_{s}" for s in SEEDS])
        groups[name] = slice(start, len(keys))

    blocks, metadata = [], []
    for path in files:
        with np.load(path, allow_pickle=False) as f:
            if set(f.files) != {"meta", *keys}:
                raise ValueError(f"Missing or unexpected J test columns in {path.name}")
            meta = f["meta"]
            x = np.stack([f[k] for k in keys])
            if not len(meta) or meta.shape != (len(meta), len(META)) or x.shape != (
                len(keys), len(meta), len(FIELDS)
            ):
                raise ValueError(f"Unpaired J path outcomes in {path.name}")
            if not (np.isfinite(meta).all() and np.isfinite(x).all()):
                raise ValueError(f"Nonfinite J path outcomes in {path.name}")
            blocks.append(x)
            metadata.append(meta)
    meta = np.concatenate(metadata)
    x = np.concatenate(blocks, axis=1, dtype=np.float64)
    order = np.lexsort((meta[:, 1], meta[:, 0]))
    meta = meta[order]
    if not np.array_equal(order, np.arange(len(order))):
        x = np.ascontiguousarray(x[:, order, :])
    if len(np.unique(meta[:, :2], axis=0)) != len(meta):
        raise ValueError("Duplicate J test (block, lane)")
    if allocation is not None:
        expected = [(block, i) for block, n in sorted(allocation) for i in range(n)]
        if not np.array_equal(meta[:, :2], expected):
            raise ValueError("J test paths differ from the locked allocation")
    return x, groups, int((meta[:, META.index("groups")] > 0).sum())


@torch.no_grad()
def _bootstrap(net, groups, n_boot, device):
    """Resample complete requests across all arms and fits, then average fit scores."""
    if n_boot < 2:
        raise ValueError("At least two bootstrap replicates are required")
    n = net.shape[1]
    k, mass = (n + 19) // 20, n / 20.0
    vals = np.concatenate([net[groups[m]] for m in POLICIES])
    tape = torch.as_tensor(vals, dtype=torch.float64, device=device)
    rng = np.random.default_rng(BOOT_SEED)
    budget = 80_000_000 if tape.is_cuda else 8_000_000
    chunk = min(256, max(1, budget // vals.size))
    effects = tape.new_empty(n_boot, len(NEW))
    for start in range(0, n_boot, chunk):
        size = min(chunk, n_boot - start)
        idx = rng.integers(n, size=size * n, dtype=np.int32)
        y = tape.index_select(1, torch.as_tensor(idx, device=device)).view(len(vals), size, n)
        worst = y.topk(k, dim=-1, largest=False, sorted=False).values
        total = worst.sum(-1)
        if n % 20:
            total -= (k - mass) * worst.amax(-1)
        score = (y.mean(-1) + total / mass).view(len(POLICIES), len(SEEDS), size).mean(1)
        effects[start : start + size] = (score[1:] - score[:1]).T
        del y, worst
    adj = 0.025 / len(NEW)
    bounds = np.quantile(effects.cpu().numpy(), [0.025, 0.975, adj, 1 - adj], axis=0)
    return [
        dict(zip(("lo95_bp", "hi95_bp", "lo9875_bp", "hi9875_bp"), row.tolist()))
        for row in bounds.T
    ]


def run(root, n_boot=5000, device="cuda"):
    """Run only after test completion. All gaps are first method minus reference."""
    root = Path(root)
    x, groups, opened = _read(root)
    folder = root / "analysis"
    folder.mkdir(exist_ok=True)
    overall, by_seed, stats = _tables(x, groups, SEEDS)
    limits = _bootstrap(x[:, :, 0], groups, n_boot, device)
    primary = [
        {**_difference(x, stats, groups, m, "j"), **bounds}
        for m, bounds in zip(NEW, limits)
    ]
    exits = [_difference(x, stats, groups, m, m + "e") for m in POLICIES]
    pairs = [(m, c) for m in POLICIES for c in CONTROLS]
    pairs.extend((m, "last_" + m) for m in NEW)
    comparisons = [_difference(x, stats, groups, m, b) for m, b in pairs]
    for name, rows in (
        ("overall", overall), ("by_seed", by_seed), ("primary", primary),
        ("comparisons", comparisons), ("exit_contributions", exits),
    ):
        csv_out(folder / f"{name}.csv", rows)

    ranking = [r for r in overall if r["method"] in POLICIES + CONTROLS]
    ranking.sort(key=lambda row: -row["score_bp"])
    result = dict(
        n=x.shape[1], opened=opened, seeds=list(SEEDS), ranking=ranking, primary=primary,
        bootstrap_seed=BOOT_SEED, bootstrap_repeats=int(n_boot),
        estimand="Mean across seeds of mean net return less CVaR95 loss, in bp, including unfunded requests.",
        intervals="Paired request bootstrap conditional on the fitted seeds. Four score gaps vs J PPO use 98.75% Bonferroni intervals.",
        exit_contributions=exits,
        attribution="Full policy minus replay of its exit signals with no interim trades. Risk stops remain active.",
    )
    save(folder / "summary.json", result)
    return result
