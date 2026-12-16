"""Build descriptive J4 tables from the frozen request arrays and batch logs."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "artifacts/j4/results"
METHODS = ["jsac", "j", "jmp", "jqr", "jmc"]
SEEDS = [11, 29, 47, 71, 97]


def batches():
    """Fixed, disjoint 16-batch windows. Aggregate controls over continuation actions."""
    training = pd.concat(pd.read_csv(f) for f in sorted((ROOT / "training").glob("*.csv")))
    training["end"] = 16 * ((training.batch - 1) // 16 + 1)
    keys = ["method", "seed", "end"]
    columns = ["net", "score", "hold_score", "exit", "minutes", "loss", "critic_loss",
               "grad_norm", "critic_grad_norm", "step_l2", "critic_step_l2", "zeta",
               "grad_clip_fraction", "critic_grad_clip_fraction"]
    grouped = training.groupby(keys)
    assert len(training) == 10240 and grouped.size().eq(16).all()
    out = grouped[columns].mean()
    out["continuations"] = grouped.continuations.sum()
    for i in range(1, 7):
        value = training[f"u{i}_mean"] * training.continuations
        control_sum = value.groupby([training[c] for c in keys]).sum()
        out[f"u{i}"] = control_sum / out.continuations.replace(0, np.nan)
    return out.reset_index()


def load_test():
    """Keep each fit separate. The first axis indexes seeds, the second requests."""
    blocks, paths = [], {m: [] for m in METHODS + ["hold", "fixed", "delta"]}
    spec = json.loads((ROOT / "protocol_v3.json").read_text())["spec"]
    for path in sorted((ROOT / "test").glob("*.npz")):
        with np.load(path, allow_pickle=False) as f:
            blocks.append(f["meta"])
            for m in paths:
                keys = [f"{m}_{s}" for s in SEEDS] if m in METHODS else [m]
                paths[m].append(np.stack([f[k] for k in keys]))
    meta = pd.DataFrame(np.concatenate(blocks), columns=spec["meta"])
    assert len(meta) == 50000 and not meta.duplicated(["block", "lane"]).any()
    paths = {k: np.concatenate(v, axis=1) for k, v in paths.items()}
    return meta, paths, spec["columns"]


def scores(net):
    """Per-seed scores with fractional boundary mass for non-integer subgroup tails."""
    mass = net.shape[1] / 20
    k = int(np.ceil(mass))
    low = np.partition(net, k - 1, axis=1)[:, :k]
    loss = -(low.sum(1) - (k - mass) * low[:, -1]) / mass
    return net.mean(1) - loss


def tables():
    data = {p.stem: pd.read_csv(p) for p in sorted((ROOT / "analysis").glob("*.csv"))}
    data["training"] = batches()
    data["validation"] = pd.concat(pd.read_csv(p) for p in sorted((ROOT / "validation").glob("*.csv")))
    choices = json.loads((ROOT / "locked.json").read_text())["chosen"]
    data["selected"] = pd.DataFrame([dict(method=m, seed=int(s), batch=b)
                                     for s, row in choices.items() for m, b in row.items()])
    meta, paths, fields = load_test()
    opened = meta.groups.to_numpy() > 0
    assert opened.sum() == 48672
    behavior, tails, groups = [], [], []
    for method, x in paths.items():
        net = x[:, :, fields.index("net")]
        reference = data["overall"].set_index("method").loc[method, "score_bp"]
        np.testing.assert_allclose(scores(net).mean(), reference, rtol=0, atol=1e-7)
        # Rank each fit separately, then average the empirical quantiles across fits.
        ranks = np.arange(10, 2501, 10)
        returns = np.sort(net, axis=1)[:, ranks - 1].mean(0)
        tails.extend(dict(method=method, pct=100*i/len(meta), net=y)
                     for i, y in zip(ranks, returns))
        if method in METHODS:
            for seed, fit in zip(SEEDS, x):
                v = pd.DataFrame(fit[opened], columns=fields)
                early = v.exit.eq(1) & v.minutes.eq(0)
                behavior.append(dict(method=method, seed=seed, n=len(v),
                                     immediate_pct=100*early.mean(),
                                     traded_pct=100*v.managed.gt(0).mean(),
                                     exit_pct=100*v.exit.mean(),
                                     stopped_pct=100*v.risk.mean()))
    levels = {"side": {-1: "Short", 1: "Long"},
              "kind": dict(enumerate(["Straddle", "Strangle", "Reverse"])),
              "hold": {i: f"T+{i}" if i else "Same day" for i in (0, 1, 3, 5, 10)},
              "family": dict(enumerate(["50", "300", "500", "1000", "STAR 50", "ChiNext"]))}
    for dimension, labels in levels.items():
        for value, label in labels.items():
            subset = meta[dimension].to_numpy() == value
            for m, x in paths.items():
                score = scores(x[:, subset, fields.index("net")]).mean()
                groups.append(dict(dimension=dimension, label=label, n=int(subset.sum()),
                                   method=m, score_bp=score))
    data.update(behavior=pd.DataFrame(behavior), tails=pd.DataFrame(tails),
                subgroups=pd.DataFrame(groups))
    return data
