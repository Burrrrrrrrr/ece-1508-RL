"""Load one selected V3 policy on CPU and check its score against the saved test rows."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
sys.path.insert(0, str(HERE.parents[1] / "experiments" / "v3"))
import engine
import learning


def load_policy(method, seed):
    """Return a fitted policy and its validation-selected batch, using the maintained model classes."""
    lock = json.loads((RESULTS / "locked.json").read_text(encoding="utf-8"))
    batch = lock["chosen"][str(seed)][method]
    path = RESULTS / "weights" / f"{seed}_{batch:03d}.pt"
    snapshot = torch.load(path, map_location="cpu", weights_only=True)
    key = {"jh": "j", "hh": "h"}.get(method, method)
    policy = learning.Agent(
        key, engine.width(key), engine.N_ACTIONS, "cpu", seed, hedge_only=method in ("jh", "hh")
    )
    policy.load_state_dict(snapshot[method], strict=True)
    return policy.eval(), batch


def check_score(method, seed):
    """Use archived outcomes, including unfilled requests. No simulator or policy replay."""
    protocol = json.loads((RESULTS / "protocol_v3.json").read_text(encoding="utf-8"))
    col = protocol["spec"]["columns"].index("net")
    returns = []
    for block, n in protocol["allocation"]["test"]:
        with np.load(RESULTS / "test" / f"{block}.npz", allow_pickle=False) as data:
            rows = data[f"{method}_{seed}"]
            if len(rows) != n:
                raise ValueError(f"Unexpected row count for block {block}")
            returns.append(rows[:, col])
    net = np.concatenate(returns)
    if len(net) != 50_000:
        raise ValueError("Expected the complete 50,000-request test allocation")
    tail = -np.sort(net)[:2500].mean()
    stats = [net.mean(), tail, net.mean() - tail]
    with (RESULTS / "analysis" / "by_seed.csv").open(encoding="utf-8", newline="") as f:
        row = next(r for r in csv.DictReader(f) if r["method"] == method and int(r["seed"]) == seed)
    expected = [float(row[k]) for k in ("mean_bp", "cvar95_bp", "score_bp")]
    np.testing.assert_allclose(stats, expected, rtol=0, atol=1e-7)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", default="h", choices=(*learning.KEYS, "jh", "hh"))
    parser.add_argument("--seed", type=int, default=11, choices=(11, 29, 47, 71, 97))
    args = parser.parse_args()
    torch.set_num_threads(1)
    policy, batch = load_policy(args.method, args.seed)
    print(f"Loaded {args.method} on CPU from {args.seed}_{batch:03d}.pt")
    mean, tail, score = check_score(args.method, args.seed)
    print(f"50,000 stored returns | mean {mean:.2f} bp | tail loss {tail:.2f} bp | score {score:.2f} bp")
    print("Matches the per-seed table. No training or new simulation.")
