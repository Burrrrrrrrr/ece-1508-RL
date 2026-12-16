"""Check J4 training records, load weights on CPU and rescore saved outcomes without simulation."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
sys.path.insert(0, str(HERE / "source"))
import design
import j_agents
import j_stats

design.DEV = "cpu"
SEEDS = [11, 29, 47, 71, 97]
MARKS = list(range(0, 513, 32))


def check_records(plan, choices):
    """Match each update to its market block and independently select trained snapshots."""
    for seed in SEEDS:
        train = pd.read_csv(RESULTS / "training" / f"{seed}.csv")
        valid = pd.read_csv(RESULTS / "validation" / f"{seed}.csv")
        for frame, methods, steps in (
            (train, j_agents.NEW, range(1, 513)),
            (valid, j_agents.NEW + design.REFS, MARKS),
        ):
            expected = pd.MultiIndex.from_product([[seed], methods, steps])
            index = frame.set_index(["seed", "method", "batch"]).index
            if not index.sort_values().equals(expected.sort_values()):
                raise ValueError(f"Missing or duplicated rows for seed {seed}")
            if not np.isfinite(frame.drop(columns="method").to_numpy()).all():
                raise ValueError(f"Nonfinite entries for seed {seed}")
        markets = np.array(plan["train"][str(seed)])
        np.testing.assert_array_equal(train.market_seed, markets[train.batch - 1])
        np.testing.assert_allclose(valid.score, valid.net - valid.cvar, atol=1e-7, rtol=0)
        trained = valid[valid.method.isin(j_agents.NEW) & (valid.batch > 0)]
        ranked = trained.sort_values(["score", "cost", "batch"], ascending=[False, True, True])
        best = ranked.groupby("method").batch.first().to_dict()
        recorded = design.read(RESULTS / "validation" / f"{seed}.json")
        if not best == recorded["selected"] == choices[str(seed)]:
            raise ValueError(f"Validation selection mismatch for seed {seed}")


def check_weights(spec):
    """Load every saved state into the original architecture, including the five V3 fits."""
    ppo = design.load(HERE / "source" / "reference.pt")
    if ppo["selected"] != spec["ppo_selected"]:
        raise ValueError("PPO checkpoint selection differs from the protocol")
    for seed in SEEDS:
        models = {k: j_agents.agent(k, seed) for k in j_agents.ALL}
        models["j"].load_state_dict(ppo["weights"][str(seed)], strict=True)
        for batch in MARKS:
            states = design.load(RESULTS / "weights" / f"{seed}_{batch:03d}.pt")
            for k in j_agents.NEW:
                models[k].load_state_dict(states[k], strict=True)


def check_test(plan, lock):
    """Validate path identities and compute each fit's worst-5% loss before averaging fits."""
    blocks = [[4_500_000 + i, min(2048, 50_000 - 2048 * i)] for i in range(25)]
    if plan["test"] != blocks:
        raise ValueError("Unexpected test allocation")
    for block, n in blocks:
        audit = design.read(RESULTS / "test_audit" / f"{block}.json")
        if (audit["run_id"], audit["block"], audit["kept"]) != (lock["run_id"], block, n):
            raise ValueError(f"Mismatched test audit for block {block}")

    # The archive reader checks all (block, lane) pairs against the frozen allocation.
    outcomes, groups, opened = j_stats._read(RESULTS)
    summary = design.read(RESULTS / "analysis" / "summary.json")
    if (summary["n"], summary["opened"]) != (50_000, opened):
        raise ValueError("Test or opening count differs from the saved summary")
    rows = []
    for method, sl in groups.items():
        seeds = [0] if method in design.REFS else SEEDS
        for seed, values in zip(seeds, outcomes[sl], strict=True):
            means = dict(zip(design.FIELDS, values.mean(axis=0)))
            loss = -np.sort(values[:, design.FIELDS.index("net")])[:2500].mean()
            rows.append(dict(method=method, seed=seed, n=len(values), mean_bp=means["net"],
                             cvar95_bp=loss, score_bp=means["net"] - loss, cost_bp=means["cost"],
                             exit_rate=means["exit"], minutes=means["minutes"]))

    by_seed = pd.DataFrame(rows).set_index(["method", "seed"]).sort_index()
    overall = by_seed.groupby("method").mean()
    overall["score_sd_bp"] = by_seed.score_bp.groupby("method").std().fillna(0)
    overall["seeds"] = by_seed.groupby("method").size()
    for key, frame in (("by_seed", by_seed), ("overall", overall)):
        reference = pd.read_csv(RESULTS / "analysis" / f"{key}.csv", index_col=frame.index.names)
        pd.testing.assert_frame_equal(frame, reference[frame.columns].sort_index(),
                                      rtol=0, atol=1e-7, check_dtype=False)
    ranking = overall.loc[list(j_agents.ALL + design.REFS)].sort_values("score_bp", ascending=False)
    reported = pd.DataFrame(summary["ranking"]).set_index("method")
    pd.testing.assert_frame_equal(ranking, reported[ranking.columns],
                                  rtol=0, atol=1e-7, check_dtype=False)
    return ranking, by_seed, opened


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=j_agents.ALL, help="Also display one selected fit")
    parser.add_argument("--seed", choices=SEEDS, type=int, default=11)
    args = parser.parse_args()
    torch.set_num_threads(1)
    protocol = design.read(RESULTS / "protocol_v3.json")
    lock = design.read(RESULTS / "locked.json")
    check_records(protocol["allocation"], lock["chosen"])
    check_weights(protocol["spec"])
    ranking, by_seed, opened = check_test(protocol["allocation"], lock)
    print("Verified 10,240 training rows, 595 validation rows, 340 new states and 5 PPO states.")
    print(f"25 test blocks | 50,000 unique requests | {opened:,} opened | all requests scored")
    print(ranking.drop(columns=["n", "seeds"]).to_string(float_format=lambda x: f"{x:.4f}"))
    if args.method:
        seed = str(args.seed)
        batch = (protocol["spec"]["ppo_selected"][seed] if args.method == "j"
                 else lock["chosen"][seed][args.method])
        print(f"\n{args.method} | seed {seed} | selected batch {batch}")
        print(by_seed.loc[(args.method, args.seed)].to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
