"""Tuning, formal updates and fixed validation replays. Test data stay unopened."""

import numpy as np
import torch

import learning
from design import (
    ABLATIONS,
    DEV,
    GRID,
    NAMES,
    REFS,
    TUNE,
    V3,
    agent,
    audit_record,
    check_collect,
    csv_out,
    digest,
    evaluate,
    load,
    log,
    method,
    rates,
    read,
    runner,
    save,
    store,
    tape,
)
from rollout import clocks, update


def seed_batch(seed, batch, k):
    # J tuning candidates share shocks, initialization and policy sampling streams.
    stream = learning.KEYS.index(method(k)) + 1
    torch.manual_seed(seed * 100000 + batch * 100 + stream)


def calibrate(seed, plan, hold):
    p, pack = tape(V3["batch"], plan["calibration"][str(seed)])
    d, _, _, _ = check_collect(hold, p, pack)
    return float(torch.quantile(-d["net_bp"], 0.95))


def tune(root, plan):
    file = root / "tuning" / "selection.json"
    if file.exists():
        return read(file)["params"]
    summary = []
    hold = runner("hold")
    for seed in TUNE:
        path = file.parent / f"dev_{seed}.json"
        if path.exists():
            summary += read(path)
            continue
        z = calibrate(seed, plan, hold)
        agents = [agent("j", seed, config) for config in GRID]
        runs = [runner("j", a, True) for a in agents]
        history = []
        for a in agents:
            a.zeta = z
        begin = clocks(DEV)
        for i, block in enumerate(plan["train"][str(seed)], 1):
            p, pack = tape(V3["batch"], block)
            ref = check_collect(hold, p, pack)[0]["net_bp"]
            for idx, r in enumerate(runs):
                seed_batch(seed, i, "j")
                d, x, c, audit = check_collect(r, p, pack)
                stats = update(r.agent, d, ref)
                stats["decision_count"] = stats.pop("decisions")
                history.append(
                    dict(batch=i, index=idx, market_seed=block, **stats, **digest(x), **rates(c))
                )
                del d
            del p, pack
            if i % 16 == 0 or i == len(plan["train"][str(seed)]):
                log(root, "J_grid", seed=seed, batch=i, seconds=round(clocks(DEV) - begin, 2))
        csv_out(file.parent / f"dev_{seed}.csv", history)
        er = runner("j", agents[0])
        values = [[] for _ in GRID]
        saved = [{k: v.cpu().clone() for k, v in a.state_dict().items()} for a in agents]
        for block, n in plan["tune_eval"]:
            p, pack = tape(plan["eval_batch"], block)
            for idx, state in enumerate(saved):
                er.agent.load_state_dict(state)
                values[idx].append(check_collect(er, p, pack)[1][:n])
            del p, pack
        one = [
            dict(seed=seed, index=i, params=GRID[i], **digest(torch.cat(values[i])))
            for i in range(len(GRID))
        ]
        save(path, one)
        summary += one
    means = [
        dict(
            index=i,
            params=cfg,
            **{
                m: float(np.mean([a[m] for a in summary if a["index"] == i]))
                for m in ("score", "cost", "net", "cvar")
            },
        )
        for i, cfg in enumerate(GRID)
    ]
    best = min(means, key=lambda r: (-r["score"], r["cost"], r["index"]))
    save(file, dict(params=best["params"], averages=means, by_seed=summary))
    log(root, "J_locked", params=best["params"], dev_scores=[round(r["score"], 3) for r in means])
    return best["params"]


def snapshot(root, seed, i, models):
    obj = {
        k: {name: v.detach().cpu() for name, v in a.state_dict().items()} for k, a in models.items()
    }
    store(root / "weights" / f"{seed}_{i:03}.pt", obj)


def train(root, plan, seed, params):
    csv_file = root / "training" / f"{seed}.csv"
    done = root / "training" / f"{seed}.json"
    if done.exists():
        return
    ck = root / "resume" / f"{seed}.pt"
    models = {k: agent(k, seed, params) for k in NAMES}
    hold = runner("hold")
    start, records, audit = 0, [], {}
    if ck.exists():
        prior = load(ck)
        start, records, audit = prior["batch"], prior["rows"], prior["audit"]
        for k, a in models.items():
            a.restore(prior["models"][k])
            assert a.batches == start
        del prior
    else:
        z = calibrate(seed, plan, hold)
        for a in models.values():
            a.zeta = z
        snapshot(root, seed, 0, models)
    runs = {k: runner(k, a, True) for k, a in models.items()}
    log(root, "training_start", seed=seed, completed=start, params=params)
    t0 = clocks(DEV)
    torch.cuda.reset_peak_memory_stats()
    for i in range(start + 1, V3["batches"] + 1):
        block = plan["train"][str(seed)][i - 1]
        p, pack = tape(V3["batch"], block)
        base, vals, _, rep = check_collect(hold, p, pack)
        audit_record(audit, "hold", rep)
        ref = base["net_bp"]
        ref_stats = digest(vals)
        del base
        for k, r in runs.items():
            seed_batch(seed, i, k)
            d, x, c, rep = check_collect(r, p, pack)
            audit_record(audit, k, rep)
            stats = update(models[k], d, ref)
            stats["decision_count"] = stats.pop("decisions")
            assert stats["decision_count"] == rep["decisions"] and stats["update_steps"] > 0
            records.append(
                dict(
                    method=k,
                    seed=seed,
                    batch=i,
                    market_seed=block,
                    hold_score=ref_stats["score"],
                    hold_mean=ref_stats["net"],
                    max_cash_gap=rep["max_cash_gap_cny"],
                    **stats,
                    **digest(x),
                    **rates(c),
                )
            )
            del d, x
        del p, pack
        if i % V3["interval"] == 0:
            snapshot(root, seed, i, models)
            csv_out(csv_file, records)
            if i < V3["batches"]:
                store(
                    ck,
                    dict(
                        batch=i,
                        rows=records,
                        audit=audit,
                        models={k: a.dump() for k, a in models.items()},
                    ),
                )
        if i % 16 == 0 or i == start + 1:
            secs = clocks(DEV) - t0
            log(
                root,
                "train",
                seed=seed,
                batch=i,
                total=V3["batches"],
                s_batch=round(secs / (i - start), 3),
                primary_episodes=6 * i * V3["batch"],
                peak_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 2),
            )
    assert len(records) == V3["batches"] * len(NAMES)
    assert all(a["paths"] == V3["batch"] * V3["batches"] for a in audit.values())
    save(done, dict(seed=seed, params=params, batches=V3["batches"], audit=audit))
    if ck.exists():
        ck.unlink()


def inference(seed, params):
    runs = {k: runner(k, agent(k, seed, params)) for k in NAMES}
    counter = runner("je")
    for k in ABLATIONS:
        runs[k].counter = counter
    return runs


def blocks(plan, key):
    for block, n in plan[key]:
        yield block, n, *tape(plan["eval_batch"], block)


def validation(root, plan, seed, params):
    done = root / "validation" / f"{seed}.json"
    if done.exists():
        return
    runs = inference(seed, params)
    controls = {k: runner(k) for k in REFS}
    marks = list(range(0, V3["batches"] + 1, V3["interval"]))
    weights = {i: load(root / "weights" / f"{seed}_{i:03}.pt") for i in marks}
    paths = {i: {k: [] for k in (*NAMES, "je", "he")} for i in marks}
    counts = {i: {k: [] for k in paths[i]} for i in marks}
    refs = {k: [] for k in REFS}
    audit = {}
    tic = clocks(DEV)
    for b, (block, n, p, pack) in enumerate(blocks(plan, "validation"), 1):
        for k, x, c in evaluate(controls, p, pack, audit):
            refs[k].append(x[:n])
        for i in marks:
            for k, r in runs.items():
                r.agent.load_state_dict(weights[i][k])
            for k, v, c in evaluate(runs, p, pack, audit):
                paths[i][k].append(v[:n])
                counts[i][k].append(c)
        del p, pack
        log(
            root,
            "validation",
            seed=seed,
            block=b,
            total=len(plan["validation"]),
            elapsed=round(clocks(DEV) - tic, 2),
        )
    rows = []
    for i in marks:
        for k in (*NAMES, "je", "he", *REFS):
            x = torch.cat(refs[k] if k in REFS else paths[i][k])
            assert len(x) == V3["validation_n"]
            c = (
                torch.stack(counts[i][k]).sum(0)
                if k not in REFS
                else torch.stack((x[:, 3].sum(), x[:, 4].sum() + x[:, 7].sum(), x[:, 4].sum()))
            )
            rows.append(dict(seed=seed, batch=i, method=k, **digest(x), **rates(c)))
    csv_out(root / "validation" / f"{seed}.csv", rows)
    best = {
        k: min(
            (r for r in rows if r["method"] == k and r["batch"] > 0),
            key=lambda r: (-r["score"], r["cost"], r["batch"]),
        )["batch"]
        for k in NAMES
    }
    save(done, dict(seed=seed, selected=best, audit=audit))
    log(root, "selected", seed=seed, selected=best)
