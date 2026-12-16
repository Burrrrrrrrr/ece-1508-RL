"""Tuning, formal updates and fixed validation replays. Test data stay unopened."""

import torch
from design import (DEV, V3, REFS, audit_record, check_collect, csv_out, digest,
                    evaluate, load, log, rates, save, store, tape)
from j_agents import agent, runner, NEW as NAMES
from rollout import clocks, update


def seed_batch(seed, batch, k):
    torch.manual_seed(seed * 100000 + batch * 100 + 21 + NAMES.index(k))


def calibrate(seed, plan, hold):
    p, pack = tape(V3["batch"], plan["calibration"][str(seed)])
    d, _, _, _ = check_collect(hold, p, pack)
    return float(torch.quantile(-d["net_bp"], 0.95))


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
            if i == start + 1:
                assert stats["step_l2"] > 0 and stats["critic_step_l2"] > 0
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
                updates={r["method"]: r["update_steps"] for r in records[-len(NAMES):]},
                actor_steps={r["method"]: round(r["step_l2"], 7) for r in records[-len(NAMES):]},
                primary_episodes=len(NAMES) * i * V3["batch"],
                peak_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 2),
            )
    assert len(records) == V3["batches"] * len(NAMES)
    assert all(a["paths"] == V3["batch"] * V3["batches"] for a in audit.values())
    save(done, dict(seed=seed, params=params, batches=V3["batches"], audit=audit))
    if ck.exists():
        ck.unlink()


def inference(seed, params):
    runs = {k: runner(k, agent(k, seed, params)) for k in NAMES}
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
    paths = {i: {k: [] for k in NAMES} for i in marks}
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
        for k in (*NAMES, *REFS):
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
