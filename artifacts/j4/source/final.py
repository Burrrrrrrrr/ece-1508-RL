import argparse
import gc
import hashlib
import json
import traceback
import zipfile
from pathlib import Path

import numpy as np
import torch

import bench
import pilot
import j_stats
from j_gate import probe
from j_agents import NEW, ALL, PARAMS, agent as create_agent
from design import (
    DEV,
    REFS,
    SEEDS,
    V3,
    atomic,
    audit_record,
    backend,
    check_collect,
    evaluate,
    load,
    log,
    metadata,
    read,
    runner,
    save,
    schedule,
    tape,
)
from fit import inference, train, validation
from design import close_signal, V3 as PROTOCOL
from rollout import clocks


def evaluation_id(root, plan, params, locked):
    """Bind resumed test blocks to the protocol, evaluator and actual fitted weights."""
    settings = dict(protocol=V3, plan=plan, j_params=params, chosen=locked)
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    digest.update(PPO.read_bytes())
    for source in sorted(Path(__file__).parent.glob("*.py")):
        if source.name != "build_notebook.py":
            digest.update(source.name.encode())
            digest.update(source.read_bytes())
    for seed, choices in sorted(locked.items()):
        for step in sorted(set(choices.values()) | {V3["batches"]}):
            path = root / "weights" / f"{seed}_{step:03}.pt"
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def reusable_block(path, audit_path, expected):
    if not path.is_file() or not audit_path.is_file():
        return False
    record = read(audit_path)
    return all(record.get(k) == v for k, v in expected.items()) and (
        record.get("data_sha256") == hashlib.sha256(path.read_bytes()).hexdigest()
    )


def test(root, plan, params):
    locked = {s: read(root / "validation" / f"{s}.json")["selected"] for s in SEEDS}
    # The statistics reader consumes every NPZ in this directory.
    expected = {f"{block}.npz" for block, _ in plan["test"]}
    if any(p.name not in expected for p in (root / "test").glob("*.npz")):
        raise ValueError("Unexpected test blocks. Start in a fresh results directory.")
    run_id = evaluation_id(root, plan, params, locked)
    save(root / "locked.json", dict(j_params=params, chosen=locked, run_id=run_id))
    models = {}
    ppo = load(PPO)["weights"]
    for s, which in locked.items():
        last = load(root / "weights" / f"{s}_{V3['batches']:03}.pt")
        selected = {k: load(root / "weights" / f"{s}_{i:03}.pt")[k] for k, i in which.items()}
        selected["j"] = ppo[str(s)]
        models[s] = (selected, last)
    controls = {k: runner(k) for k in REFS}
    runs = inference(SEEDS[0], params)
    runs["j"] = runner("j", create_agent("j", SEEDS[0]))
    shadow = runner("je")
    start = clocks(DEV)
    processed = 0
    for j, (block, n) in enumerate(plan["test"]):
        path = root / "test" / f"{block}.npz"
        audit_path = root / "test_audit" / f"{block}.json"
        processed += n
        signature = dict(run_id=run_id, block=block, kept=n, generated=plan["eval_batch"])
        if reusable_block(path, audit_path, signature):
            continue
        p, pack = tape(plan["eval_batch"], block)
        audit = {}
        data = dict(meta=metadata(p, pack, block)[:n].cpu().numpy())
        for key, x, c in evaluate(controls, p, pack, audit):
            data[key] = x[:n].cpu().numpy()
        for s, (selected, last) in models.items():
            for k, r in runs.items():
                r.agent.load_state_dict(selected[k])
            for k, r in runs.items():
                d, x, _, rep = check_collect(r, p, pack)
                data[f"{k}_{s}"] = x[:n].cpu().numpy()
                audit_record(audit, k, rep)
                signal = close_signal(d)
                del d
                replay, y, _, rep = check_collect(shadow, p, pack, signal)
                audit_record(audit, k+"e", rep)
                data[f"{k}e_{s}"] = y[:n].cpu().numpy()
                del replay
                if k == "j":
                    continue
                if locked[s][k] == V3["batches"]:
                    data[f"last_{k}_{s}"] = data[f"{k}_{s}"]
                    continue
                r.agent.load_state_dict(last[k])
                d, x, c, rep = check_collect(r, p, pack)
                audit_record(audit, "last_" + k, rep)
                data[f"last_{k}_{s}"] = x[:n].cpu().numpy()
                del d
        del p, pack
        assert len(data) == 4 + len(SEEDS) * (2 * len(ALL) + len(NEW))

        def write(f):
            with f.open("wb") as h:
                np.savez(h, **data)

        atomic(path, write)
        save(audit_path, dict(**signature, audit=audit,
                              data_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        log(
            root,
            "test",
            scored=processed,
            total=V3["test_n"],
            elapsed=round(clocks(DEV) - start, 2),
        )
    assert processed == V3["test_n"]
    for block, n in plan["test"]:
        with np.load(root / "test" / f"{block}.npz") as d:
            m = d["meta"]
            assert (
                m.shape[0] == n
                and (m[:, 0] == block).all()
                and np.array_equal(m[:, 1], np.arange(n))
            )


def archive(root, selected):
    dest = root.parent / ("HD_J4_results.zip" if selected == "all" else f"HD_J4_{selected}.zip")

    def emit(f):
        with zipfile.ZipFile(f, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as z:
            for p in root.rglob("*"):
                if not p.is_file() or p.suffix == ".tmp" or "resume" in p.parts:
                    continue
                if selected != "all" and (p.parent.name in ("weights", "validation", "training")):
                    if p.stem.split("_")[0] != str(selected):
                        continue
                z.write(p, "results/" + p.relative_to(root).as_posix())
            z.write(PPO, "source/reference.pt")
            for p in Path(__file__).parent.iterdir():
                if p.suffix == ".py" and p.name != "build_notebook.py":
                    z.write(p, "source/" + p.name)

    atomic(dest, emit)
    return str(dest)


PPO = Path(__file__).with_name("reference.pt")
J4 = "J4-20261216-V3.1"


def manifest(width=2048):
    plan = schedule(width)
    # Match the original training and validation markets. Reserve new, shared
    # test paths after the prior 50k V3 evaluation has been analyzed.
    plan["test"] = [[4500000+i, n] for i, (_, n) in enumerate(plan["test"])]
    for key in ("calibration", "train"):
        plan[key] = {str(s): plan[key][str(s)] for s in SEEDS}
    plan.pop("tune_eval")
    ref = load(PPO)
    for seed in SEEDS:
        create_agent("j", seed).load_state_dict(ref["weights"][str(seed)], strict=True)
    spec = dict(V3, protocol=J4, names=NEW, refs=(*REFS, "j"),
        ppo_selected=ref["selected"], batch_streams=[21,22,23,24],
        tuning="V3 frozen J actor LR 0.0003, critic 0.001, gradient clip 1.0. No new search.",
        tuning_seeds=[], grid=[], 
        groups="Same V3 train/validation blocks, new test starts at 4500000.",
        inference="Deterministic. Four matched contrasts vs frozen J PPO. 5000 paired resamples.",
        attribution="Each of the five policies has a separate replay of the exit signals only.",
        algorithms={"jmc":"MC policy gradient with value baseline, one update",
          "jsac":"Twin Q, exact Bernoulli expectation, entropy 0.04 discrete and 0.04/6 continuous",
          "jmp":"Multi-pass Double Q, online selection, lagged valuation",
          "jqr":"Multi-pass Double Q, 32 quantiles and mean selection"},
        telemetry="MP and QR report exit entropy. MC and SAC report sampled joint entropy.",
        execution="V3.1, FP64 accounting, fixed convex solver, integer plans, per-minute checks")
    spec.pop('menu')
    src=hashlib.sha256()
    for f in sorted(PPO.parent.glob("*.py"))+[PPO]:
        src.update(f.name.encode())
        src.update(f.read_bytes())
    return json.loads(json.dumps(dict(spec=spec, allocation=plan, source=src.hexdigest())))


def run(root):
    assert __debug__ and torch.cuda.is_available()
    root.mkdir(exist_ok=True, parents=True)
    dev = pilot.inspect_device(DEV)
    log(root, "runtime", **dev)
    if "A100" not in dev["gpu"]:
        raise RuntimeError("Select the same Colab A100 accelerator as V3.")
    spec = manifest()
    plan = spec["allocation"]
    config = root/"protocol_v3.json"
    if config.exists():
        prior=read(config)
        if any(prior[k]!=v for k,v in spec.items()):
            raise RuntimeError("Incompatible checkpoint protocol or source. Use an independent run directory.")
    acc = backend()
    log(root,"backend", checks=acc)
    if not config.exists():
        # V3 preflight exercises solver, execution, finance and CUDA reference parity.
        bench.gates(root, dev, acc)
        proof=probe(512)
        save(root/"preflight"/"new_policies.json", proof)
        save(config,dict(**spec,backend=acc))
    else:
        assert all(prior['backend'][k]['enabled']==v['enabled'] for k,v in acc.items())
    log(root,"frozen",training_batch=V3["batch"],batches=V3["batches"],seeds=SEEDS,
        methods=NEW,validation=V3["validation_n"],test=V3["test_n"],ppo=spec["spec"]["ppo_selected"])
    for seed in SEEDS:
        for fn in (train, validation):
            gc.collect()
            torch.cuda.empty_cache()
            fn(root, plan, seed, PARAMS)
        name = Path(archive(root, seed)).name
        log(root, "seed_backup", seed=seed, file=name)
    gc.collect()
    torch.cuda.empty_cache()
    test(root, plan, PARAMS)
    gc.collect()
    torch.cuda.empty_cache()
    stats=j_stats.run(root, V3["bootstrap"], DEV)
    assert stats["n"]==V3["test_n"] and stats["seeds"]==SEEDS
    log(root, "complete", paths=stats["n"], opened=stats["opened"],
        scores={r["method"]:round(r["score_bp"],3) for r in stats["ranking"]})
    print("RESULT", archive(root,"all"),flush=True)


if __name__=="__main__":
    root = Path("results").resolve()
    parser=argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", required=True)
    parser.parse_args()
    try:
        run(root)
    except Exception:
        log(root, "interrupted",error=traceback.format_exc()[-1800:])
        raise

