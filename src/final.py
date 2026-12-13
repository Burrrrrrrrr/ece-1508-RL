"""Final evaluation is reachable only after all fitted checkpoints are selected."""

import argparse
import gc
import hashlib
import json
import traceback
import zipfile
from pathlib import Path

# Allow the command-line help to work without the GPU training dependencies.
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the V3.1 simulation on an NVIDIA A100.")
    parser.add_argument(
        "--train",
        action="store_true",
        help="Start or resume training in ./results and evaluate all seeds.",
    )
    if not parser.parse_args().train:
        parser.print_help()
        raise SystemExit(0)
    if not __debug__:
        parser.error("Training requires Python assertions. Disable optimized mode.")

import numpy as np
import torch

import bench
import pilot
import plots_v3
import statistics_v3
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
from fit import inference, train, tune, validation
from rollout import clocks


def evaluation_id(root, plan, params, locked):
    """Bind resumed test blocks to the protocol, evaluator and actual fitted weights."""
    settings = dict(protocol=V3, plan=plan, j_params=params, chosen=locked)
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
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
    for s, which in locked.items():
        last = load(root / "weights" / f"{s}_{V3['batches']:03}.pt")
        selected = {k: load(root / "weights" / f"{s}_{i:03}.pt")[k] for k, i in which.items()}
        models[s] = (selected, last)
    controls = {k: runner(k) for k in REFS}
    runs = inference(SEEDS[0], params)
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
            for k, x, c in evaluate(runs, p, pack, audit):
                data[f"{k}_{s}"] = x[:n].cpu().numpy()
            for k, r in runs.items():
                if locked[s][k] == V3["batches"]:
                    data[f"last_{k}_{s}"] = data[f"{k}_{s}"]
                    continue
                r.agent.load_state_dict(last[k])
                d, x, c, rep = check_collect(r, p, pack)
                audit_record(audit, "last_" + k, rep)
                data[f"last_{k}_{s}"] = x[:n].cpu().numpy()
                del d
        del p, pack
        assert len(data) == 4 + len(SEEDS) * 18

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
    dest = root.parent / ("HD_V3_results.zip" if selected == "all" else f"HD_V3_{selected}.zip")

    def emit(f):
        with zipfile.ZipFile(f, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as z:
            for p in root.rglob("*"):
                if not p.is_file() or p.suffix == ".tmp" or "resume" in p.parts:
                    continue
                if selected != "all" and (p.parent.name in ("weights", "validation", "training")):
                    if p.stem.split("_")[0] != str(selected):
                        continue
                z.write(p, "results/" + p.relative_to(root).as_posix())
            for p in Path(__file__).parent.iterdir():
                if p.suffix == ".py" and p.name != "build_notebook.py":
                    z.write(p, "source/" + p.name)

    atomic(dest, emit)
    return str(dest)


def run(root):
    root.mkdir(exist_ok=True, parents=True)
    assert torch.cuda.is_available()
    dev = pilot.inspect_device(DEV)
    print("CUDA device", dev, flush=True)
    if "A100" not in dev["gpu"]:
        raise RuntimeError("This formal run requires the assigned A100")
    acc = backend()
    config = root / "protocol_v3.json"
    if not config.exists():
        width = bench.gates(root, dev, acc)
        plan = schedule(width)
        save(config, dict(spec=V3, allocation=plan, backend=acc))
    else:
        obj = read(config)
        assert obj["spec"] == json.loads(json.dumps(V3))
        plan = obj["allocation"]
        assert plan == schedule(plan["eval_batch"])
        assert all(obj["backend"][k]["enabled"] == v["enabled"] for k, v in acc.items())
    log(
        root,
        "frozen",
        physical_eval_width=plan["eval_batch"],
        training_width=V3["batch"],
        gpu=dev["gpu"],
    )
    params = tune(root, plan)
    for seed in SEEDS:
        gc.collect()
        torch.cuda.empty_cache()
        train(root, plan, seed, params)
        gc.collect()
        torch.cuda.empty_cache()
        validation(root, plan, seed, params)
        dest = root.parent / f"HD_V3_{seed}.zip"
        if not dest.exists():
            archive(root, seed)
            log(root, "seed_backup", seed=seed, file=dest.name)
    gc.collect()
    torch.cuda.empty_cache()
    test(root, plan, params)
    gc.collect()
    torch.cuda.empty_cache()
    stats = statistics_v3.run(root, V3["bootstrap"], DEV)
    assert stats["n"] == V3["test_n"] and stats["seeds"] == SEEDS
    figures = plots_v3.run(root)
    log(
        root,
        "complete",
        paths=stats["n"],
        opened=stats["opened"],
        figures=len(figures),
        scores={r["method"]: round(r["score_bp"], 3) for r in stats["ranking"]},
        primary=stats["clears_both_adjusted"],
    )
    print("RESULT", archive(root, "all"), flush=True)


if __name__ == "__main__":
    root = Path("results").absolute()
    try:
        run(root)
    except Exception:
        log(root, "interrupted", error=traceback.format_exc()[-2200:])
        raise
