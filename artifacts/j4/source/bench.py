"""A100 gates. The simulation paths and updated pilot weights are discarded."""

import gc
import subprocess
import threading

import torch

import fast_audit
import learning_checks
import market
import pilot
from design import DEV, agent, check_collect, close_signal, log, runner, save, tape
from rollout import clocks


def sample(stop, rows):
    try:
        while not stop.is_set():
            x = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            )
            rows.append(list(map(float, x.splitlines()[0].split(","))))
            stop.wait(0.35)
    except (ValueError, OSError, subprocess.SubprocessError):
        pass


def profile(B, seed):
    torch.cuda.reset_peak_memory_stats()
    p, pack, prep = pilot.batch(B, seed, DEV)
    out = []
    for k in ("j", "h"):
        a = agent(k, 107)
        r = runner(k, a)
        d = r.collect(p, pack, limit=3)
        del d
        start = clocks(DEV)
        d = r.collect(p, pack)
        elapsed = clocks(DEV) - start
        stats = fast_audit.verify(p, d)
        audit = clocks(DEV) - start - elapsed
        out.append(
            dict(
                learner=k,
                collection_s=elapsed,
                audit_s=audit,
                decisions=stats["decisions"],
                decision_s=stats["decisions"] / elapsed,
                paths_s=B / elapsed,
                with_audit=B / (elapsed + audit),
                max_gap=stats["max_cash_gap_cny"],
            )
        )
        del d, r, a
    return dict(
        width=B,
        generation_s=prep,
        models=out,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        pairs_per_s=B / sum(x["collection_s"] + x["audit_s"] for x in out),
    )


def gates(root, device, acc):
    g = root / "preflight"
    g.mkdir(exist_ok=True, parents=True)
    proof = dict(
        device=device,
        acceleration=acc,
        clock=market.check_market(DEV),
        updates=learning_checks.run(DEV),
    )
    p, pack = tape(64, 3600211)
    proof.update(
        solver=pilot.solver_test(p, DEV, g),
        safety=pilot.check_safety(p, pack),
        graph=pilot.graph_test(p, pack, DEV),
    )
    for name in ("j", "h", "hh", "jh", "delta", "fixed", "hold"):
        r = runner(name, agent(name, 107))
        d, x, _, stats = check_collect(r, p, pack)
        assert stats["decisions"] == pilot.verify(p, d)["decisions"]
        if name in ("j", "h"):
            s = close_signal(d)
            # Force a timed exit for every active case and verify independent cash.
            s[3] = True
            do, *_ = check_collect(runner("je"), p, pack, s)
            assert not (do["valid"][4:]).any()
            pilot.verify(p, do)
        del r, d, x
    proof.update(ledger_parity=True, exit_replay=True)
    del p, pack
    save(g / "gates.json", proof)
    log(root, "gates_passed", gpu=device["gpu"], kernel=acc)
    stats = []
    stop = threading.Event()
    sampler = threading.Thread(target=sample, args=(stop, stats), daemon=True)
    sampler.start()
    rows = []
    for b in (128, 256, 512, 1024, 2048):
        gc.collect()
        torch.cuda.empty_cache()
        try:
            row = profile(b, 3600212)
            rows.append(row)
            log(
                root,
                "bench",
                width=b,
                paths_s=[round(x["with_audit"]) for x in row["models"]],
                peak_GiB=round(row["peak_gib"], 2),
            )
        except torch.cuda.OutOfMemoryError:
            if b <= 512:
                raise
            break
    stop.set()
    sampler.join(timeout=3)
    # Headroom for persistent models, graph pools and the accounting pass.
    width = max(
        (r for r in rows if r["width"] >= 512 and r["peak_gib"] < 0.58 * device["memory_gib"]),
        key=lambda r: r["pairs_per_s"],
    )["width"]
    save(g / "bench.json", dict(rows=rows, gpu_util_memMiB_watts=stats, selected_width=width))
    gc.collect()
    torch.cuda.empty_cache()
    return width
