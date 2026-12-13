"""Shared preflight checks and independent accounting comparison."""

import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

import engine
import learning
import ledger
import market
import solver_check
import witness
from rollout import Runner, clocks

HERE = Path(__file__).resolve().parent
KEYS = list(learning.KEYS)


def save_json(file, x):
    Path(file).write_text(
        json.dumps(x, indent=2, allow_nan=False, default=lambda a: a.item()) + "\n"
    )


def save_csv(file, rows):
    with Path(file).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def make_agent(k, dev, seed):
    if k in KEYS:
        return learning.Agent(k, engine.width(k), engine.N_ACTIONS, dev, seed)


def batch(B, seed, dev):
    t = clocks(dev)
    p = market.generate(B, seed, dev)
    packed = engine.pack(p)
    return p, packed, clocks(dev) - t


def verify(p, out):
    r = ledger.reconcile(p, out["initial"], out["evidence"], out["final"], out["net_bp"])
    assert r["decisions"] == int(out["valid"].sum())
    denied = (out["attempted"] != out["evidence"][..., :6]).any(-1)
    assert torch.equal(denied.sum(0), out["final"][:, 10])
    previous = torch.cat((out["initial"][None, :, :6], out["evidence"][:-1, :, :6]), 0)
    assert ((previous == out["evidence"][..., :6]).all(-1) | ~denied).all()
    if out["action"].ndim == 2:
        legal = out["mask"].gather(2, out["action"].unsqueeze(-1)).squeeze(-1)
        assert (legal | ~out["valid"]).all()
    return r


def solver_test(p, dev, root):
    s, x = engine.initial(p)
    ix = (s["groups"] > 0).nonzero().flatten()[:16]
    assert ix.numel() == 16
    s = {k: v[ix] for k, v in s.items()}
    q = x[ix, :6].clone()
    q[:, 2:] = (s["groups"][:, None] * q.new_tensor([0.3, 0.17, 0.15, 0.25])).floor()
    q[:4, 2:] = 0
    q[4:10, 2:4] *= -s["side"][4:10, None]
    u = torch.from_numpy(np.random.default_rng(8191).uniform(-1, 1, (16, 6))).to(dev).float()
    u[0, 3] = -1
    u[1, 3] = 1
    solver_check.save(root / "solver_cases.npz", s, q, u)
    stats = solver_check.check(s, q, u)
    save_json(root / "solver.json", stats)
    assert stats["passed"] and stats["non_hold"] > 0, stats
    return {k: v for k, v in stats.items() if k != "rows"}


def check_safety(p, packed):
    const, x, rows, sz, cap = packed
    s = engine.unpack(rows[0], sz, const)
    s2 = {k: v for k, v in s.items() if not k.startswith(("risk_", "fill_"))}
    q = x[:, :6]
    huge = q.clone()
    huge[:, 4] = 1.0e9
    assert not engine.screen(s, q, x[:, 6], huge)[0].any()
    t, ok, pv = engine.menu(s, q, x[:, 6])
    assert torch.equal(t[:, 0], q) and ok[:, 0].all()
    assert (t[ok][:, 4:] >= 0).all()
    assert (t[ok][:, 2:4] >= -t[ok][:, :2].relu()).all()
    # Actor input is independent of all future execution and risk data.
    s.update(cash=x[:, 6], nav=engine.mark(s, q, x[:, 6]), reserve=engine.reserve(s, q))
    s2.update(cash=s["cash"], nav=s["nav"], reserve=s["reserve"])
    s2["rv"] = s["rv"]
    assert torch.equal(engine.obs(s, q, x[:, 7]), engine.obs(s2, q, x[:, 7]))
    for a, b in zip((t, ok, pv), engine.menu(s2, q, x[:, 6])):
        assert torch.equal(a, b)
    return dict(oversize_blocked=True, preview_without_future=True, menu_legal=True)


def graph_test(p, packed, dev):
    # Compare identical deterministic steps with graph and eager execution.
    rows = []
    for k in ("j", "h"):
        a = make_agent(k, dev, 42)
        a0 = Runner(k, a, False, False)
        a1 = Runner(k, a, False, True)
        d = a0.collect(p, packed, limit=12)
        e = a1.collect(p, packed, limit=12)
        for key in ("action", "mask", "evidence", "net_bp"):
            torch.testing.assert_close(d[key], e[key], rtol=1e-9, atol=1e-8)
        sec = []
        for runner in (a0, a1):
            t = clocks(dev)
            runner.collect(p, packed, limit=32)
            sec.append(clocks(dev) - t)
        rows.append(
            dict(key=k, eager_s=sec[0], graph_s=sec[1], speedup=sec[0] / sec[1], matched=True)
        )
    return rows


def inspect_device(dev):
    ck = witness.witness()
    ck.update(
        execution_device=dev, origin="Colab" if "COLAB_RELEASE_TAG" in os.environ else "local/other"
    )
    if dev == "cuda":
        ck["memory_gib"] = torch.cuda.get_device_properties(0).total_memory / 2**30
    return ck
