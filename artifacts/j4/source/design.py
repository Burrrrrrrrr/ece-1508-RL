"""V3 frozen allocation and metrics. All return figures are in initial-capital bp."""

import csv
import datetime
import json
import math
import os
from pathlib import Path

import torch

import engine
import fast_audit
import learning
import market
import solver
from rollout import Runner

DEV = "cuda"
SEEDS = [11, 29, 47, 71, 97]
NAMES = (*learning.KEYS, "jh", "hh")
REFS = ("hold", "delta", "fixed")
ABLATIONS = {"j": "je", "h": "he"}
GRID = [(a, b) for a in (3e-4, 1e-4) for b in (1.0, 5.0)]
TUNE = [163, 179]
FIELDS = "net cost turnover decisions managed exit risk rejections margin minutes".split()
META = "block lane family product hold side kind tier capital groups month iv0".split()
# Keep the exact protocol strings for compatibility with the archived run.
# V2 refers to the generator design inherited by this simulation.
V3 = dict(
    protocol="HD-SIM-V3.1",
    batch=512,
    batches=512,
    seeds=SEEDS,
    names=NAMES,
    market="V2 synthetic six-family generator. FP64 ledger, FP32 policies.",
    groups="Paired paths per training seed. No V2 market is reused.",
    calibrate="One independent 512-path HOLD VaR95 sample per seed. EMA 0.1 after each batch.",
    validation_n=8192,
    interval=32,
    test_n=50000,
    bootstrap=5000,
    bootstrap_seed=870031,
    selection="Max validation mean bp minus loss CVaR95 across trained snapshots, then lower cost, then earlier batch. Zero is diagnostic.",
    tuning="J learning rate x gradient norm clip. Two dev seeds, 64 batches each, common dev 2048, highest mean score, then lower cost, then grid order.",
    tuning_seeds=TUNE,
    grid=GRID,
    refs=REFS,
    meta=META,
    columns=FIELDS,
    menu=engine.MENU,
    tail="Negative of mean lowest 5 percent of net return with fractional boundary. Include all requests.",
    inference="Deterministic policy. Average per-seed metrics. 5000 paired path resamples. Two-sided 95% and 98.75% simultaneous intervals for the four J/H PPO vs HOLD/template-Delta score comparisons, conditional on trained seeds.",
    attribution="je/he replay the full policy's exit instruction at its decision minute with no hedge on their own account. jh/hh train independently with no voluntary exit. Risk stops stay live. Fixed buys both wings on shorts.",
    splits="First n lanes per listed batch, zero-based. Final partial test block generated to full width then trimmed before scoring.",
    limitations="Simulated single-market law with stylized fees, liquidity and margin, six tradable options, one-second fills. Delta is an integer template. No claim about historical profitability.",
)


def schedule(width):
    def blocks(first, n, size):
        return [[first + i, min(size, n - i * size)] for i in range(math.ceil(n / size))]

    s = dict(
        validation=blocks(3400000, V3["validation_n"], width),
        test=blocks(3500000, V3["test_n"], width),
        tune_eval=blocks(3300000, 2048, width),
        eval_batch=width,
        train={},
        calibration={},
    )
    for i, key in enumerate(SEEDS + TUNE):
        s["train"][str(key)] = [
            3200000 + 1000 * i + j for j in range(V3["batches"] if key in SEEDS else 64)
        ]
        s["calibration"][str(key)] = 3100000 + i
    ids = (
        sum(s["train"].values(), [])
        + list(s["calibration"].values())
        + [x[0] for k in ("test", "validation", "tune_eval") for x in s[k]]
    )
    assert len(ids) == len(set(ids)) and sum(x[1] for x in s["test"]) == V3["test_n"]
    return s


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def atomic(path, writer):
    temp = path.with_suffix(path.suffix + ".tmp")
    path.parent.mkdir(exist_ok=True, parents=True)
    writer(temp)
    os.replace(temp, path)


def save(path, object_):
    atomic(
        path,
        lambda f: f.write_text(
            json.dumps(object_, indent=2, allow_nan=False, default=lambda a: a.item()) + "\n",
            encoding="utf8",
        ),
    )


def store(path, state):
    atomic(path, lambda f: torch.save(state, f))


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def csv_out(path, rows):
    def emit(f):
        with f.open("w", newline="", encoding="utf8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    atomic(path, emit)


def log(root, phase, **info):
    row = dict(
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        phase=phase,
        **info
    )
    save(root / "status.json", row)
    line = json.dumps(row, allow_nan=False)
    with (root / "events.jsonl").open("a", encoding="utf8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def digest(x):
    # x is N by 10, columns in FIELDS order
    n = len(x) * 0.05
    k = int(n)
    a = x[:, 0].sort().values
    loss = -(a[:k].sum() + a[min(k, len(x) - 1)] * (n - k)) / n
    values = torch.cat((x.mean(0), loss[None])).tolist()
    if not all(map(math.isfinite, values)):
        raise ValueError("Invalid economics")
    return dict(zip(FIELDS, values), cvar=values[-1], score=values[0] - values[-1])


def method(name):
    return {"jh": "j", "hh": "h", "je": "exit", "he": "exit"}.get(name, name)


def agent(name, seed, params=GRID[0]):
    k = method(name)
    if k not in learning.KEYS:
        return None
    lr, clip = params if k == "j" else GRID[0]
    return learning.Agent(
        k,
        engine.width(k),
        engine.N_ACTIONS,
        DEV,
        seed,
        actor_lr=lr,
        clip=clip,
        hedge_only=name in ("jh", "hh"),
        total_batches=V3["batches"],
    )


def runner(name, model=None, training=False):
    return Runner(method(name), model, training, True)


def tape(size, seed):
    p = market.generate(size, seed, DEV)
    return p, engine.pack(p)


def metadata(p, pack, block):
    g = pack[0]["groups"]
    return torch.stack(
        (
            g.new_full(g.shape, block),
            torch.arange(len(g), device=DEV),
            *(p[k] for k in META[2:9]),
            g,
            p["month"],
            p["iv"][0, :, 0],
        ),
        1,
    )


def close_signal(out):
    a = out["action"]
    return out["valid"] & ((a[:, :, 0] > 0.5) if a.ndim == 3 else a == 1)


@torch.no_grad()
def economics(p, out):
    post = out["evidence"][..., :6]
    before = torch.cat((out["initial"][None, :, :6], post[:-1]))
    valid = out["valid"]
    changed = (post != before).any(-1)
    nonexit = valid & ~close_signal(out)
    proposed = (out["attempted"] != before).any(-1) & nonexit
    fills = changed & nonexit
    margin = (p["fill_margin"] * (-post).relu()).sum(-1)
    opening = (p["margin"][0] * (-before[0]).relu()).sum(-1)
    # Include the first risk-stop mark but no quotes after liquidation.
    stop = out["evidence"][..., 6]
    count = torch.where(stop > 0, stop, p["risk_count"])
    live = valid[..., None] & (torch.arange(5, device=post.device) < count[..., None])
    marks = (p["risk_margin"] * (-post).relu().unsqueeze(2)).sum(-1)
    minute_peak = marks.masked_fill(~live, 0).amax((0, 2))
    peak = (margin * valid).amax(0).maximum(minute_peak).maximum(opening) / p["capital"]
    end = out["final"]
    x = torch.stack(
        (
            out["net_bp"],
            out["cost_bp"],
            fast_audit.turnover(out),
            valid.sum(0),
            fills.sum(0),
            end[:, 8] == 2,
            end[:, 8] == 3,
            end[:, 10],
            peak,
            end[:, 9],
        ),
        1,
    )
    return x, torch.stack((nonexit.sum(), proposed.sum(), fills.sum()))


def check_collect(r, p, packed, signal=None):
    d = r.collect(p, packed, signal=signal)
    checks = fast_audit.verify(p, d)
    if r.agent is not None and r.agent.hedge_only and checks["exits"]:
        raise RuntimeError("Voluntary close in hedge arm")
    values, counts = economics(p, d)
    return d, values, counts, checks


def audit_record(rows, name, info):
    rec = rows.setdefault(name, dict())
    for k, v in info.items():
        if k == "passed":
            continue
        rec[k] = max(v, rec.get(k, 0.0)) if k.startswith("max_") else rec.get(k, 0) + v


def rates(counts):
    n, a, b = counts.tolist()
    return dict(proposal_rate=a / max(n, 1), fill_rate=b / max(n, 1))


def evaluate(runners, p, pack, audit):
    # Separate copy of the account for exit instructions, without future labels.
    for name, r in runners.items():
        d, v, counts, checks = check_collect(r, p, pack)
        audit_record(audit, name, checks)
        yield name, v, counts
        if name in ABLATIONS and "counter" in r.__dict__:
            signal = close_signal(d)
            del d
            d, v, counts, checks = check_collect(r.counter, p, pack, signal=signal)
            audit_record(audit, ABLATIONS[name], checks)
            yield ABLATIONS[name], v, counts
        del d


def backend():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report = dict(j=solver.enable_cuda(DEV))
    try:
        import cuda_menu

        report["h"] = cuda_menu.enable(DEV)
    except ImportError:
        report["h"] = dict(enabled=False, reason="reference H menu")
    import cuda_execution

    report["execution"] = cuda_execution.enable(DEV)
    return report
