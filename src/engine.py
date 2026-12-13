"""Synthetic options engine. FP64 finance and FP32 policy interfaces.
Index order is core C/P, outer C/P, next listed C/P. Derivative prices are
per unit, position quantities are signed lots, and the numeraire is CNY.
"""

import torch
import solver

N_ACTIONS = 16
MENU = (
    "hold",
    "exit",
    "delta outer call",
    "delta outer put",
    "delta far call",
    "delta far put",
    "call insurance",
    "put insurance",
    "half wings",
    "full wings",
    "trim quarter",
    "trim half",
    "roll call",
    "roll put",
    "neutralize vega",
    "clear auxiliaries",
)
CONSTANTS = "capital tick fee mult hold side strike call product kind month load tier entry deadline".split()
VISIBLE = (
    "mid half depth delta gamma vega iv spot margin tau next_tau day clock valid risk_count".split()
)
EXEC = "mid half depth margin".split()
STREAM = VISIBLE + ["fill_" + k for k in EXEC] + ["risk_" + k for k in EXEC]
F64 = torch.float64


def cost(s, trade, prefix=""):
    qty = trade.abs()
    extra = qty.sub(s[prefix + "depth"]).relu()
    return qty * (s[prefix + "half"] * s["mult"][:, None] + s["fee"][:, None]) + (
        (2 / 3)
        * s["tick"][:, None]
        * s["mult"][:, None]
        * extra
        * (extra / s[prefix + "depth"]).sqrt()
    )


def mark(s, q, cash):
    return cash + (s["mid"] * q).sum(-1) * s["mult"]


def margin(s, q):
    return (s["margin"] * (-q).relu()).sum(-1)


def reserve(s, q):
    # No proceeds from selling protection are pledged before disposal.
    need = (-q).relu() * (s["mid"] * s["mult"][:, None] - s["margin"])
    return (cost(s, q) + need.relu()).sum(-1).maximum(0.05 * s["capital"])


def screen(s, q, cash, target, prefix=""):
    dq = target - q
    fees = cost(s, dq, prefix)
    next_cash = cash - (s[prefix + "mid"] * dq).sum(-1) * s["mult"] - fees.sum(-1)
    net = cash + (s[prefix + "mid"] * q).sum(-1) * s["mult"] - fees.sum(-1)
    coll = s[prefix + "margin"] * (-target).relu()
    # Sells releasing capital and covers are financed net of that leg's
    # own margin change. Check each intermediate fixed leg in sequence.
    free0 = cash - (s[prefix + "margin"] * (-q).relu()).sum(-1)
    delta_free = (
        s[prefix + "margin"] * ((-q).relu() - (-target).relu())
        - s[prefix + "mid"] * s["mult"][:, None] * dq
        - fees
    )
    need = (
        cost(s, target, prefix)
        + (
            (-target).relu() * (s[prefix + "mid"] * s["mult"][:, None] - s[prefix + "margin"])
        ).relu()
    ).sum(-1)
    floor = need.maximum(s["capital"] * 0.05)
    coll0 = s[prefix + "margin"] * (-q).relu()
    mx = coll0.sum(-1) + (coll - coll0).cumsum(-1).amax(-1)
    covered = (target[..., 2:4] >= -target[..., :2].relu()).all(-1) & (target[..., 4:] >= 0).all(-1)
    # A decrease of a covering long cannot leave the previous auxiliary
    # short uncovered during the core-first ordinary leg sequence.
    covered = covered & (q[..., 2:4] >= -target[..., :2].relu()).all(-1)
    ok = (
        covered
        & (free0 + delta_free.cumsum(-1).amin(-1) >= floor)
        & (mx <= 0.5 * net)
        & (net > 0.9 * s["capital"])
    )
    return ok, next_cash, fees.sum(-1)


def initial(p):
    # At handoff the initial paired opening is already confirmed at the first
    # snapshot. The capacity search also checks the intermediate call leg.
    s = {k: p[k] for k in CONSTANTS}
    s.update({k: p[k][0] for k in VISIBLE})
    c = s["capital"]
    z = torch.zeros_like(s["mid"])
    unit = z.clone()
    unit[:, :2] = s["side"][:, None]

    def ok(n):
        return screen(s, z, c, n[:, None] * unit)[0]

    # Fixed fee alone gives a finite upper bound via the loss limit.
    lo, hi = torch.zeros_like(c), (0.1 * c / (2 * s["fee"])).ceil() + 1
    for _ in range(20):
        mid = ((lo + hi) * 0.5).floor()
        good = ok(mid)
        lo, hi = torch.where(good, mid, lo), torch.where(good, hi, mid)
    assert not ok(lo + 1).any() and ok(lo).all()
    groups = (lo * s["load"] + 0.5).floor().clamp_min(1.0).minimum(lo)
    q = unit * groups[:, None]
    legal, cash, fees = screen(s, z, c, q)
    assert legal.all() and cash.isfinite().all()
    s.update(groups=groups, cash=cash, nav=mark(s, q, cash), reserve=reserve(s, q), cap_lots=lo)
    # state: q[6], cash, cumulative cost, terminal code, minute, rejection count
    state = torch.cat(
        (
            q,
            cash[:, None],
            fees[:, None],
            (groups == 0).double()[:, None],
            torch.zeros_like(q[:, :2]),
        ),
        1,
    )
    return s, state


def pack(p):
    s, x = initial(p)
    const = {k: s[k] for k in CONSTANTS + ["groups"]}
    T, B = p["valid"].shape
    fields = [p[k].reshape(T, B, -1).double() for k in STREAM]
    # Features use strictly current or past five-minute returns. No lookahead
    # from price arrays, policy-independent future events, or the HOLD comparator.
    lr = p["spot"].log().diff(dim=0, prepend=p["spot"][:1].log())
    past = lr.square().cumsum(0)
    rv = past - torch.cat((torch.zeros_like(past[:12]), past[:-12]), 0)
    fields.append(torch.stack((lr * 100, rv.clamp_min(0).sqrt() * 30), -1))
    sizes = [v.size(-1) for v in fields]
    return const, x, torch.cat(fields, -1).contiguous(), sizes, s["cap_lots"]


def unpack(row, sizes, const):
    s = dict(const)
    for k, v in zip(STREAM + ["rv"], row.split(sizes, -1)):
        if k.startswith("risk_") and k != "risk_count":
            v = v.view(len(row), 5, 6)
        elif v.size(1) == 1:
            v = v[:, 0]
        s[k] = v
    return s


def obs(s, q, fees):
    c = s["capital"]
    g = s["groups"].clamp_min(1.0)
    spot = s["spot"]
    mult = s["mult"]
    d = s["delta"]
    rel = (s["strike"] / spot[:, None] - 1) * 10
    price = s["mid"] / spot[:, None]
    pnl = (s["nav"] / c - 1) * 20
    elapsed = (
        s["day"] * 240
        + s["clock"]
        - s["entry"]
        - 90 * ((s["clock"] >= 780).double() - (s["entry"] >= 780).double())
    )
    scalar = torch.stack(
        [
            s["side"],
            s["hold"] / 10,
            s["month"] / 2,
            s["kind"] - 1,
            s["product"] / 10,
            (c / 1e6).log(),
            s["groups"].log1p() * 0.2,
            s["load"],
            pnl,
            fees / c * 100,
            s["cash"] / c,
            s["reserve"] / c,
            margin(s, q) / c,
            s["tau"] * 5,
            s["next_tau"] * 5,
            (s["deadline"] - elapsed) / 2400,
            (s["clock"] - 570) / 330,
            (d * q).sum(1) / g,
            (q * s["gamma"]).sum(1) * spot / g * 0.005,
            (q * s["vega"]).sum(1) / spot / g,
            mult * spot * g / c * 0.01,
        ],
        1,
    )
    return (
        torch.cat(
            (
                scalar,
                s["rv"],
                q / g[:, None],
                rel,
                price * 10,
                d,
                s["iv"] * 3,
                s["half"] / s["mid"],
                s["depth"].log1p() / 5,
                s["margin"] / c[:, None] * g[:, None],
            ),
            1,
        )
        .clamp(-10, 10)
        .float()
    )


BASE_DIM = 21 + 2 + 6 * 8


def width(key):
    return BASE_DIM if key == "j" else BASE_DIM + N_ACTIONS * 5


def menu(s, q, cash):
    g = s["groups"].clamp_min(1.0)
    t = q[:, None, :].expand(-1, N_ACTIONS, -1).clone()
    t[:, 1] = 0
    d = s["delta"]
    # Each directional template minimizes residual Delta along one hedge leg.
    signed = (d * q).sum(-1, keepdim=True)
    hd = d[:, 2:]
    change = -signed / torch.where(hd.abs() > 0.0001, hd, torch.ones_like(hd))
    floor = torch.cat((-q[:, :2].relu(), torch.zeros_like(q[:, :2])), 1)
    target = (
        (q[:, 2:] + torch.where(hd.abs() > 0.0001, change, 0.0)).round().clamp(floor, g[:, None])
    )
    t[:, 2:6, 2:].diagonal(dim1=1, dim2=2).copy_(target)
    t[:, 6, 2] = g
    t[:, 7, 3] = g
    t[:, 8, 2:4] = (g[:, None] / 2).ceil()
    t[:, 9, 2:4] = g[:, None]
    for slot, frac in ((10, 0.75), (11, 0.5)):
        t[:, slot] = q.sign() * (q.abs() * frac).floor()
        t[:, slot, :2] = q[:, :2].sign() * t[:, slot, :2].abs().clamp_min(1.0)
    for i in (0, 1):
        transfer = q[:, i].sign() * (q[:, i].abs() / 2).floor()
        t[:, 12 + i, i] -= transfer
        t[:, 12 + i, 4 + i] = (q[:, i + 4] + transfer).clamp(-g, g)
    v = s["vega"]
    adj = -(v * q).sum(-1) / v[:, 4:].sum(-1).clamp_min(1.0e-9)
    t[:, 14, 4:] = (q[:, 4:] + adj.round()[:, None]).clamp_min(0.0).minimum(g[:, None])
    t[:, 15, 2:] = 0
    sc = {
        k: s[k][:, None]
        for k in ("fee", "mult", "tick", "mid", "depth", "half", "margin", "capital")
    }
    ok, _, fees = screen(sc, q[:, None], cash[:, None], t)
    # Exact duplicate detection by pairwise comparison at 16 slots.
    same = (t[:, None, :, :] == t[:, :, None, :]).all(-1).tril(-1).any(-1)
    ok[:, 0:2] = True
    ok = ok & ~same
    # Real-time menu previews are computed before the H actor.
    delta = (t * d[:, None]).sum(-1) / g[:, None]
    vega = (t * v[:, None]).sum(-1) / (g * s["spot"])[:, None]
    coll = (s["margin"][:, None] * (-t).relu()).sum(-1) / s["capital"][:, None]
    data = torch.stack((ok.double(), fees / s["capital"][:, None] * 1000, delta, vega, coll), -1)
    return t, ok, (data * ok[:, :, None]).flatten(1).clamp(-10, 10).float()


def emergency(s, q, cash):
    # Find the first risk event between decisions, even in an overnight gap.
    mid = s["risk_mid"]
    nav = cash[:, None] + (mid * q[:, None]).sum(-1) * s["mult"][:, None]
    mar = (s["risk_margin"] * (-q[:, None]).relu()).sum(-1)
    trig = (nav <= 0.9 * s["capital"][:, None]) | (mar > 0.5 * nav) | (mar > cash[:, None])
    minute = torch.arange(5, device=q.device)[None, :]
    hit = trig & (minute < s["risk_count"][:, None])
    idx = hit.long().argmax(1)

    def get(name):
        return s["risk_" + name].gather(1, idx[:, None, None].expand(-1, 1, 6)).squeeze(1)

    m = get("mid")
    fields = dict(
        mid=m, half=get("half"), depth=get("depth"), tick=s["tick"], fee=s["fee"], mult=s["mult"]
    )
    return hit.any(-1), idx + 1, mark(fields, q, cash), cost(fields, q).sum(-1)


def decision(s, state, agent, key, training):
    q = state[:, :6]
    cash, fees, code, minute, rejections = state[:, 6:].unbind(-1)
    live = (code == 0) & (s["valid"] > 0)
    s.update(cash=cash, nav=mark(s, q, cash), reserve=reserve(s, q))
    z = obs(s, q, fees) if agent is not None else None
    if key == "j":
        mask = torch.ones((len(q), N_ACTIONS), device=q.device, dtype=torch.bool)
        a = agent.act(z, mask, training)
        target = solver.joint(s, q, a[:, 1:])
        exiting = a[:, 0] > 0.5
        target = torch.where(exiting[:, None], 0.0, target)
    elif key in ("hold", "fixed", "exit"):
        target = q.clone()
        if key == "fixed":
            # Fixed outer insurance only for a short core, no sale of naked options.
            target[:, 2:4] = torch.where(s["side"] < 0, s["groups"], 0.0)[:, None]
        mask = torch.ones((len(q), N_ACTIONS), device=q.device, dtype=torch.bool)
        exiting = s["signal"] if key == "exit" else code < 0
        if key == "exit":
            target = torch.where(exiting[:, None], 0.0, target)
        a = exiting.long()
    else:
        candidates, mask, preview = menu(s, q, cash)
        if getattr(agent, "hedge_only", False):
            mask[:, 1] = False
            preview[:, 5:10] = 0.0
        if agent is not None:
            z = torch.cat((z, preview), 1)
        if key == "delta":
            residual = (candidates * s["delta"][:, None]).sum(-1).abs()
            allowed = mask.clone()
            allowed[:, 1] = False
            allowed[:, 6:] = False
            a = residual.masked_fill(~allowed, torch.inf).argmin(1)
        else:
            a = agent.act(z, mask, training)
        target = candidates.gather(1, a[:, None, None].expand(-1, 1, 6)).squeeze(1)
        exiting = a == 1
    state1, evidence = execution(s, state, live, target, exiting, key)
    return state1, z, mask, a, live, evidence


def execution(s, state, live, target, exiting, key):
    q = state[:, :6]
    cash, fees, code, minute, rejections = state[:, 6:].unbind(-1)
    # Re-audit the proposal at the delayed execution quote. A complete close
    # can spend the reserve and release all margin on the same transaction.
    if key in ("hold", "exit"):
        paid = cost(s, q, "fill_").sum(-1)
        new_cash = cash + (s["fill_mid"] * q).sum(-1) * s["mult"] - paid
        allowed = exiting & (new_cash >= 0)
    else:
        feasible, new_cash, paid = screen(s, q, cash, target, "fill_")
        allowed = feasible | (exiting & (new_cash >= 0))
    if key in ("j", "fixed"):
        allowed = allowed & (exiting | screen(s, q, cash, target)[0])
    executed = live & allowed
    rejections = rejections + (live & ~allowed & (target != q).any(1)).double()
    post = torch.where(executed[:, None], target, q)
    cash = torch.where(executed, new_cash, cash)
    fees = fees + torch.where(executed, paid, 0.0)
    voluntary = executed & exiting
    hit, when, wealth, liquidation = emergency(s, post, cash)
    stop = live & hit & ~voluntary
    cash = torch.where(stop, wealth - liquidation, cash)
    fees = fees + torch.where(stop, liquidation, 0.0)
    code = torch.where(stop, 3.0, torch.where(voluntary, 2.0, code))
    duration = torch.where(stop, when.double(), s["risk_count"])
    minute = minute + torch.where(live & ~voluntary, duration, 0.0)
    final_q = torch.where(stop[:, None], 0.0, post)
    state1 = torch.cat((final_q, torch.stack((cash, fees, code, minute, rejections), 1)), 1)
    attempted = torch.where(live[:, None], target, q)
    evidence = torch.cat((post, torch.where(stop, when.double(), 0.0)[:, None], attempted), 1)
    return state1, evidence
