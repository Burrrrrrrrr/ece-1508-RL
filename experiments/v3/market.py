"""Synthetic 2024 session clock, evolving smile and executable 1-second quotes.

No historical prices. Day conventions follow the project calendar, with simulated
listing/grid, symmetric all-in fees and intraday margins. All times are Shanghai.
The external request and shock stream for each lane depend only on seed and lane.
"""

from datetime import date, timedelta
from functools import lru_cache
import math
import numpy as np
import torch


PRODUCTS = (
    "510050",
    "HO",
    "510300",
    "159919",
    "IO",
    "510500",
    "159922",
    "MO",
    "588000",
    "588080",
    "159915",
)
FAMILIES = ("50", "300", "500", "1000", "STAR50", "CHINEXT")
KINDS = ("straddle", "strangle", "reverse")
HORIZONS = (0, 1, 3, 5, 10)
# Anchor prices and grid increments are simulation parameters, not exchange data.
ANCHORS = np.array([2.5, 2500, 3.8, 3.8, 3800, 5.5, 5.5, 5400, 0.88, 0.88, 1.95])
SPACING = np.array([0.05, 50, 0.1, 0.1, 50, 0.1, 0.1, 100, 0.02, 0.02, 0.05])
BASE_VOL = np.array([0.18, 0.19, 0.225, 0.26, 0.30, 0.28])
RATE = 0.015


@lru_cache(None)
def _sessions():
    # XSHG_2024_annual, from the 2020–24 session calendar bundled in the project.
    closed = set()
    for m, a, b in [
        (1, 1, 1),
        (2, 9, 17),
        (4, 4, 6),
        (5, 1, 5),
        (6, 10, 10),
        (9, 15, 17),
        (10, 1, 7),
    ]:
        closed.update(date(2024, m, i) for i in range(a, b + 1))
    days = [date(2024, 1, 1) + timedelta(i) for i in range(366)]
    sessions = [d for d in days if d.weekday() < 5 and d not in closed]
    expiries = np.zeros((2, 12), np.int64)
    for idx, dow, nth in ((0, 2, 4), (1, 4, 3)):
        for m in range(1, 13):
            raw = [d for d in days if d.month == m and d.weekday() == dow][nth - 1]
            expiries[idx, m - 1] = next(i for i, d in enumerate(sessions) if d >= raw)
    return sessions, expiries, np.array([(d - sessions[0]).days for d in sessions])


def _request(B, seed):
    sessions, expiry, calendar = _sessions()
    r = np.random.default_rng(np.random.SeedSequence([int(seed), 721]))
    u = r.random((B, 18))
    fam = (6 * u[:, 0]).astype(int)
    prod = np.array([0, 2, 5, 7, 8, 10])[fam] + (
        np.array([2, 3, 2, 1, 2, 1])[fam] * u[:, 1]
    ).astype(int)
    idx = np.isin(prod, (1, 4, 7))
    hold = np.array(HORIZONS)[(5 * u[:, 2]).astype(int)]
    start = (sum(d.month <= 8 for d in sessions) * u[:, 3]).astype(int)
    entry = np.where(u[:, 4] < 0.5, 90 * u[:, 5], 120 + 60 * u[:, 5]).astype(int)
    deadline = hold * 240 + 230 - entry
    tier = (u[:, 6] * 5).astype(int)
    kind = np.searchsorted([0.37, 0.72], u[:, 7], side="right")
    month = np.empty(B, int)
    exp, far = np.empty(B, int), np.empty(B, int)
    for i, d in enumerate(start):
        calendar_month = sessions[d].month - 1
        expiries = expiry[int(idx[i])]
        front = int(np.searchsorted(expiries, d))
        listed = [m for m in range(front, 12) if m - front < 2 + int(idx[i]) or m % 3 == 2]
        eligible = [
            m
            for m in listed
            if calendar_month <= m <= calendar_month + 2 and expiries[m] >= d + hold[i] + 2
        ]
        m = eligible[int(u[i, 8] * len(eligible))]
        month[i] = m - calendar_month
        exp[i] = expiries[m]
        far[i] = expiries[listed[listed.index(m) + 1]]
    # All 17 simulated core strikes; draws for uneven pairs are genuinely joint.
    grid = np.arange(-8, 9)
    w = np.exp(-0.5 * (grid / 1.5) ** 2)
    k = grid[np.searchsorted(np.cumsum(w) / w.sum(), u[:, 9])]
    lo, hi = np.triu_indices(len(w), 1)
    joint = w[lo] * w[hi]
    pair = np.searchsorted(np.cumsum(joint) / joint.sum(), u[:, 10])
    a, b = grid[lo[pair]], grid[hi[pair]]
    c = np.where(kind == 0, k, np.where(kind == 1, b, a))
    p = np.where(kind == 0, k, np.where(kind == 1, a, b))
    gap = SPACING[prod]
    atm = ANCHORS[prod] + (np.floor(7 * u[:, 11]) - 3) * gap
    spot = atm + (u[:, 12] - 0.5) * gap
    zero = np.zeros(B, int)
    # The two wing hedges can be two grid points beyond the outer core strike.
    ranks = np.stack(
        (
            c,
            p,
            np.maximum(0, np.maximum(c, p)) + 2,
            np.minimum(0, np.minimum(c, p)) - 2,
            zero,
            zero,
        ),
        1,
    )
    return dict(
        family=fam,
        product=prod,
        hold=hold,
        month=month,
        tier=tier,
        kind=kind,
        side=np.where(u[:, 13] < 0.5, 1.0, -1.0),
        capital=np.floor(100000 * 100 ** u[:, 14] + 0.5),
        load=np.where(tier == 0, 0.0, (tier - 1 + u[:, 15]) / 4),
        mult=np.where(idx, 100.0, 10000.0),
        fee=np.where(idx, 20.0, 2.6),
        tick=np.where(idx, 0.2, 0.0001),
        is_index=idx,
        strike=atm[:, None] + ranks * gap[:, None],
        atm=atm,
        gap=gap,
        call=np.tile(np.array([True, False] * 3), (B, 1)),
        date_id=np.array([int(sessions[d].strftime("%Y%m%d")) for d in start]),
        entry=570 + entry + 90 * (entry >= 120),
        deadline=deadline,
        steps=(deadline + 4) // 5,
        expiry_gap=exp - start - hold,
        expiry_days=calendar[exp] - calendar[start],
        far_days=calendar[far] - calendar[start],
        start_spot=spot,
        session_days=calendar[start[:, None] + np.arange(11)] - calendar[start, None],
        annual_vol=BASE_VOL[fam],
        initial_iv_shift=(u[:, 16] - 0.5) * 0.09,
        drift=(u[:, 17] - 0.5) * 0.36,
    )


def _smoothed(z, time, half_life):
    """Exact irregular OU on the business-variance clock, stationary at entry."""
    t = time * (math.log(2.0) / half_life)
    scale = torch.exp(t)
    dt = t[1:] - t[:-1]
    innovation = torch.sqrt(-torch.expm1(-2 * dt))
    return torch.cat((z[:1], z[1:] * scale[1:] * innovation), 0).cumsum(0) / scale


def _path(req, seed, T):
    # Driver arrays are sampled once per exogenous tape (identical CPU/GPU draws).
    B = len(req["hold"])
    dev = req["hold"].device

    def noise(n, d):
        # Fixed stride per lane preserves lane prefixes when B changes.
        r = np.random.default_rng(np.random.SeedSequence([int(seed), 9567, n]))
        return (
            torch.from_numpy(r.standard_normal((B, n, d), dtype=np.float32))
            .to(device=dev, dtype=torch.float64)
            .permute(1, 0, 2)
        )

    z = noise(2631, 7)[: 5 * T + 1]
    sec = noise(527, 2)
    z1 = torch.cat((sec[:T], sec[-1:]), 0)
    minute = torch.arange(5 * T + 1, device=dev)[:, None].minimum(req["deadline"])
    anchor = req["entry"] - 570 - 90 * (req["entry"] >= 780)
    day = (minute + anchor) // 240
    ix = (minute + anchor) % 240
    clock = 570 + ix + 90 * (ix >= 120)
    civil = req["session_days"].gather(1, day.T).T
    elapsed = civil * 1440 + clock - req["entry"]
    # Split business-day variance into 74% intraday, 4% lunch and 22% overnight.
    # Multiple calendar days away add 8% per extra closed day, never 240 trades.
    t = (0.74 / 240) * minute.double() + 0.04 * (
        day + (ix >= 120).long() - (anchor >= 120).long()
    ).double()
    t = t + 0.22 * day.double() + 0.08 * (civil - day).double()
    dt = t[1:] - t[:-1]
    # Pricing volatility can be expensive or cheap relative to realized vol.
    # A mean-reverting event factor permits volatility run-ups and crushes.
    lv = _smoothed(z[..., 0], t, 1.55)
    premium = _smoothed(z[..., 1], t, 0.72)
    liquid = _smoothed(z[..., 2], t, 0.23)
    directional = _smoothed(z[..., 3], t, 1.8)
    vol = (req["annual_vol"] * torch.exp(0.23 * lv - 0.0529)).clamp(0.08, 0.72)
    real = vol[:-1]
    sep = (0.74 / 240) / 60
    # First second is part of each decision minute, not a second unrelated path.
    first = torch.zeros_like(dt)
    first[::5] = sep
    first = first.minimum(dt)
    dw = z[1:, :, 4] * torch.sqrt((dt - first).clamp_min(0))
    dw[::5] += math.sqrt(sep) * z1[:T, :, 0] * (dt[::5] > 0)
    mu = req["drift"] + 0.13 * directional[:-1]
    # Compensated symmetric log jumps. Their intensity scales with elapsed risk time.
    jp = (0.011 * torch.exp(0.52 * lv[:-1])).clamp_max(0.08) * dt
    jump_size = 0.034 + 0.035 * torch.sigmoid(lv[:-1])
    signed_jump = torch.sign(z[1:, :, 5]) * jump_size
    jump = signed_jump * (torch.special.ndtr(z[1:, :, 6]) < jp)
    lr = (
        (mu - 0.5 * real.square()) * dt / 244
        + real * dw / math.sqrt(244)
        + jump
        - torch.log1p(jp * (torch.cosh(jump_size) - 1))
    )
    spot = req["start_spot"] * torch.exp(torch.cat((torch.zeros_like(t[:1]), lr.cumsum(0))))
    iv = (0.72 * vol + 0.28 * req["annual_vol"] + req["initial_iv_shift"] + 0.021 * premium).clamp(
        0.075, 0.8
    )
    # Market-wide liquidity also deteriorates in high-volatility states.
    liq = torch.exp((0.44 * liquid + 0.19 * lv).clamp(-1.5, 1.5))
    state = torch.stack((spot, iv, liq, lv, premium, elapsed), -1)
    close = state[-1:]
    fill = torch.cat((state[:-1:5], close), 0)
    # Last row is the first second of the compulsory 14:50 liquidation minute.
    v = torch.cat((vol[:-1:5], vol[-1:]), 0)
    trend = torch.cat((directional[:-1:5], directional[-1:]), 0)
    fill[..., 0] *= torch.exp(
        (req["drift"] + 0.13 * trend - 0.5 * v * v) * sep / 244
        + v * math.sqrt(sep / 244) * z1[..., 0]
    )
    fill[..., 2] *= torch.exp(0.025 * z1[..., 1])
    fill[..., 5] += 1 / 60
    return state, fill, day[:-1:5], clock[:-1:5]


def quote(req, state, strike=None, call=None, far=None, greeks=True):
    """Quote arbitrary contracts in [B,K] at visible [...,B,6] market states.
    SSVI total variance with maturity-dependent ATM vol; use ACT/365F and
    Black–Scholes Greeks at fixed local IV. Vega is per 1.0 absolute vol.
    """
    spot, atm, liq, lv, prem, elapsed = state.unsqueeze(-1).unbind(-2)
    if strike is None:
        strike, call = req["strike"], req["call"]
        far = torch.arange(6, device=spot.device) >= 4
    expiry = (
        req["expiry_days"][:, None]
        if far is None
        else torch.where(far, req["far_days"][:, None], req["expiry_days"][:, None])
    )
    tau = (expiry.double() * 1440 + 900 - req["entry"][:, None] - elapsed) / (365 * 1440)
    root = torch.sqrt(tau)
    log_fk = torch.log(spot / strike) + RATE * tau
    # Positive term slope in normal states, a flatter curve under stress.
    slope = (0.035 - 0.08 * torch.tanh(0.6 * prem + 0.5 * lv)).maximum(-0.45 * atm)
    base = (atm + slope * tau).clamp(0.06, 0.85)
    rho = -0.34 - 0.19 * torch.tanh(0.5 * lv + 0.35 * prem)
    x = -0.56 * log_fk / (base * root)
    iv = base * torch.sqrt(0.5 * (1 + rho * x + torch.sqrt(1 + x * x + 2 * rho * x)))
    st = iv * root
    d1 = log_fk / st + 0.5 * st
    d2 = d1 - st
    dc = torch.special.ndtr(d1)
    discounted = strike * torch.exp(-RATE * tau)
    tick = req["tick"][:, None]
    mid = (
        (spot * dc - discounted * torch.special.ndtr(d2) + (~call) * (discounted - spot))
        .clamp_min(0)
        .maximum(tick)
    )
    away = (log_fk.abs() / 0.055).clamp_max(5)
    scale = (1 + 0.36 * away) * liq
    half = ((tick * 0.77 + 0.002 * mid) * scale).maximum(0.5 * tick).minimum(0.9 * mid)
    depth = torch.floor(torch.where(req["is_index"][:, None], 13.0, 30.0) / scale).clamp(1, 150)
    otm = torch.where(call, strike - spot, spot - strike).clamp_min(0)
    floor = (0.07 - 0.01 * req["is_index"][:, None].double()) * torch.where(call, spot, strike)
    collateral = (0.12 * spot - otm).maximum(floor)
    margin = (
        torch.where(
            call | req["is_index"][:, None], mid + collateral, (mid + collateral).minimum(strike)
        )
        * req["mult"][:, None]
    )
    result = dict(mid=mid, half=half, depth=depth, margin=margin)
    if greeks:
        pdf = torch.exp(-0.5 * d1.square()) / math.sqrt(2 * math.pi)
        result.update(
            iv=iv,
            delta=dc - (~call).double(),
            gamma=pdf / (spot * st),
            vega=spot * root * pdf,
            tau=tau,
        )
    return result


def chain(p, step, far=False):
    """Price both sides over the entire 17-strike synthetic request grid on demand."""
    strikes = p["atm"][:, None] + p["gap"][:, None] * torch.arange(-8, 9, device=p["atm"].device)
    strike = strikes.repeat_interleave(2, 1)
    call = (torch.arange(34, device=strike.device) % 2 == 0).expand_as(strike)
    return dict(
        strike=strike,
        call=call,
        **quote(p, p["state"][step], strike, call, torch.full_like(call, far))
    )


@torch.no_grad()
def generate(B, seed, device):
    req = _request(B, seed)
    T = int(req["steps"].max())
    p = {k: torch.as_tensor(v, device=device) for k, v in req.items()}
    state, fill, day, clock = _path(p, seed, T)
    visible = state[:-1:5].contiguous()
    remain = p["deadline"] - 5 * torch.arange(T, device=device)[:, None]
    p.update(
        state=visible,
        spot=visible[..., 0],
        day=day.contiguous(),
        clock=clock.contiguous(),
        valid=remain > 0,
        risk_count=remain.clamp(0, 5),
        end_spot=state[-1, :, 0],
        risk_spot=state[1:, :, 0].view(T, 5, B).transpose(1, 2).contiguous(),
        close_spot=fill[-1, :, 0],
    )
    p.update(quote(p, visible))
    p["next_tau"], p["tau"] = p["tau"][..., 4], p["tau"][..., 0]
    for k, v in quote(p, fill, greeks=False).items():
        p["fill_" + k], p["close_" + k] = v[:-1], v[-1]
    # Block transposition ensures contiguous, time-major slices for CUDA graph replay.
    for a in range(0, T, 128):
        b = min(T, a + 128)
        risk = quote(p, state[5 * a + 1 : 5 * b + 1], greeks=False)
        for k, v in risk.items():
            if a == 0:
                p["risk_" + k] = v.new_empty(T, B, 5, 6)
            p["risk_" + k][a:b].copy_(v.view(b - a, 5, B, 6).transpose(1, 2))
    return p


@torch.no_grad()
def check_market(device="cpu"):
    """Calendar, time-prefix, minute continuity and two-expiry quote checks."""
    seed, B = 910622, 32
    p = generate(B, seed, device)
    # Independently enumerate minute timestamps, retaining the handoff phase.
    time = np.r_[570:690, 780:900]
    now = {k: p[k].cpu().numpy() for k in ("entry", "day", "clock", "valid", "risk_count", "hold")}
    for b in range(B):
        start = now["entry"][b]
        h = now["hold"][b]
        cn = np.concatenate([time + 1440 * i for i in range(h + 1)])
        cn = cn[(cn >= start) & (cn < h * 1440 + 890)]
        mark = now["valid"][:, b]
        expected = cn[(cn - start) % 5 == 0]
        np.testing.assert_array_equal(np.arange(len(mark)) < len(expected), mark)
        np.testing.assert_array_equal(
            (now["clock"][:, b] + 1440 * now["day"][:, b])[mark], expected
        )
        np.testing.assert_array_equal(
            np.minimum(5, len(cn) - np.arange(0, len(cn), 5)), now["risk_count"][:, b][mark]
        )
        assert now["risk_count"][:, b].sum() == len(cn)
    # Simulate shorter prefixes without later shock increments, including the
    # 1-second delayed price. Future path length must not affect those decisions.
    n = 10
    state, fill, _, _ = _path(p, seed, n)
    torch.testing.assert_close(state[:-1:5], p["state"][:n], rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(
        quote(p, fill[:-1], greeks=False)["mid"], p["fill_mid"][:n], rtol=1e-9, atol=1e-9
    )
    torch.testing.assert_close(p["risk_mid"][:-1, :, 4], p["mid"][1:], rtol=1e-9, atol=1e-9)
    assert (p["expiry_gap"] >= 2).all() and (p["tau"] > 0).all()
    assert (p["strike"][:, 2] > p["start_spot"]).all() and (
        p["strike"][:, 3] < p["start_spot"]
    ).all()
    sign = torch.sign(p["strike"][:, 0] - p["strike"][:, 1])
    assert (sign == torch.tensor([0, 1, -1], device=device)[p["kind"]]).all()
    for t in (0, 4, 10):
        near, far = chain(p, t), chain(p, t, far=True)
        for curve in (near, far):
            C, P = curve["mid"][:, ::2], curve["mid"][:, 1::2]
            assert (C.diff(dim=1) <= 1e-8).all() and (P.diff(dim=1) >= -1e-8).all()
            assert (curve["mid"].unflatten(-1, (17, 2)).diff(n=2, dim=1) >= -1e-8).all()
            f = p["spot"][t, :, None] - curve["strike"][:, ::2] * torch.exp(
                -RATE * curve["tau"][:, ::2]
            )
            assert ((C - P - f).abs() <= p["tick"][:, None] + 1e-8).all()
        assert (far["tau"] * far["iv"].square() > near["tau"] * near["iv"].square()).all()
    return dict(
        seed=seed,
        lanes=B,
        scheduled_slots=int(p["valid"].sum()),
        minutes=int(p["risk_count"].sum()),
        prefix_decisions=n,
        min_expiry_gap=int(p["expiry_gap"].min()),
        grid_quotes_tested=3 * B * 34 * 2,
    )
