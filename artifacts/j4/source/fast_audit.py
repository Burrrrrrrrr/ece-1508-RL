"""Independent, device-side reconstruction of each complete simulated account.

The ledger uses only initial holdings, execution evidence and the price tape.
No calls to the trading engine, optimizer or its cash/funding routines. The
reference implementation in ledger.py is used separately for parity tests.
"""

import torch


def _friction(size, half, depth, mult, tick, fee):
    excess = (size - depth).clamp_min(0.0)
    impact = (2.0 / 3.0) * tick * excess * torch.sqrt(excess / depth)
    return (size * half + impact) * mult + fee * size


@torch.no_grad()
def turnover(out):
    """Contract lots traded per account, including opening and all exits."""
    q = out["evidence"][..., :6]
    initial = out["initial"][:, :6]
    before = torch.cat((initial[None], q[:-1]), dim=0)
    changes = (q - before).abs().sum(-1) * out["valid"]
    # The last live inventory is zero for a voluntary close. A remaining
    # inventory is liquidated either at the first risk stop or at maturity.
    last = (out["valid"].sum(0) - 1).clamp_min(0)
    lane = torch.arange(len(initial), device=q.device)
    residual = q[last, lane].abs().sum(-1)
    return initial.abs().sum(-1) + changes.sum(0) + residual


@torch.no_grad()
def verify(p, out):
    """Reconcile all rows, transferring only scalar totals and checks to CPU."""
    start, tape, end = out["initial"], out["evidence"], out["final"]
    T, B, K = tape.shape
    if not (K == 7 and start.shape == end.shape == (B, 11) and out["valid"].shape == (T, B)):
        raise AssertionError("Ledger: trace dimensions")
    device = tape.device
    tests = {}

    def require(condition, name):
        tests[name] = condition.all()

    def money(actual, expected, name):
        diff = (actual - expected).abs()
        require(diff <= 1e-6 + 1e-10 * expected.abs(), name)
        return diff.amax()

    c, mult, tick, fee, side, duration = (
        p[k].reshape(B) for k in ("capital", "mult", "tick", "fee", "side", "deadline")
    )
    qty, tick_l, fee_l = mult[:, None], tick[:, None], fee[:, None]
    open_q = start[:, :6]
    n = open_q[:, 0].abs()
    require((open_q[:, :2] == (n * side)[:, None]), "unpaired initial legs")
    require((open_q[:, 2:] == 0) & (n[:, None] == n[:, None].round()), "opening quantities")
    require((start[:, 8] == (n == 0)) & (start[:, 9:] == 0).all(-1), "opening state")
    opening_cost = _friction(open_q.abs(), p["half"][0], p["depth"][0], qty, tick_l, fee_l).sum(-1)
    initial_cash = c - (open_q * p["mid"][0]).sum(-1) * mult - opening_cost
    initial_gap = money(start[:, 6], initial_cash, "opening cash")
    money(start[:, 7], opening_cost, "opening cost")

    # Include the first terminating action, then ignore all padding. Rebuild
    # the live prefix from evidence, never trusting the rollout's valid flag.
    evidence = tape.contiguous()
    after, reported = evidence[..., :6], evidence[..., 6]
    require(torch.isfinite(evidence), "nonfinite trace")
    flat = (after == 0).all(-1)
    t = torch.arange(T, device=device)[:, None]
    cut = (reported != 0) | flat
    first = torch.where(cut, t, T).amin(0)
    alive = (5 * t < duration) & (n > 0) & (t <= first)
    require(alive == out["valid"], "live decision mask")
    require((reported == 0) | (alive & ~flat), "event on closed lane")
    require((after == after.round()) & (after.abs() <= n[:, None]), "integer position bounds")
    previous = torch.cat((open_q[None], after[:-1]), dim=0)
    change = after - previous
    changed = (change != 0).any(-1)
    denied = (out["attempted"] != after).any(-1)
    require(denied.sum(0) == end[:, 10], "rejection count")
    require(~denied | ~changed, "rejected order changed holdings")
    if out["action"].ndim == 2:
        legal = out["mask"].gather(2, out["action"].unsqueeze(-1)).squeeze(-1)
        require(legal | ~alive, "illegal action")
    exit_now = flat & alive
    managed = changed & alive & ~flat
    require(~alive | flat | (after[..., :2] * side[:, None] > 0).all(-1), "core changed direction")
    require(~alive | (after[..., :2].abs() <= previous[..., :2].abs()).all(-1), "core increase")
    require(
        ~alive
        | (
            (after[..., 4:] >= 0).all(-1)
            & (after[..., 2:4] >= -after[..., :2].clamp_min(0.0)).all(-1)
        ),
        "uncovered auxiliary short",
    )

    # Compute cash from signed fills, reconstructing each of the six
    # intermediate inventories with new prefix and old suffix positions.
    px, half, dep, marg = (p["fill_" + k] for k in ("mid", "half", "depth", "margin"))
    cost = _friction(change.abs(), half, dep, qty, tick_l, fee_l)
    flow = -px * qty * change - cost
    net_flow = flow.sum(-1).masked_fill(~alive, 0.0)
    cash = initial_cash + net_flow.cumsum(0)
    require(~exit_now | (cash >= 0.0), "negative free cash at voluntary exit")
    nav = cash + (px * qty * after).sum(-1)
    remaining = _friction(after.abs(), half, dep, qty, tick_l, fee_l)
    shorts = (-after).clamp_min(0.0)
    cover = shorts * (px * qty - marg).clamp_min(0.0)
    floor = torch.maximum(0.05 * c, (remaining + cover).sum(-1))
    leg_cash = (cash - net_flow).unsqueeze(-1) + flow.cumsum(-1)
    prior_lock = (-previous).clamp_min(0.0) * marg
    suffix = prior_lock.sum(-1, keepdim=True) - prior_lock.cumsum(-1)
    locked = (shorts * marg).cumsum(-1) + suffix
    require(
        ~managed
        | (
            ((leg_cash - locked).amin(-1) >= floor - 1e-6)
            & (locked.amax(-1) <= 0.5 * nav + 1e-6)
            & (nav > 0.9 * c - 1e-6)
        ),
        "unfunded managed fill",
    )
    paid = cost.sum(-1).masked_fill(~alive, 0.0).sum(0)
    del cost, flow, prior_lock, remaining, suffix, locked, leg_cash, cover

    # All eligible minute marks, including the final shortened interval.
    minutes = (duration - 5 * t).clamp_max(5)
    require(~alive | (minutes == p["risk_count"]), "minute count")
    equity = cash[..., None] + qty * (p["risk_mid"] * after.unsqueeze(2)).sum(-1)
    margin = (p["risk_margin"] * shorts.unsqueeze(2)).sum(-1)
    trigger = (equity <= 0.9 * c[:, None]) | (2 * margin > equity) | (margin > cash[..., None])
    j = torch.arange(5, device=device)
    trigger &= (j < minutes[..., None]) & (alive & ~flat)[..., None]
    when = torch.where(trigger, j + 1, 6).amin(-1)
    fired = when <= 5
    require(torch.where(fired, when, 0) == reported, "wrong first risk minute")

    # Liquidate the final live holdings once at either the first minute
    # event or the mandatory deadline. Flat entries have a zero inventory.
    lane = torch.arange(B, device=device)
    last = (alive.sum(0) - 1).clamp_min(0)
    stop = fired[last, lane]
    close = exit_now[last, lane]
    terminal = torch.where(n == 0, 1, torch.where(close, 2, torch.where(stop, 3, 4)))
    elapsed = torch.where(
        n == 0,
        0,
        torch.where(close, 5 * last, torch.where(stop, 5 * last + when[last, lane], duration)),
    )
    residual = torch.where((terminal >= 3)[:, None], after[last, lane], 0.0)
    minute = (when[last, lane] - 1).clamp_max(4)

    def close_quote(field):
        risk_quote = p["risk_" + field][last, lane, minute]
        return torch.where(stop[:, None], risk_quote, p["close_" + field])

    sale = (residual * close_quote("mid")).sum(-1) * mult
    liquidation = _friction(
        residual.abs(), close_quote("half"), close_quote("depth"), qty, tick_l, fee_l
    ).sum(-1)
    expected_cash = cash[-1] + sale - liquidation
    total_cost = opening_cost + paid + liquidation
    require(end[:, :6] == 0, "residual position")
    require(end[:, 8] == terminal, "terminal cause")
    require(end[:, 9] == elapsed, "trading minutes")
    cash_gap = money(end[:, 6], expected_cash, "final cash")
    cost_gap = money(end[:, 7], total_cost, "total friction")
    money(out["cost_bp"].reshape(B), 1e4 * total_cost / c, "exported cost bp")
    net_gap = money(out["net_bp"].reshape(B), 1e4 * (expected_cash - c) / c, "net bp")

    counts = dict(
        decisions=alive.sum(),
        managed_fills=managed.sum(),
        flat=(n == 0).sum(),
        exits=close.sum(),
        risk=stop.sum(),
        scheduled=(terminal == 4).sum(),
    )
    gaps = dict(
        max_opening_gap_cny=initial_gap,
        max_cash_gap_cny=cash_gap,
        max_cost_gap_cny=cost_gap,
        max_net_gap_bp=net_gap,
    )
    values = torch.stack([*tests.values(), *counts.values(), *gaps.values()]).tolist()
    failed = [name for name, ok in zip(tests, values) if not ok]
    if failed:
        raise AssertionError("Ledger: " + ", ".join(failed))
    return dict(
        paths=B,
        passed=True,
        **{k: int(v) for k, v in zip(counts, values[len(tests) :])},
        **dict(zip(gaps, values[-len(gaps) :]))
    )
