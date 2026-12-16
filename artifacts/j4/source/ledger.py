"""Independent cash-account reconstruction from fills and the quoted tape.

No policy, optimizer, Torch P&L routine, or engine function is called here.
Quantities are signed contract lots. Evidence has six holdings after the
delayed fill and a seventh field recording the intervening stop minute (1–5,
zero for none). Rejected proposals cannot be identified from holdings alone.
"""

import numpy as np


def _array(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def _require(condition, description):
    if not np.all(condition):
        where = np.argwhere(~np.asarray(condition))
        raise AssertionError(f"Ledger: {description} at {where[:3].tolist()}")


def _money(actual, expected, name):
    diff = np.abs(actual - expected)
    _require(diff <= 1e-6 + 1e-10 * np.abs(expected), name)
    return float(diff.max(initial=0))


def _friction(change, half, depth, mult, tick, fee):
    size = np.abs(change)
    excess = np.maximum(size - depth, 0.0)
    impact = (2.0 / 3.0) * tick * excess**1.5 / np.sqrt(depth)
    return (size * half + impact) * mult + fee * size


def reconcile(p, initial, evidence, final, net_bp):
    """Check all recorded opening/managed/forced/terminal fills and settlement."""
    start, tape, end, result = map(_array, (initial, evidence, final, net_bp))
    T, B, K = tape.shape
    _require(K == 7 and start.shape == end.shape == (B, 11), "trace dimensions")
    _require(np.isfinite(tape), "nonfinite trace")
    c, mult, tick, fee, side, duration = (
        _array(p[k]).reshape(B) for k in ("capital", "mult", "tick", "fee", "side", "deadline")
    )
    open_q = start[:, :6]
    n = np.abs(open_q[:, 0])
    _require(open_q[:, :2] == (n * side)[:, None], "unpaired initial legs")
    _require((open_q[:, 2:] == 0) & (n[:, None] == np.rint(n[:, None])), "opening quantities")
    _require((start[:, 8] == (n == 0)) & (start[:, 9:] == 0).all(1), "opening state")
    initial_price, half, depth = (_array(p[k][0]) for k in ("mid", "half", "depth"))
    opening_cost = _friction(open_q, half, depth, mult[:, None], tick[:, None], fee[:, None]).sum(1)
    initial_cash = c - np.einsum("bi,bi->b", open_q, initial_price) * mult - opening_cost
    initial_gap = _money(start[:, 6], initial_cash, "opening cash")
    _money(start[:, 7], opening_cost, "opening cost")

    # Determine each lane's active prefix from the executed actions. Compare
    # reported risk times with an independent scan of every live minute below.
    q, reported = tape[:, :, :6], tape[:, :, 6]
    flat = ~(q != 0).any(2)
    cut = (reported != 0) | flat
    alive = np.arange(T)[:, None] * 5 < duration
    alive &= n > 0
    alive[1:] &= ~np.maximum.accumulate(cut[:-1], axis=0)
    _require((reported == 0) | (alive & ~flat), "event on closed lane")
    _require(
        np.all(q == np.rint(q), 2) & (np.abs(q) <= n[:, None]).all(2), "integer position bounds"
    )
    step, lane = np.nonzero(alive)
    after = q[step, lane]
    previous = np.where((step == 0)[:, None], open_q[lane], q[step - 1, lane])
    change = after - previous
    exit_now = flat[step, lane]
    _require((after[:, :2] * side[lane, None] > 0).all(1) | exit_now, "core changed direction")
    _require((np.abs(after[:, :2]) <= np.abs(previous[:, :2])).all(1), "core increase")
    _require(
        (after[:, 4:] >= 0).all(1) & (after[:, 2:4] >= -np.maximum(after[:, :2], 0)).all(1),
        "uncovered auxiliary short",
    )
    qty = mult[lane, None]
    tick_l, fee_l = tick[lane, None], fee[lane, None]
    px, half, dep, marg = (
        _array(p["fill_" + k])[step, lane] for k in ("mid", "half", "depth", "margin")
    )
    cost = _friction(change, half, dep, qty, tick_l, fee_l)
    flow = -px * qty * change - cost
    grid = np.zeros((T, B), dtype=np.float64)
    grid[step, lane] = flow.sum(1)
    filled_cash = initial_cash + grid.cumsum(0)
    at_fill = filled_cash[step, lane]
    managed = (change != 0).any(1) & ~exit_now
    _require(~exit_now | (at_fill >= 0.0), "negative free cash at voluntary exit")

    # Check the path through each intermediate inventory using absolute cash,
    # without calling the engine's incremental buying-power gate.
    nav = at_fill + (px * qty * after).sum(1)
    remaining = _friction(after, half, dep, qty, tick_l, fee_l)
    cover = np.maximum(-after, 0.0) * np.maximum(px * qty - marg, 0.0)
    floor = np.maximum(0.05 * c[lane], (remaining + cover).sum(1))
    leg_cash = at_fill - flow.sum(1)
    inventory = previous.copy()
    for leg in range(6):
        inventory[:, leg] = after[:, leg]
        leg_cash += flow[:, leg]
        locked = (np.maximum(-inventory, 0.0) * marg).sum(1)
        _require(
            ~managed
            | (
                (leg_cash - locked >= floor - 1e-6)
                & (locked <= 0.5 * nav + 1e-6)
                & (nav > 0.9 * c[lane] - 1e-6)
            ),
            "unfunded managed fill",
        )

    # Reconstruct intermediate wealth at minute marks and identify the first
    # eligible risk event. Trading time excludes the lunch break and closures.
    minutes = np.minimum(5, duration[lane] - step * 5)
    _require(minutes == _array(p["risk_count"])[step, lane], "minute count")
    risk_px = _array(p["risk_mid"])[step, lane]
    risk_coll = _array(p["risk_margin"])[step, lane]
    equity = at_fill[:, None] + qty * np.einsum("nki,ni->nk", risk_px, after)
    margin = np.einsum("nki,ni->nk", risk_coll, np.maximum(-after, 0.0))
    trigger = (equity <= 0.9 * c[lane, None]) | (2 * margin > equity) | (margin > at_fill[:, None])
    trigger &= (np.arange(5) < minutes[:, None]) & ~exit_now[:, None]
    fired = trigger.any(1)
    when = np.where(fired, trigger.argmax(1) + 1, 0)
    _require(when == reported[step, lane], "wrong first risk minute")

    # All cash flows except liquidation have already been accumulated. Close
    # the last inventory at its own first risk quote or terminal quote.
    terminal = np.where(n == 0, 1, 4)
    elapsed = np.where(n == 0, 0, duration)
    terminal[lane[exit_now]] = 2
    elapsed[lane[exit_now]] = 5 * step[exit_now]
    stop = lane[fired]
    terminal[stop] = 3
    elapsed[stop] = 5 * step[fired] + when[fired]
    last = np.maximum(alive.sum(0) - 1, 0)
    remaining_q = np.where((terminal >= 3)[:, None], q[last, np.arange(B)], 0.0)

    def close_quotes(name):
        out = _array(p["close_" + name]).copy()
        out[stop] = _array(p["risk_" + name])[step[fired], stop, when[fired] - 1]
        return out

    sale = (remaining_q * close_quotes("mid")).sum(1) * mult
    liquidation = _friction(
        remaining_q,
        close_quotes("half"),
        close_quotes("depth"),
        mult[:, None],
        tick[:, None],
        fee[:, None],
    ).sum(1)
    expected_cash = filled_cash[-1] + sale - liquidation
    total_cost = opening_cost + np.bincount(lane, weights=cost.sum(1), minlength=B) + liquidation
    _require(end[:, :6] == 0, "residual position")
    _require(end[:, 8] == terminal, "terminal cause")
    _require(end[:, 9] == elapsed, "trading minutes")
    cash_gap = _money(end[:, 6], expected_cash, "final cash")
    cost_gap = _money(end[:, 7], total_cost, "total friction")
    expected_net = 1e4 * (expected_cash - c) / c
    net_gap = _money(result.reshape(B), expected_net, "net bp")
    return dict(
        paths=int(B),
        decisions=int(len(lane)),
        managed_fills=int(managed.sum()),
        flat=int((terminal == 1).sum()),
        exits=int(exit_now.sum()),
        risk=int(fired.sum()),
        scheduled=int((terminal == 4).sum()),
        max_opening_gap_cny=initial_gap,
        max_cash_gap_cny=cash_gap,
        max_cost_gap_cny=cost_gap,
        max_net_gap_bp=net_gap,
        passed=True,
    )
