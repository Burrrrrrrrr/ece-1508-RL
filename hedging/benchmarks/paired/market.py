"""Common, two-decision European-option market for the four-controller experiment.

Prices, sizes and signals here are generated, never sampled from historical accounts.
Amounts are CNY. Contract order: core call, core put, call wing, put wing.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr


E0 = 1_000_000.0
MULTIPLIER = 100
CORE_LOTS = 10
MAX_WING = 10
FEE = 1.0
TICK = 0.01
RATE = 0.015
RESERVE = 0.05 * E0
MARGIN_LIMIT = 0.50
STRIKES = np.array([100.0, 100.0, 105.0, 95.0])
CALL = np.array([True, False, True, False])
DAY_LENGTH = 3


@dataclass(frozen=True)
class Snapshot:
    spot: np.ndarray
    iv: np.ndarray
    alert: np.ndarray
    mid: np.ndarray
    delta: np.ndarray
    gamma: np.ndarray
    vega: np.ndarray
    half_spread: np.ndarray
    depth: np.ndarray
    days_remaining: int


@dataclass(frozen=True)
class Paths:
    snapshots: tuple


@dataclass(frozen=True)
class Account:
    cash: np.ndarray
    wings: np.ndarray
    costs: np.ndarray
    traded_lots: np.ndarray
    rejections: np.ndarray


@dataclass(frozen=True)
class Settled:
    net_bp: np.ndarray
    cost_bp: np.ndarray
    cash: np.ndarray
    costs: np.ndarray
    traded_lots: np.ndarray
    rejections: np.ndarray


def quote(spot, iv, alert, days_remaining):
    """Black–Scholes at the visible S and IV. Vega is per 1.0 absolute IV."""
    spot = np.asarray(spot, dtype=float)
    iv = np.asarray(iv, dtype=float)
    alert = np.asarray(alert, dtype=np.int8)
    tau = days_remaining / 365.0
    s, vol = spot[:, None], iv[:, None]
    root_tau = np.sqrt(tau)
    log_moneyness = np.log(s / STRIKES)
    d1 = (log_moneyness + (RATE + 0.5 * vol**2) * tau) / (vol * root_tau)
    d2 = d1 - vol * root_tau
    discounted_strike = STRIKES * np.exp(-RATE * tau)
    mid = np.where(
        CALL, s * ndtr(d1) - discounted_strike * ndtr(d2), discounted_strike * ndtr(-d2) - s * ndtr(-d1)
    )
    mid = np.maximum(0.0, mid)
    delta = np.where(CALL, ndtr(d1), -ndtr(-d1))
    density = np.exp(-0.5 * d1 * d1) / np.sqrt(2.0 * np.pi)
    gamma = density / (s * vol * root_tau)
    vega = s * density * root_tau
    # Wider wings, more expensive visible warning states and thin deep-strike books.
    wing = np.array([0.0, 0.0, 1.0, 1.0])
    half = 0.012 + 0.003 * mid + 0.004 * alert[:, None] + 0.004 * wing
    half = np.minimum(half, 0.45 * mid)
    depth = np.maximum(
        2, np.floor(12 - 3 * alert[:, None] - 3 * wing - 17 * np.abs(log_moneyness))
    ).astype(int)
    return Snapshot(spot, iv, alert, mid, delta, gamma, vega, half, depth, days_remaining)


def generate(n, seed):
    """Generate IID 0/3/6-calendar-day paths with 30/27/24 days remaining.

    First three draws generate a latent initial regime, observed IV and noisy alert.
    Each subsequent block generates the next diffusion, jump occurrence and sign,
    regime transition, next observed IV and next alert. Policies see only Snapshot.
    The same seed produces identical initial paths for any requested prefix length.
    """
    z = np.random.default_rng(seed).standard_normal((n, 15))
    regime = ndtr(z[:, 0]) < 0.30
    spot = np.full(n, 100.0)
    iv = np.clip(0.20 + 0.045 * regime + 0.012 * z[:, 1], 0.12, 0.50)
    alert = ndtr(z[:, 2]) < np.where(regime, 0.62, 0.35)
    states = [quote(spot, iv, alert, 30)]
    for t, i in enumerate((3, 9), 1):
        # Physical spot process with zero conditional expected simple return.
        stdev = (0.19 + 0.15 * regime) * np.sqrt(DAY_LENGTH / 365.0)
        jump_p = 0.035 + 0.105 * regime
        jump_size = 0.035 + 0.035 * regime
        jump = (ndtr(z[:, i + 1]) < jump_p) * np.where(z[:, i + 2] < 0.0, -jump_size, jump_size)
        ret = stdev * z[:, i] - 0.5 * stdev**2 + jump - np.log1p(jump_p * (np.cosh(jump_size) - 1.0))
        spot = spot * np.exp(ret)
        regime = ndtr(z[:, i + 3]) < np.where(regime, 0.58, 0.20)
        iv = np.clip(
            0.65 * iv + 0.35 * (0.20 + 0.075 * regime) + 0.012 * z[:, i + 4] + 0.25 * np.abs(ret),
            0.12,
            0.50,
        )
        alert = ndtr(z[:, i + 5]) < np.where(regime, 0.62, 0.35)
        states.append(quote(spot, iv, alert, 30 - t * DAY_LENGTH))
    return Paths(tuple(states))


def _with_menu(values, quantity):
    return values[:, None, ...] if quantity.ndim == 3 else values


def _friction(q, half_spread, depth):
    volume = np.abs(q)
    excess = np.maximum(volume - depth, 0.0)
    return volume * (half_spread * MULTIPLIER + FEE) + (
        2.0 / 3.0
    ) * TICK * MULTIPLIER * excess * np.sqrt(excess / depth)


def friction_legs(snap, signed, indices=slice(None)):
    """Spread crossing, per-lot fee and cumulative extra impact, separately per leg."""
    return _friction(
        signed,
        _with_menu(snap.half_spread[:, indices], signed),
        _with_menu(snap.depth[:, indices], signed),
    )


def _changes(current, target):
    target = np.asarray(target)
    current = np.asarray(current)
    return target - (current[:, None, :] if target.ndim == 3 and current.ndim == 2 else current)


def preview_cost(snapshot, current, target):
    trade = _changes(current, target)
    return friction_legs(snapshot, trade, slice(2, None)).sum(axis=-1)


def preview_cashflow(snapshot, current, target):
    """Signed CNY cash flow for these wing changes, net of transaction friction."""
    trade = _changes(current, target)
    return (
        -trade * MULTIPLIER * _with_menu(snapshot.mid[:, 2:], trade)
        - friction_legs(snapshot, trade, slice(2, None))
    ).sum(axis=-1)


def core_margin(snapshot):
    """Illustrative short-option margin, per core leg, with no wing offsets."""
    s = snapshot.spot
    excess_call = np.maximum(100.0 - s, 0.0)
    excess_put = np.maximum(s - 100.0, 0.0)
    call = snapshot.mid[:, 0] + np.maximum(0.12 * s - excess_call, 0.07 * s)
    put = np.minimum(100.0, snapshot.mid[:, 1] + np.maximum(0.12 * s - excess_put, 7.0))
    return (call + put) * CORE_LOTS * MULTIPLIER


def nav(account, snapshot):
    return account.cash + MULTIPLIER * (
        (account.wings * snapshot.mid[:, 2:]).sum(axis=1) - CORE_LOTS * snapshot.mid[:, :2].sum(axis=1)
    )


def open_account(snapshot):
    n = len(snapshot.spot)
    trades = np.full((n, 2), -CORE_LOTS, dtype=int)
    fee = friction_legs(snapshot, trades, slice(0, 2)).sum(axis=1)
    cash = E0 + CORE_LOTS * MULTIPLIER * snapshot.mid[:, :2].sum(axis=1) - fee
    account = Account(
        cash, np.zeros((n, 2), dtype=int), fee, np.full(n, 2 * CORE_LOTS), np.zeros(n, dtype=int)
    )
    margin = core_margin(snapshot)
    if np.any((cash - margin < RESERVE) | (margin > MARGIN_LIMIT * nav(account, snapshot))):
        raise ValueError("Common core inventory exceeds the opening funding envelope.")
    return account


def _review(account, snapshot, target):
    target = np.asarray(target)
    if target.ndim not in (2, 3) or target.shape[0] != len(account.cash) or target.shape[-1] != 2:
        raise ValueError("Target wings must be (n,2) or (n,k,2).")
    finite = np.isfinite(target)
    sane = np.where(finite, target, 0.0)
    legal = (finite & (sane == np.rint(sane)) & (sane >= 0) & (sane <= MAX_WING)).all(axis=-1)
    trade = _changes(account.wings, sane)
    fees = friction_legs(snapshot, trade, slice(2, None))
    cash_leg = -trade * MULTIPLIER * _with_menu(snapshot.mid[:, 2:], trade) - fees
    margin = core_margin(snapshot)
    free = _with_menu(account.cash - margin, trade)
    equity = _with_menu(nav(account, snapshot), trade)
    required_equity = _with_menu(margin / MARGIN_LIMIT, trade)
    ok = legal.copy()
    # Deterministic order: sell call, sell put, buy call, buy put. Reassess
    # usable cash and reserve after each actual leg, including sale expenses.
    for selling in (True, False):
        for leg in (0, 1):
            active = trade[..., leg] < 0 if selling else trade[..., leg] > 0
            free = free + np.where(active, cash_leg[..., leg], 0.0)
            equity = equity - np.where(active, fees[..., leg], 0.0)
            ok = ok & (~active | ((free >= RESERVE) & (equity >= required_equity)))
    ok = ok | (legal & np.all(trade == 0, axis=-1))
    return ok, cash_leg.sum(axis=-1), fees.sum(axis=-1), np.abs(trade).sum(axis=-1)


def feasible(account, snapshot, targets):
    return _review(account, snapshot, targets)[0]


def rebalance(account, snapshot, target_wings):
    """Execute a legal complete target or retain the previous wings on rejection."""
    target = np.asarray(target_wings)
    if target.ndim != 2:
        raise ValueError("Execution accepts one target per path.")
    ok, flow, fees, lots = _review(account, snapshot, target)
    return Account(
        account.cash + np.where(ok, flow, 0.0),
        np.where(ok[:, None], target, account.wings).astype(int),
        account.costs + np.where(ok, fees, 0.0),
        account.traded_lots + np.where(ok, lots, 0.0).astype(int),
        account.rejections + (~ok),
    )


def settle(account, snapshot):
    """Liquidate all four option legs at t2 and mark terminal wealth in cash."""
    n = len(account.cash)
    trade = np.column_stack((np.full((n, 2), CORE_LOTS), -account.wings))
    fees = friction_legs(snapshot, trade).sum(axis=1)
    costs = account.costs + fees
    cash = nav(account, snapshot) - fees
    if np.any(cash < 0):
        raise ValueError("Account insolvent on compulsory close. No external cash is available.")
    return Settled(
        (cash / E0 - 1.0) * 1e4,
        costs / E0 * 1e4,
        cash,
        costs,
        account.traded_lots + np.abs(trade).sum(axis=1),
        account.rejections,
    )
