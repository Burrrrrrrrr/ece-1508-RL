"""Continuous two-wing sizing for J and integer candidate menus for H."""

import numpy as np
from scipy.special import expit
from . import market

MONEY_SCALE = 2000.0
L2 = 0.01
NCAND = 11
FACTOR = market.MAX_WING


def risk_inputs(s):
    d = s.delta[:, 2:]
    gamma = s.gamma[:, 2:]
    g = gamma / np.maximum(gamma.sum(1, keepdims=True), 1.0e-15)
    core_delta = -s.delta[:, :2].sum(1)
    return d, g, core_delta


def bounded_joint(d, g, b, current, lin):
    """Global minimizer of box-constrained SPD tracking + weighted L1 turnover.

    At an optimum each coordinate is a boundary (0,current,1), or lies in
    an open linear-cost region. Evaluate all four smooth interiors and the
    six lines where a coordinate is fixed. One-dimensional line restrictions
    have closed-form soft-threshold minimizers.
    """
    n = len(d)
    diag = d * d + g * g + L2
    cross = d[:, 0] * d[:, 1] + g[:, 0] * g[:, 1]
    h = d * b[:, 0, None] + g * b[:, 1, None]
    determinant = diag.prod(1) - cross**2
    vectors = []
    valid = []
    for c in range(2):
        j = 1 - c
        for fixed in (np.zeros(n), current[:, c], np.ones(n)):
            center = (h[:, j] - cross * fixed) / diag[:, j] - current[:, j]
            free = np.clip(
                current[:, j]
                + np.sign(center) * np.maximum(np.abs(center) - lin[:, j] / diag[:, j], 0.0),
                0.0,
                1.0,
            )
            vector = np.empty((n, 2))
            vector[:, c], vector[:, j] = fixed, free
            vectors.append(vector)
            valid.append(np.ones(n, dtype=bool))
    for a in (-1.0, 1.0):
        for z in (-1.0, 1.0):
            signs = np.array([a, z])
            hq = h - lin * signs
            vector = np.column_stack(
                (
                    (hq[:, 0] * diag[:, 1] - cross * hq[:, 1]) / determinant,
                    (hq[:, 1] * diag[:, 0] - cross * hq[:, 0]) / determinant,
                )
            )
            vectors.append(vector)
            valid.append(((vector >= 0) & (vector <= 1) & ((vector - current) * signs >= 0)).all(1))
    qs = np.stack(vectors, axis=1)
    objective = tracking(qs, d, g, b) + (lin[:, None, :] * np.abs(qs - current[:, None, :])).sum(2)
    obj = np.where(np.stack(valid, axis=1), objective, np.inf)
    return qs[np.arange(n), obj.argmin(1)]


def tracking(q, d, g, b):
    r0 = (d[:, None, :] * q).sum(2) - b[:, 0, None]
    r1 = (g[:, None, :] * q).sum(2) - b[:, 1, None]
    return 0.5 * (r0 * r0 + r1 * r1 + L2 * (q * q).sum(2))


def joint(s, account, latent):
    d, g, core = risk_inputs(s)
    b = np.column_stack((np.tanh(latent[:, 0]) - core, expit(latent[:, 1])))
    cur = account.wings
    lin = (market.MULTIPLIER * s.half_spread[:, 2:] + market.FEE) * FACTOR / MONEY_SCALE
    continuous = FACTOR * bounded_joint(d, g, b, cur / FACTOR, lin)
    lo, hi = np.floor(continuous).astype(int), np.ceil(continuous).astype(int)
    candidates = np.stack(
        (cur, lo, np.column_stack((lo[:, 0], hi[:, 1])), np.column_stack((hi[:, 0], lo[:, 1])), hi),
        axis=1,
    )
    objective = (
        tracking(candidates / FACTOR, d, g, b) + market.preview_cost(s, cur, candidates) / MONEY_SCALE
    )
    feasible = market.feasible(account, s, candidates)
    return candidates[np.arange(len(cur)), np.where(feasible, objective, np.inf).argmin(1)]


def menu(s, account):
    """Size each call/put/paired template at three tracking budgets; audit first."""
    cur = account.wings
    n = len(cur)
    shape = np.array([[1, 0], [0, 1], [1, 1]])
    lots = np.arange(FACTOR + 1)
    grid = (shape[:, None, :] * lots[None, :, None]).reshape(-1, 2)
    possible = np.broadcast_to(grid, (n, len(grid), 2))
    costs = market.preview_cost(s, cur, possible).reshape(n, 3, -1)
    eligible = market.feasible(account, s, possible).reshape(n, 3, -1)
    targets = [cur, np.zeros_like(cur)]
    masks = [np.ones(n, dtype=bool), eligible[:, 0, 0]]
    for j in range(3):
        for upper in (3, 7, 10):
            objective = 4 * ((lots - upper) / FACTOR) ** 2 + costs[:, j, :] / MONEY_SCALE
            ok = eligible[:, j, :] & (lots <= upper)
            q = np.where(ok, objective, np.inf).argmin(1)
            targets.append(q[:, None] * shape[j])
            masks.append(ok.any(1))
    targets = np.stack(targets, axis=1)
    mask = np.stack(masks, axis=1)
    for j in range(1, NCAND):
        duplicate = (targets[:, :j, :] == targets[:, j, None, :]).all(2)
        mask[:, j] &= ~(duplicate & mask[:, :j]).any(1)
    d, g, core = risk_inputs(s)
    q = targets / FACTOR
    costs = market.preview_cost(s, cur, targets)
    postdelta = core[:, None] + (q * d[:, None, :]).sum(2)
    preview = np.concatenate(
        (
            q,
            (costs / 100.0)[:, :, None],
            np.abs(postdelta)[:, :, None],
            (q * g[:, None, :]).sum(2)[:, :, None],
        ),
        axis=2,
    )
    return targets, mask, preview
