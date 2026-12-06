"""Gaussian and masked categorical policy heads used on paired paths."""

from pathlib import Path
import numpy as np
from . import market
from .sizing import joint, menu, NCAND, FACTOR

NSTATE = 11


def state(s, account, step):
    spot_move = np.clip(np.log(s.spot / 100.0) / 0.06, -3.0, 3.0)
    iv = np.clip((s.iv - 0.22) / 0.07, -3.0, 3.0)
    alert = s.alert.astype(float)
    x = np.column_stack(
        (
            np.ones(len(iv)),
            np.full(len(iv), step),
            iv,
            alert,
            spot_move,
            np.abs(spot_move),
            s.delta[:, :2].sum(1),
            account.wings / FACTOR,
            iv * alert,
            np.clip((market.nav(account, s) - market.E0) / 3000.0, -4.0, 4.0),
        )
    )
    if x.shape[1] != NSTATE:
        raise ValueError("Unexpected observation dimension")
    return x


def categorical(obs, preview, mask, w, extra):
    scores = np.where(mask, obs @ w + preview @ extra, -np.inf)
    p = np.exp(scores - scores.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


class Policy:
    def __init__(self, name):
        self.name = name
        width = 2 if name == "J" else NCAND
        self.w = np.zeros((NSTATE, width))
        self.extra = np.full(2, np.log(0.85)) if name == "J" else np.zeros(5)
        self.v = np.zeros(NSTATE)

    def act(self, s, account, step, rng=None):
        x = state(s, account, step)
        row = np.arange(len(x))
        if self.name == "J":
            mean = x @ self.w
            sd = np.exp(self.extra)
            a = mean if rng is None else mean + sd * rng.normal(size=mean.shape)
            target = joint(s, account, a)
            logp = (-0.5 * ((a - mean) / sd) ** 2 - self.extra - 0.5 * np.log(2 * np.pi)).sum(1)
            return target, dict(x=x, a=a, logp=logp)
        targets, mask, preview = menu(s, account)
        p = categorical(x, preview, mask, self.w, self.extra)
        if rng is None:
            a = p.argmax(1)
        else:
            cumul = p.cumsum(1)
            cumul[:, -1] = 1.0
            a = (cumul <= rng.random(len(x))[:, None]).sum(1)
        if not np.all(mask[row, a]):
            raise ValueError("Ineligible structure sampled")
        return targets[row, a], dict(x=x, a=a, logp=np.log(p[row, a]), mask=mask, preview=preview)

    def targets(self, snapshot, account, step):
        return self.act(snapshot, account, step)[0]


def load_policy(name, seed=11, checkpoint=None):
    k = name.upper()
    if k not in {"J", "H"}:
        raise ValueError("Only J and H are trained")
    p = Policy(k)
    path = (
        Path(checkpoint)
        if checkpoint is not None
        else Path(__file__).with_name(f"learned_seed{seed}.npz")
    )
    with np.load(path, allow_pickle=False) as archive:
        p.w, p.extra, p.v = (archive[k + "_" + field].copy() for field in ("w", "extra", "v"))
    return p
