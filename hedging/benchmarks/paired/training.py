"""Matched training budgets, terminal Monte Carlo targets and PPO updates."""

import csv
from pathlib import Path
import numpy as np
from . import market
from .policy import Policy, categorical

N_BATCH, BATCH, EPOCHS = 128, 128, 4


class Adam:
    def __init__(self, params, lr):
        self.params = params
        self.lr = lr
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.k = 0

    def ascend(self, grads):
        self.k += 1
        norm = np.sqrt(sum(float(np.sum(d * d)) for d in grads))
        if not np.isfinite(norm):
            raise ValueError("Nonfinite PPO gradient")
        for i, grad in enumerate(grads):
            g = grad / max(1.0, norm)
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            m = self.m[i] / (1.0 - 0.9**self.k)
            v = self.v[i] / (1.0 - 0.999**self.k)
            self.params[i] += self.lr * m / (np.sqrt(v) + 1.0e-8)
        return norm


def learn(policy, cache, ret, actor_opt, critic_opt):
    x, a = cache["x"], cache["a"]
    # Freeze old values/advantage for all four likelihood-ratio updates.
    adv = ret - x @ policy.v
    adv = (adv - adv.mean()) / max(float(adv.std()), 1.0e-8)
    row = np.arange(len(x))
    for _ in range(EPOCHS):
        if policy.name == "J":
            delta = a - x @ policy.w
            sd = np.exp(policy.extra)
            standardized = delta / sd
            logp = (-0.5 * standardized**2 - policy.extra - 0.5 * np.log(2 * np.pi)).sum(1)
        else:
            p = categorical(x, cache["preview"], cache["mask"], policy.w, policy.extra)
            logp = np.log(np.maximum(p[row, a], 1.0e-300))
        ratio = np.exp(np.clip(logp - cache["logp"], -30, 30))
        active = ~(((adv > 0) & (ratio > 1.2)) | ((adv < 0) & (ratio < 0.8)))
        coef = (ratio * adv * active)[:, None] / len(x)
        if policy.name == "J":
            grads = [x.T @ (coef * delta / (sd**2)), (coef * (standardized**2 - 1.0)).sum(0)]
        else:
            diff = -p
            diff[row, a] += 1.0
            grad = coef * diff
            grads = [x.T @ grad, (grad[:, :, None] * cache["preview"]).sum((0, 1))]
        norm = actor_opt.ascend(grads)
        if policy.name == "J":
            np.clip(policy.extra, -1.8, 0.6, out=policy.extra)
        critic_opt.ascend([x.T @ (ret - x @ policy.v) / len(x)])
    return norm


def train(output, seed=11):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    train_rng = np.random.default_rng(np.random.SeedSequence([seed, 910445]))
    policies = {k: Policy(k) for k in ("J", "H")}
    stream_ids = {"J": 1, "H": 2}
    sampling = {k: np.random.default_rng([seed, 350385, stream_ids[k]]) for k in policies}
    actor = {k: Adam([p.w, p.extra], 0.015) for k, p in policies.items()}
    critic = {k: Adam([p.v], 0.025) for k, p in policies.items()}
    burn = market.generate(1024, int(train_rng.integers(2**32)))
    pilot = market.settle(market.open_account(burn.snapshots[0]), burn.snapshots[2]).net_bp
    zetas = {k: float(np.quantile(-pilot, 0.95)) for k in policies}
    logs = []
    for batch in range(N_BATCH):
        path_seed = int(train_rng.integers(2**32))
        if path_seed == 20261202:
            raise ValueError("Evaluation seed drawn for training")
        s0, s1, s2 = market.generate(BATCH, path_seed).snapshots
        initial = market.open_account(s0)
        ref = market.settle(initial, s2).net_bp
        for key, policy in policies.items():
            acct = initial
            records = []
            for step, s in enumerate((s0, s1)):
                q, rec = policy.act(s, acct, step, sampling[key])
                acct = market.rebalance(acct, s, q)
                records.append(rec)
            if np.any(acct.rejections):
                raise ValueError("An optimizer-approved target was rejected")
            r = market.settle(acct, s2).net_bp
            z = zetas[key]

            def utility(v):
                return v - z - 20.0 * np.maximum(-v - z, 0.0)

            # Common, action-independent path baseline only enters training targets.
            ret = np.tile((utility(r) - utility(ref)) / 100.0, 2)
            cache = {k: np.concatenate([rec[k] for rec in records]) for k in records[0]}
            grad = learn(policy, cache, ret, actor[key], critic[key])
            zetas[key] = 0.9 * z + 0.1 * float(np.quantile(-r, 0.95))
            logs.append(
                (
                    key,
                    batch + 1,
                    path_seed,
                    float(np.mean(r)),
                    float(np.mean(r - ref)),
                    z,
                    zetas[key],
                    grad,
                    float(np.linalg.norm(policy.w)),
                )
            )
    weights = {}
    for k, p in policies.items():
        weights.update({k + "_w": p.w, k + "_extra": p.extra, k + "_v": p.v, k + "_zeta": zetas[k]})
    np.savez(output / f"learned_seed{seed}.npz", **weights)
    with (output / f"learner_updates_seed{seed}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "method",
                "batch",
                "market_seed",
                "stochastic_mean_net_bp",
                "paired_mean_vs_hold_bp",
                "old_zeta_bp",
                "new_zeta_bp",
                "actor_grad_norm_last_epoch",
                "actor_weight_norm",
            ]
        )
        writer.writerows(logs)
    return policies
