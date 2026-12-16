"""Hybrid SAC for J. A policy selects exit or six conditional hedge controls."""

from copy import deepcopy
from math import log, pi

import torch
from torch import nn
from torch.nn import functional as F

import learning


class SAC(learning.Agent):
    """Integrate the two branches exactly. Sample only the continuation density."""

    alpha_d = 0.04
    alpha_c = 0.04 / 6

    def __init__(self, obs_dim, device, seed, *, actor_lr=3e-4, clip=1.0, total_batches=512):
        super().__init__(
            "j", obs_dim, 7, device, seed, actor_lr=actor_lr, clip=clip,
            total_batches=total_batches,
        )
        del self.value, self.opts["value"]
        self.on_policy = False
        self.q = nn.ModuleList(learning.network(obs_dim + 7, 1, "v") for _ in range(2)).to(device)
        self.target = deepcopy(self.q).requires_grad_(False)
        self.opts["q"] = torch.optim.Adam(
            self.q.parameters(), lr=1e-3, fused=self.device.type == "cuda"
        )
        self.replay = learning.Replay(self.device, capacity=learning.REPLAY_SIZE)

    def _config(self):
        return dict(super()._config(), variant="hybrid_sac", alpha_d=self.alpha_d,
                    alpha_c=self.alpha_c)

    @staticmethod
    def _critic_input(x, a):
        # Exit has a single action value, independent of all six unused controls.
        exit_flag = a[:, :1]
        u = torch.where(exit_flag > 0.5, 0.0, a[:, 1:])
        return torch.cat((x, exit_flag, u), dim=-1)

    def _soft_value(self, x, critics):
        logit, mu, log_sd = learning.hybrid_params(self.actor(x))
        noise = torch.randn_like(mu)
        z = mu + log_sd.exp() * noise
        log_base = -0.5 * (noise.square() + log(2 * pi)) - log_sd
        # Stable log(1 - tanh(z)^2), including saturated samples.
        log_jac = 2 * (log(2.0) - z - F.softplus(-2 * z))
        log_density = (log_base - log_jac).sum(-1)
        flag = torch.ones_like(logit[:, None])
        close = torch.cat((x, flag, torch.zeros_like(mu)), 1)
        cont = torch.cat((x, torch.zeros_like(flag), z.tanh()), 1)
        both = torch.cat((close, cont), 0)
        q_exit, q_cont = torch.minimum(critics[0](both), critics[1](both)).squeeze(-1).chunk(2)
        exit_value = q_exit + self.alpha_d * F.softplus(-logit)
        cont_value = q_cont + self.alpha_d * F.softplus(logit) - self.alpha_c * log_density
        return logit.sigmoid() * exit_value + (-logit).sigmoid() * cont_value

    @torch.no_grad()
    def _target(self, nx, nm, done, reward):
        future = self._soft_value(nx, self.target)
        return torch.where(done, reward, future)[:, None]

    def _td_update(self, zeta):
        steps, batch = learning.TD_STEPS, learning.TD_BATCH
        r = self.replay
        indices = torch.randint(r.size, (steps * batch,), device=self.device)
        draws = {
            k: r.data[k].index_select(0, indices).split(batch)
            for k in ("x", "nx", "a", "terminal", "net", "hold")
        }
        totals = zeta.new_zeros(len(learning.STAT_KEYS), dtype=torch.float32)
        opt_q, opt_pi = self.opts["q"], self.opts["actor"]
        policy_params = tuple(self.actor.parameters())
        for i in range(steps):
            s = {k: v[i] for k, v in draws.items()}
            reward = learning.paired_reward(s["net"], s["hold"], zeta)
            y = self._target(s["nx"], None, s["terminal"], reward)
            xa = self._critic_input(s["x"], s["a"])
            opt_q.zero_grad(set_to_none=True)
            qloss = sum(0.5 * F.mse_loss(q(xa), y) for q in self.q)
            qloss.backward()
            critic = learning._step(opt_q, self.q, self.clip)
            with torch.no_grad():
                for dst, src in zip(self.target.parameters(), self.q.parameters()):
                    dst.lerp_(src, 0.04)

            opt_pi.zero_grad(set_to_none=True)
            loss = -self._soft_value(s["x"], self.q).mean()
            # Differentiate Q with respect to controls while holding its weights fixed.
            loss.backward(inputs=policy_params)
            policy = learning._step(opt_pi, self.actor, self.clip)
            totals[:8] += torch.stack((
                policy[0], loss.detach(), qloss.detach(), critic[0],
                policy[1], critic[1], policy[2], critic[2],
            ))
        return totals / steps
