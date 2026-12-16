"""J controls from parameterised Double DQN, with scalar or 32-quantile Q values.

Order of branches is CONTINUE, EXIT. The same critic receives (s, u) for
continuation and (s, 0) for closing. The six controls never affect exit value.
"""

from copy import deepcopy
from math import exp

import torch
from torch.nn import functional as F

import learning


class MP(learning.Agent):
    def __init__(
        self, obs_dim, device, seed, *, quantile=False, actor_lr=3e-4,
        clip=1.0, total_batches=512
    ):
        super().__init__("j", obs_dim, 7, device, seed, actor_lr=actor_lr,
                         clip=clip, total_batches=total_batches)
        self.on_policy = False
        del self.value
        self.width = learning.QUANTILES if quantile else 1
        self.tau = (torch.arange(self.width, device=self.device) + 0.5) / self.width
        self.actor = learning.network(obs_dim, 6, None).to(self.device)
        self.q = learning.network(
            obs_dim + 6, 2 * self.width, "qr" if quantile else "q"
        ).to(self.device)
        self.target = deepcopy(self.q).requires_grad_(False)
        self.replay = learning.Replay(self.device, capacity=learning.REPLAY_SIZE)
        self.opts = {
            key: torch.optim.Adam(model.parameters(), lr=lr, fused=self.device.type == "cuda")
            for key, model, lr in (("actor", self.actor, actor_lr), ("q", self.q, 1e-3))
        }

    def _config(self):
        return dict(super()._config(), variant="j_mp_double", quantiles=self.width)

    def _passes(self, obs, u):
        # Both passes in one batched forward, retaining just the matching heads.
        pairs = torch.cat((torch.cat((obs, u), -1), torch.cat((obs, torch.zeros_like(u)), -1)))
        cont, close = self.q(pairs).chunk(2)
        return cont[:, :self.width], close[:, self.width:]

    def _greedy_exit(self, obs, u):
        keep, close = self._passes(obs, u)
        return close.mean(-1, keepdim=True) > keep.mean(-1, keepdim=True)

    def _chosen(self, model, obs, close, u):
        # A sampled branch needs only its own pass, including for the target.
        values = model(torch.cat((obs, torch.where(close, 0.0, u)), -1))
        return torch.where(close, values[:, self.width:], values[:, :self.width])

    @torch.no_grad()
    def act(self, obs, mask, stochastic=True):
        raw = self.actor(obs)
        u = raw.tanh()
        close = self._greedy_exit(obs, u)
        if stochastic:
            # V3 epsilon schedule. A 50/50 exploratory close would truncate
            # long paths. V3 explores EXIT with 1% conditional probability.
            explore = torch.rand_like(raw[:, :1]) < self.epsilon
            close = torch.where(explore, torch.rand_like(raw[:, :1]) < 0.01, close)
            noisy = (raw + exp(-1.0) * torch.randn_like(raw)).tanh()
            u = torch.where(explore, noisy, u)
        return torch.cat((close.float(), torch.where(close, 0.0, u)), -1)

    @torch.no_grad()
    def _entropy(self, obs, mask, action):
        """Entropy in nats of the exit decision only. Controls have a point mass."""
        best = self._greedy_exit(obs, self.actor(obs).tanh()).float()
        p = (1 - self.epsilon) * best + self.epsilon * 0.01
        return -(torch.xlogy(p, p) + torch.xlogy(1 - p, 1 - p)).mean()

    def update(self, *args, **kwargs):
        eps = self.epsilon.item()
        result = super().update(*args, **kwargs)
        result["epsilon_used"] = eps
        return result

    @torch.no_grad()
    def _target(self, nx, nm, done, reward):
        # Online selection of the complete action, lagged valuation of exactly
        # that action. Bootstrap only at real successor decisions.
        u = self.actor(nx).tanh()
        close = self._greedy_exit(nx, u)
        future = self._chosen(self.target, nx, close, u)
        return torch.where(done[:, None], reward[:, None], future)

    def _critic_loss(self, pred, y):
        if self.width == 1:
            return 0.5 * F.mse_loss(pred, y)
        # Quantiles model the same paired reward as the other agents. Decisions
        # use the arithmetic mean. No additional tail penalty enters this loss.
        delta = y[:, None, :] - pred[:, :, None]
        huber = torch.where(delta.abs() <= 1, 0.5 * delta.square(), delta.abs() - 0.5)
        return ((self.tau[None, :, None] - (delta < 0).float()).abs() * huber).mean()

    def _td_update(self, zeta):
        steps, size = learning.TD_STEPS, learning.TD_BATCH
        r = self.replay
        indices = torch.randint(r.size, (steps * size,), device=self.device)
        draws = {
            key: r.data[key].index_select(0, indices).split(size)
            for key in ("x", "a", "nx", "terminal", "net", "hold")
        }
        totals = zeta.new_zeros(len(learning.STAT_KEYS), dtype=torch.float32)
        pi, qopt = self.opts["actor"], self.opts["q"]
        for i in range(steps):
            x, a = draws["x"][i], draws["a"][i]
            reward = learning.paired_reward(draws["net"][i], draws["hold"][i], zeta)
            y = self._target(draws["nx"][i], None, draws["terminal"][i], reward)
            qopt.zero_grad(set_to_none=True)
            pred = self._chosen(self.q, x, a[:, :1] > 0.5, a[:, 1:])
            qloss = self._critic_loss(pred, y)
            qloss.backward()
            critic = learning._step(qopt, self.q, self.clip)
            with torch.no_grad():
                for dst, src in zip(self.target.parameters(), self.q.parameters()):
                    dst.lerp_(src, 0.04)

            pi.zero_grad(set_to_none=True)
            u = self.actor(x).tanh()
            loss = -self.q(torch.cat((x, u), -1))[:, :self.width].mean()
            # Differentiate the continuation head through u, holding Q fixed.
            loss.backward(inputs=tuple(self.actor.parameters()))
            policy = learning._step(pi, self.actor, self.clip)
            totals[:8] += torch.stack((
                policy[0], loss.detach(), qloss.detach(), critic[0],
                policy[1], critic[1], policy[2], critic[2]
            ))
        return totals / steps
