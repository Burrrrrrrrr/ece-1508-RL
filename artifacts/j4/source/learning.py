"""Torch learners for complete, irregular length episodes. Returns and zeta are in bp.

Axis order is [decision clock, account, feature]. Only discretionary decisions
contribute gradients. A chosen exit remains a decision. Forced cleanup and padded
steps are omitted. HOLD is only a training control variate, never an input.
"""

from copy import deepcopy
from math import isfinite, log, pi
import torch
from torch import nn
from torch.nn import functional as F

KEYS = ("j", "mc", "h", "ddqn", "sac", "qr")
ON_POLICY = ("j", "mc", "h")
QUANTILES = 32
TEMPERATURE = 0.04
PG_CHUNK = 65536
REPLAY_SIZE = 524288
TD_STEPS = 16
TD_BATCH = 4096
STAT_KEYS = (
    "grad_norm",
    "loss",
    "critic_loss",
    "critic_grad_norm",
    "step_l2",
    "critic_step_l2",
    "grad_clip_fraction",
    "critic_grad_clip_fraction",
    "approx_kl",
    "clip_fraction",
)
CONTROL_KEYS = tuple(f"u{i}_{stat}" for i in range(1, 7) for stat in ("mean", "std", "sat"))


def paired_reward(net_bp, hold_bp, zeta):
    # U(x) = x - zeta - (1-.95)^(-1) * relu(-x-zeta).
    # The common -zeta term cancels on matched paths.
    tail = F.relu(-net_bp - zeta) - F.relu(-hold_bp - zeta)
    return ((net_bp - hold_bp - 20.0 * tail) / 100.0).float()


def network(dim, out, prior):
    model = nn.Sequential(
        nn.Linear(dim, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, out)
    )
    with torch.no_grad():
        layer = model[-1]
        layer.weight.mul_(0.02)
        layer.bias.zero_()
        if prior == "j":
            layer.bias[0] = log(0.0025 / 0.9975)
            layer.bias[7:] = -1.0
        elif prior == "h":
            # Initial mass for HOLD, EXIT, remaining actions if all legal.
            layer.bias[0] = log(0.75 * (out - 2) / 0.2475)
            layer.bias[1] = log(0.0025 * (out - 2) / 0.2475)
        elif prior in ("q", "qr"):
            w = QUANTILES if prior == "qr" else 1
            layer.bias[:w] = 0.01
            layer.bias[w : 2 * w] = -0.01
    return model


def hybrid_params(out):
    return out[:, 0], 2 * (out[:, 1:7] / 2).tanh(), out[:, 7:].clamp(-3.0, 0.2)


def hybrid_logp(out, action, hedge_only=False):
    exit_logit, mu, log_sd = hybrid_params(out)
    close = action[:, 0] > 0.5
    u = action[:, 1:].clamp(-0.99999988, 0.99999988)
    standardized = (u.atanh() - mu) * (-log_sd).exp()
    log_density = -0.5 * (standardized.square() + log(2 * pi)) - log_sd - torch.log1p(-u.square())
    if hedge_only:
        return log_density.sum(-1).masked_fill(close, -torch.inf)
    branch = -F.softplus(torch.where(close, -exit_logit, exit_logit))
    return branch + torch.where(close, 0.0, log_density.sum(-1))


def masked(scores, mask):
    return scores.masked_fill(~mask, -1e9)


def logits_logp(logits, mask, action):
    return masked(logits, mask).log_softmax(-1).gather(1, action[:, None]).squeeze(1)


def sample_logits(logits):
    # Gumbel-max avoids data-dependent allocations and device synchronization.
    return (logits - torch.empty_like(logits).exponential_().log()).argmax(-1)


class Replay:
    """Uniform transition replay. Preserve raw paired terminal returns across zeta updates."""

    def __init__(self, device, capacity=REPLAY_SIZE):
        self.data = {}
        self.size = self.head = 0
        self.device = device
        self.capacity = capacity

    def add(self, x, mask, action, lane, net, hold):
        # Rows were gathered in (account, time) order. The next *discretionary*
        # decision in a lane may be several 5-minute clocks away. gamma=1.
        terminal = torch.cat((lane[1:] != lane[:-1], torch.ones_like(lane[:1], dtype=torch.bool)))
        n = len(lane)
        if n > self.capacity:
            raise ValueError("Increase replay capacity to hold the complete incoming batch")
        rows = (torch.arange(n, device=self.device) + self.head) % self.capacity
        for k, value in (
            ("x", x),
            ("mask", mask),
            ("a", action),
            ("nx", x.roll(-1, 0)),
            ("nm", mask.roll(-1, 0)),
            ("terminal", terminal),
            ("net", net[lane]),
            ("hold", hold[lane]),
        ):
            if k not in self.data:
                self.data[k] = value.new_empty((self.capacity, *value.shape[1:]))
            self.data[k].index_copy_(0, rows, value)
        self.size = min(self.size + n, self.capacity)
        self.head = (self.head + n) % self.capacity

    def dump(self):
        # Nonterminal successors are the next physical row, even at wraparound.
        # Preserve terminal placeholders too for exact checkpoint comparisons.
        data = {
            k: v[: self.size].to("cpu", copy=True)
            for k, v in self.data.items()
            if k not in ("nx", "nm")
        }
        ends = {}
        if self.size:
            terminal = self.data["terminal"][: self.size].nonzero().flatten()
            ends = {k: self.data[k].index_select(0, terminal).cpu() for k in ("nx", "nm")}
        return dict(head=self.head, size=self.size, capacity=self.capacity, data=data, ends=ends)

    def restore(self, state):
        if state.get("capacity", self.capacity) != self.capacity:
            raise ValueError("Replay capacity mismatch")
        self.head, self.size = state["head"], state["size"]
        self.data = {}
        for k, v in state["data"].items():
            buffer = v.new_empty((self.capacity, *v.shape[1:]), device=self.device)
            buffer[: self.size].copy_(v)
            self.data[k] = buffer
        if state.get("ends"):
            terminal = self.data["terminal"][: self.size].nonzero().flatten()
            for k, src in (("nx", "x"), ("nm", "mask")):
                buf = self.data[k] = torch.empty_like(self.data[src])
                buf[: self.size].copy_(self.data[src][: self.size].roll(-1, 0))
                buf.index_copy_(0, terminal, state["ends"][k].to(self.device))


def optimize(opt, modules, clip=1.0):
    params = [p for model in modules for p in model.parameters()]
    norm = nn.utils.clip_grad_norm_(params, clip)
    opt.step()
    return norm


@torch.no_grad()
def _step(opt, model, clip):
    # L2 of the actual Adam step, distinct from the gradient before clipping.
    before = nn.utils.parameters_to_vector(model.parameters())
    norm = optimize(opt, [model], clip)
    change = (nn.utils.parameters_to_vector(model.parameters()) - before).norm()
    return torch.stack((norm, change, (norm > clip).float()))


class Agent(nn.Module):
    """One trainable policy. Inference performs no device-to-host transfers."""

    def __init__(
        self,
        key,
        obs_dim,
        nact,
        device,
        seed,
        *,
        actor_lr=3e-4,
        clip=1.0,
        hedge_only=False,
        total_batches=512,
    ):
        super().__init__()
        if key not in KEYS or (key != "j" and nact < 3):
            raise ValueError("Expected a registered learner and H menu with HOLD, EXIT, hedges")
        if hedge_only and key not in ("j", "h"):
            raise ValueError("The exit ablation applies to J and H PPO")
        if not (
            isfinite(actor_lr)
            and actor_lr > 0
            and isfinite(clip)
            and clip > 0
            and total_batches > 0
        ):
            raise ValueError("Invalid learning rate, gradient threshold or update horizon")
        self.actor_lr, self.clip = actor_lr, clip
        self.hedge_only, self.total_batches = hedge_only, total_batches
        torch.manual_seed(seed)
        self.key, self.nact, self.seed = key, nact, seed
        self.device = torch.device(device)
        self.zeta = None
        self.batches = 0
        self.opts = {}
        self.on_policy = key in ON_POLICY
        self.monte_carlo = key == "mc"
        self.width = QUANTILES if key == "qr" else 1
        if self.on_policy or key == "sac":
            self.actor = network(obs_dim, 13 if key == "j" else nact, "j" if key == "j" else "h")
        if self.on_policy:
            self.value = network(obs_dim, 1, "v")
        else:
            q_count = 2 if key == "sac" else 1
            self.q = nn.ModuleList(
                network(obs_dim, nact * self.width, "qr" if key == "qr" else "q")
                for _ in range(q_count)
            )
            self.target = deepcopy(self.q).requires_grad_(False)
            self.replay = Replay(self.device)
        self.register_buffer("tau", (torch.arange(self.width) + 0.5) / self.width)
        self.register_buffer("is_hold", torch.arange(nact) == 0)
        self.register_buffer("not_exit", torch.arange(nact) != 1, persistent=False)
        # Explore EXIT occasionally without making termination overwhelmingly
        # probable when there are hundreds of possible decisions.
        explore = torch.zeros(nact)
        if nact >= 3:
            explore[1] = log(0.01 * (nact - 1) / 0.99)
        self.register_buffer("explore", explore)
        self.register_buffer("epsilon", torch.tensor(0.35))
        self.to(self.device)
        for name, lr in (("actor", actor_lr), ("value", 1e-3), ("q", 1e-3)):
            if hasattr(self, name):
                self.opts[name] = torch.optim.Adam(
                    getattr(self, name).parameters(), lr=lr, fused=self.device.type == "cuda"
                )

    def _legal(self, mask):
        return mask & self.not_exit if self.hedge_only else mask

    @torch.no_grad()
    def act(self, obs, mask, stochastic=True):
        if self.key == "j":
            logit, mu, log_sd = hybrid_params(self.actor(obs))
            if stochastic:
                close = torch.rand_like(logit) < logit.sigmoid()
                mu = mu + log_sd.exp() * torch.randn_like(mu)
            else:
                close = logit > 0
            if self.hedge_only:
                close = torch.zeros_like(close)
            return torch.cat(
                (close.float()[:, None], torch.where(close[:, None], 0.0, mu.tanh())), 1
            )
        mask = self._legal(mask)
        mask = mask | (self.is_hold & ~mask.any(1, keepdim=True))
        if self.key in ("ddqn", "qr"):
            greedy = masked(self.q[0](obs).view(-1, self.nact, self.width).mean(-1), mask).argmax(
                -1
            )
            if not stochastic:
                return greedy
            exploratory = sample_logits(masked(self.explore.expand_as(mask), mask))
            return torch.where(torch.rand_like(obs[:, 0]) < self.epsilon, exploratory, greedy)
        scores = masked(self.actor(obs), mask)
        return sample_logits(scores) if stochastic else scores.argmax(-1)

    def _logp(self, obs, mask, action):
        out = self.actor(obs)
        if self.key == "j":
            return hybrid_logp(out, action, self.hedge_only)
        return logits_logp(out, self._legal(mask), action)

    @torch.no_grad()
    def _entropy(self, obs, mask, action):
        """Pre-update entropy in nats. The hybrid entropy uses sampled densities."""
        if self.key == "j":
            return -self._logp(obs, mask, action).mean()
        if self.key in ("ddqn", "qr"):
            q = self.q[0](obs).view(-1, self.nact, self.width).mean(-1)
            best = masked(q, mask).argmax(-1, keepdim=True)
            p = masked(self.explore.expand_as(mask), mask).softmax(-1) * self.epsilon
            p.scatter_add_(1, best, (1 - self.epsilon).expand_as(best))
            return -(p * p.clamp_min(1e-30).log()).sum(-1).mean()
        lp = masked(self.actor(obs), self._legal(mask)).log_softmax(-1)
        return -(lp.exp() * lp).sum(-1).mean()

    @torch.no_grad()
    def _controls(self, action):
        # Never mix zero placeholders for already exited accounts into J controls.
        cont = action[:, :1] < 0.5
        u = action[:, 1:]
        count = cont.sum()
        n = count.clamp_min(1)
        mean = (cont * u).sum(0) / n
        std = ((cont * (u - mean).square()).sum(0) / n).sqrt()
        sat = (cont & (u.abs() >= 0.95)).sum(0) / n
        return count, torch.stack((mean, std, sat), dim=1).flatten()

    def _pg_update(self, obs, mask, action, lane, ret):
        # Lane sum for the policy gradient, equal episode weighting for the
        # value fit. A chunk is only a memory boundary, not an optimizer step.
        count = ret.numel()
        length = torch.zeros_like(ret).scatter_add_(0, lane, torch.ones_like(lane, dtype=ret.dtype))
        weight = length[lane].reciprocal() / count
        y = ret[lane]
        with torch.no_grad():
            old = self._logp(obs, mask, action)
            adv = y - self.value(obs).squeeze(-1)
            adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
        pi, vf = self.opts["actor"], self.opts["value"]
        steps = 1 if self.monte_carlo else 4
        changes = y.new_zeros((2, 3))
        for _ in range(steps):
            pi.zero_grad(set_to_none=True)
            vf.zero_grad(set_to_none=True)
            totals = y.new_zeros(2)
            for i in range(0, len(lane), PG_CHUNK):
                sl = slice(i, i + PG_CHUNK)
                lp = self._logp(obs[sl], mask[sl], action[sl])
                if self.monte_carlo:
                    obj = lp * adv[sl]
                else:
                    ratio = (lp - old[sl]).clamp(-30, 30).exp()
                    obj = torch.minimum(ratio * adv[sl], ratio.clamp(0.8, 1.2) * adv[sl])
                actor_loss = -obj.sum() / count
                err = self.value(obs[sl]).squeeze(-1) - y[sl]
                vloss = 0.5 * (weight[sl] * err.square()).sum()
                (actor_loss + vloss).backward()
                totals += torch.stack((actor_loss.detach(), vloss.detach()))
            policy = _step(pi, self.actor, self.clip)
            critic = _step(vf, self.value, self.clip)
            changes += torch.stack((policy, critic))
        with torch.no_grad():
            if self.monte_carlo:
                diagnostics = y.new_zeros(2)
            else:
                # Same actions and masks, score the final policy against the rollout.
                delta = (self._logp(obs, mask, action) - old).clamp(-30, 30)
                diff = delta.expm1()
                diagnostics = torch.stack(
                    ((diff - delta).mean(), (diff.abs() > 0.2).float().mean())
                )
        base = torch.stack((policy[0], totals[0], totals[1], critic[0]))
        return torch.cat((base, (changes[:, 1:] / steps).T.flatten(), diagnostics))

    @torch.no_grad()
    def _target(self, nx, nm, done, reward):
        if self.key == "sac":
            lp = masked(self.actor(nx), nm).log_softmax(-1)
            q = torch.minimum(self.target[0](nx), self.target[1](nx))
            future = (lp.exp() * (q - TEMPERATURE * lp)).sum(-1, keepdim=True)
        else:
            shape = (-1, self.nact, self.width)
            best = masked(self.q[0](nx).view(shape).mean(-1), nm).argmax(-1)
            future = (
                self.target[0](nx)
                .view(shape)
                .gather(1, best[:, None, None].expand(-1, 1, self.width))
                .squeeze(1)
            )
        return torch.where(done[:, None], reward[:, None], future)

    def _td_update(self, zeta):
        r = self.replay
        samples = torch.randint(r.size, (TD_STEPS, TD_BATCH), device=self.device)
        qopt = self.opts["q"]
        totals = zeta.new_zeros(len(STAT_KEYS), dtype=torch.float32)
        # Stage all 16 minibatches together, still recompute bootstraps after every step.
        draws = {k: v.index_select(0, samples.flatten()).split(TD_BATCH) for k, v in r.data.items()}
        for i in range(TD_STEPS):
            s = {k: v[i] for k, v in draws.items()}
            x, mask, a = s["x"], s["mask"], s["a"]
            y = self._target(
                s["nx"], s["nm"], s["terminal"], paired_reward(s["net"], s["hold"], zeta)
            )
            qopt.zero_grad(set_to_none=True)
            if self.key == "qr":
                pred = self.q[0](x).view(-1, self.nact, self.width)
                chosen = pred.gather(1, a[:, None, None].expand(-1, 1, self.width)).squeeze(1)
                error = y[:, None, :] - chosen[:, :, None]
                ae = error.abs()
                huber = torch.where(ae <= 1.0, 0.5 * error.square(), ae - 0.5)
                qloss = ((self.tau[None, :, None] - (error < 0).float()).abs() * huber).mean()
            else:
                qloss = sum(0.5 * F.mse_loss(net(x).gather(1, a[:, None]), y) for net in self.q)
            qloss.backward()
            critic = _step(qopt, self.q, self.clip)
            with torch.no_grad():
                for dst, src in zip(self.target.parameters(), self.q.parameters()):
                    dst.lerp_(src, 0.04)
            if self.key == "sac":
                pi = self.opts["actor"]
                pi.zero_grad(set_to_none=True)
                lp = masked(self.actor(x), mask).log_softmax(-1)
                with torch.no_grad():
                    q = torch.minimum(self.q[0](x), self.q[1](x))
                loss = (lp.exp() * (TEMPERATURE * lp - q)).sum(-1).mean()
                loss.backward()
                policy = _step(pi, self.actor, self.clip)
            else:
                loss, policy = qloss, critic
            totals[:8] += torch.stack(
                (
                    policy[0],
                    loss.detach(),
                    qloss.detach(),
                    critic[0],
                    policy[1],
                    critic[1],
                    policy[2],
                    critic[2],
                )
            )
        return totals / TD_STEPS

    def update(self, obs, mask, action, valid, net_bp, hold_bp):
        # Compact once per complete batch, never at a decision clock.
        lane, t = valid.T.nonzero(as_tuple=True)
        with torch.no_grad():
            x, m, a = obs[t, lane].detach(), mask[t, lane], action[t, lane].detach()
            net, hold = net_bp.detach().reshape(-1).double(), hold_bp.detach().reshape(-1).double()
            old = torch.quantile(-hold, 0.95) if self.zeta is None else net.new_tensor(self.zeta)
            new = 0.9 * old + 0.1 * torch.quantile(-net, 0.95)
            reward = paired_reward(net, hold, old)
            ok = torch.isfinite(torch.stack([net, hold])).all() & torch.isfinite(x).all()
            if self.key == "j":
                ok &= torch.isfinite(a).all() & (a.abs() <= 1).all()
                ok &= (
                    (a[:, 0] == 0).all()
                    if self.hedge_only
                    else ((a[:, 0] == 0) | (a[:, 0] == 1)).all()
                )
                cont, controls = self._controls(a)
            else:
                ok &= self._legal(m).gather(1, a[:, None]).all()
                cont, controls = (a != 1).sum(), reward.new_zeros(len(CONTROL_KEYS))
            if not ok:
                raise ValueError(
                    "Expected finite paired outcomes, observations and legal policy actions"
                )
            entropy = self._entropy(x, m, a) if len(lane) else reward.new_zeros(())
        if not len(lane):
            stats = reward.new_zeros(len(STAT_KEYS))
        elif self.on_policy:
            stats = self._pg_update(x, m, a, lane, reward)
        else:
            self.replay.add(x, m, a, lane, net, hold)
            stats = self._td_update(old)
        meta = torch.stack((old, new, reward.mean(), entropy, cont, self.epsilon))
        vals = torch.cat((meta, stats, controls)).tolist()
        if not all(map(isfinite, vals)):
            raise FloatingPointError("Nonfinite learner statistics")
        prev, self.zeta, avg, ent, cont, eps, *metrics = vals
        self.batches += 1
        self.epsilon.fill_(0.35 - 0.30 * min(1.0, self.batches / max(1, self.total_batches - 1)))
        steps = (1 if self.monte_carlo else 4) if self.on_policy else TD_STEPS
        return dict(
            zip(STAT_KEYS + CONTROL_KEYS, metrics),
            old_zeta_bp=prev,
            zeta=self.zeta,
            mean_utility_gap=avg,
            decisions=len(lane),
            entropy=ent,
            continuations=int(cont),
            update_steps=steps if len(lane) else 0,
            actor_lr=self.actor_lr if "actor" in self.opts else 0.0,
            grad_clip=self.clip,
            epsilon_used=eps if self.key in ("qr", "ddqn") else 0.0,
            replay_size=0 if self.on_policy else self.replay.size,
        )

    def _config(self):
        return dict(
            actor_lr=self.actor_lr,
            clip=self.clip,
            hedge_only=self.hedge_only,
            total_batches=self.total_batches,
        )

    def dump(self):
        state = dict(
            key=self.key,
            seed=self.seed,
            batches=self.batches,
            zeta=self.zeta,
            config=self._config(),
            module=deepcopy(self.state_dict()),
            optim={k: deepcopy(v.state_dict()) for k, v in self.opts.items()},
            cpu_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
        )
        if not self.on_policy:
            state["replay"] = self.replay.dump()
        return state

    def restore(self, state):
        if (state["key"], state["seed"]) != (self.key, self.seed):
            raise ValueError("Different method or training seed")
        if state.get("config", self._config()) != self._config():
            raise ValueError("Different optimizer, exit or scheduling configuration")
        self.load_state_dict(state["module"])
        for k, opt in self.opts.items():
            opt.load_state_dict(deepcopy(state["optim"][k]))
        if not self.on_policy:
            self.replay.restore(state["replay"])
        self.zeta, self.batches = state["zeta"], state["batches"]
        torch.set_rng_state(state["cpu_rng"].cpu())
        if self.device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"].cpu(), self.device)
        return self
