"""Five mask-aware learners for variable historical candidate menus. NumPy only.

Action identity is local to an immutable saved menu. The head scores each
candidate from its preview and the actor's causal observation, using shared
linear weights with state-by-candidate interactions. The value reads the same
legal menus. Episode collection and all updates are explicit calls.
"""

from collections import deque
from dataclasses import dataclass
import math
import numpy as np


ALGORITHMS = ("Masked MC PG + V", "Masked PPO", "Masked Double DQN", "Discrete SAC", "Masked QR-DQN")


def _array(value, dtype):
    a = np.array(value, dtype=dtype, copy=True)
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class MenuState:
    """Rows keep canonical candidate order, including masked-out entries."""

    ids: tuple
    candidate_features: np.ndarray
    context: np.ndarray
    mask: np.ndarray

    @property
    def features(self):
        return np.column_stack(
            (np.broadcast_to(self.context, (len(self.ids), len(self.context))), self.candidate_features)
        )

    @classmethod
    def encode(cls, ids, observation, previews, mask):
        x = np.asarray(observation, float)
        p = np.asarray(previews, float)
        valid = np.asarray(mask, bool)
        if (
            x.ndim != 1
            or p.ndim != 2
            or len(ids) != len(p)
            or valid.shape != (len(p),)
            or len(set(ids)) != len(ids)
            or not valid.any()
            or not np.isfinite(x).all()
            or not np.isfinite(p).all()
        ):
            raise ValueError("Invalid actor observations, candidate IDs, feature rows or mask")
        # Symmetric pooling supplies all legal previews to both actor and critic.
        context = np.r_[1.0, x, p[valid].mean(0), p[valid].max(0)]
        # Store one copy of the common state per transition. A fixed signed
        # cosine basis keeps 16 interaction coordinates as the C6 panel grows.
        freq = np.arange(1, 17, dtype=float)[None, :]

        def basis(d):
            return np.cos(np.pi * (np.arange(d)[:, None] + 0.5) * freq / max(1, d)) / math.sqrt(
                max(1, d)
            )

        interactions = (p @ basis(p.shape[1])) * (x @ basis(len(x)))
        features = np.column_stack((p, interactions))
        return cls(
            tuple(ids), _array(features, np.float32), _array(context, np.float32), _array(valid, bool)
        )


@dataclass(frozen=True)
class Choice:
    index: int
    probability: float


@dataclass(frozen=True)
class Transition:
    state: MenuState
    choice: Choice
    reward: float
    next_state: MenuState | None


@dataclass(frozen=True)
class TrainingEpisode:
    """All discretionary (state, sampled choice) pairs and R in E0 units."""

    decisions: tuple
    net_return: float


class Adam:
    def __init__(self, params, lr):
        self.p, self.lr = params, lr
        self.m, self.v = np.zeros_like(params), np.zeros_like(params)
        self.t = 0

    def ascend(self, g):
        if not np.isfinite(g).all():
            raise FloatingPointError("Nonfinite learning gradient")
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * g
        self.v = 0.999 * self.v + 0.001 * g * g
        self.p += (
            self.lr * (self.m / (1 - 0.9**self.t)) / (np.sqrt(self.v / (1 - 0.999**self.t)) + 1e-8)
        )


def _soft(scores, mask):
    p = np.zeros(len(mask))
    selected = scores[mask]
    p[mask] = np.exp(selected - selected.max())
    return p / p.sum()


class MaskedLearner:
    def __init__(
        self,
        algorithm,
        seed=11,
        *,
        quantiles=32,
        learning_rate=0.001,
        clip=0.1,
        temperature=0.04,
        target_rate=0.04,
        replay_size=8192,
    ):
        if algorithm not in ALGORITHMS:
            raise ValueError(f"Choose one of {ALGORITHMS}")
        if (
            quantiles < 2
            or learning_rate <= 0
            or not 0 < clip < 1
            or temperature <= 0
            or not 0 < target_rate <= 1
            or replay_size < 1
        ):
            raise ValueError("Invalid optimizer or target settings")
        self.name, self.rng = algorithm, np.random.default_rng(seed)
        self.tau = (np.arange(quantiles) + 0.5) / quantiles
        self.lr, self.clip, self.temp, self.polyak = learning_rate, clip, temperature, target_rate
        self.replay = deque(maxlen=replay_size)
        self.ready = False
        self.version = 0
        self.zeta = 0.0  # critic-only target context; never part of policy probabilities

    def _initialize(self, s):
        if self.ready:
            if len(self.actor) != s.features.shape[1] or len(self.value) != len(s.context) + 1:
                raise ValueError("Feature specification changed between menus")
            return
        d = s.features.shape[1]
        self.actor, self.value = np.zeros(d), np.zeros(len(s.context) + 1)
        self.qa, self.qb = (self.rng.normal(0, 0.001, d) for _ in range(2))
        self.za = self.rng.normal(0, 0.001, (d, len(self.tau)))
        self.ta, self.tb, self.tz = self.qa.copy(), self.qb.copy(), self.za.copy()
        self.opt = {k: Adam(getattr(self, k), self.lr) for k in ("actor", "value", "qa", "qb", "za")}
        self.ready = True

    def probabilities(self, s, epsilon=0.1):
        self._initialize(s)
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon outside [0,1]")
        if self.name in (ALGORITHMS[0], ALGORITHMS[1], ALGORITHMS[3]):
            return _soft(s.features @ self.actor, s.mask)
        score = (s.features @ self.za).mean(1) if self.name == ALGORITHMS[4] else s.features @ self.qa
        best = np.argmax(np.where(s.mask, score, -np.inf))
        p = epsilon * s.mask / s.mask.sum()
        p[best] += 1 - epsilon
        return p

    def act(self, state, *, deterministic=True, epsilon=0.1):
        p = self.probabilities(state, 0.0 if deterministic else epsilon)
        i = int(p.argmax() if deterministic else self.rng.choice(len(p), p=p))
        return Choice(i, float(p[i]))

    def save_policy(self, path):
        """Deployment weights. Training optimizer state and replay stay in memory."""
        if not self.ready:
            raise ValueError("No initialized policy to export")
        np.savez_compressed(
            path,
            name=self.name,
            version=self.version,
            tau=self.tau,
            zeta=self.zeta,
            actor=self.actor,
            value=self.value,
            qa=self.qa,
            qb=self.qb,
            za=self.za,
        )

    @classmethod
    def load_policy(cls, path, example_state, seed=11):
        """Restore a deployable model and verify state dimensions against the caller's encoder."""
        with np.load(path, allow_pickle=False) as f:
            model = cls(str(f["name"]), seed, quantiles=len(f["tau"]))
            model._initialize(example_state)
            for k in ("actor", "value", "qa", "qb", "za"):
                if getattr(model, k).shape != f[k].shape or not np.isfinite(f[k]).all():
                    raise ValueError(f"Incompatible weights for {k}")
                getattr(model, k)[:] = f[k]
            model.ta[:], model.tb[:], model.tz[:] = model.qa, model.qb, model.za
            model.version = int(f["version"])
            model.zeta = float(f["zeta"])
            return model

    def _check(self, t):
        self._initialize(t.state)
        i = t.choice.index
        if not (
            0 <= i < len(t.state.ids)
            and t.state.mask[i]
            and 0 < t.choice.probability <= 1
            and np.isfinite(t.reward)
        ):
            raise ValueError("Transition violates original menu or reward contract")
        if t.next_state is not None:
            self._initialize(t.next_state)

    def update(self, episodes, *, batch_size=128, steps=4):
        """Complete chronological transition sequences. Terminal uses next_state=None."""
        if not episodes or steps < 1 or batch_size < 1:
            raise ValueError("Empty batch or invalid update budget")
        records = []
        for trajectory in episodes:
            if not trajectory:
                continue  # valid zero-decision handoff in the episode denominator
            if trajectory[-1].next_state is not None:
                raise ValueError("Missing terminal transition")
            for j, t in enumerate(trajectory):
                self._check(t)
                if j + 1 < len(trajectory) and t.next_state is not trajectory[j + 1].state:
                    raise ValueError("Transitions must share their saved successor menu")
            ret = 0.0
            for t in reversed(trajectory):
                ret += t.reward
                records.append((t, ret, 1.0 / len(trajectory)))
        if not records:
            return
        if self.name in ALGORITHMS[:2]:
            advantages = [ret - np.r_[t.state.context, self.zeta] @ self.value for t, ret, _ in records]
            for _ in range(1 if self.name == ALGORITHMS[0] else steps):
                ga, gv = np.zeros_like(self.actor), np.zeros_like(self.value)
                for (t, ret, state_weight), adv in zip(records, advantages):
                    s, i = t.state, t.choice.index
                    p = self.probabilities(s)
                    ratio = p[i] / t.choice.probability
                    if self.name == ALGORITHMS[0] or not (
                        (adv > 0 and ratio > 1 + self.clip) or (adv < 0 and ratio < 1 - self.clip)
                    ):
                        coef = adv * (ratio if self.name == ALGORITHMS[1] else 1.0)
                        ga += coef * (s.features[i] - p @ s.features)
                    critic_x = np.r_[s.context, self.zeta]
                    gv += state_weight * (ret - critic_x @ self.value) * critic_x
                self.opt["actor"].ascend(ga / len(episodes))
                self.opt["value"].ascend(gv / len(episodes))
        else:
            self.replay.extend(t for t, _, _ in records)
            memory = list(self.replay)
            for _ in range(steps):
                examples = [memory[i] for i in self.rng.integers(len(memory), size=batch_size)]
                self._td(examples)
        self.version += 1

    def _td(self, examples):
        grads = {k: np.zeros_like(getattr(self, k)) for k in ("qa", "qb", "za", "actor")}
        for t in examples:
            s, x, n = t.state, t.state.features[t.choice.index], t.next_state
            if self.name == ALGORITHMS[4]:
                zstar = np.full(len(self.tau), t.reward)
                if n is not None:
                    best = np.where(n.mask, (n.features @ self.za).mean(1), -np.inf).argmax()
                    zstar += n.features[best] @ self.tz
                err = zstar[None, :] - (x @ self.za)[:, None]
                d = (np.abs(self.tau[:, None] - (err < 0)) * np.clip(err, -1, 1)).mean(1)
                grads["za"] += np.outer(x, d) / len(self.tau)
                continue
            target = t.reward
            if n is not None and self.name == ALGORITHMS[2]:
                best = np.where(n.mask, n.features @ self.qa, -np.inf).argmax()
                target += n.features[best] @ self.ta
            elif n is not None:
                pn = self.probabilities(n)
                q = np.minimum(n.features @ self.ta, n.features @ self.tb)
                target += pn @ (q - self.temp * np.log(np.maximum(pn, 1e-30)))
            grads["qa"] += (target - x @ self.qa) * x
            if self.name == ALGORITHMS[3]:
                grads["qb"] += (target - x @ self.qb) * x
                p = self.probabilities(s)
                pay = np.minimum(s.features @ self.qa, s.features @ self.qb) - self.temp * np.log(
                    np.maximum(p, 1e-30)
                )
                grads["actor"] += (p * (pay - p @ pay)) @ s.features
        keys = (
            ("za",)
            if self.name == ALGORITHMS[4]
            else ("qa",) if self.name == ALGORITHMS[2] else ("qa", "qb", "actor")
        )
        for k in keys:
            self.opt[k].ascend(grads[k] / len(examples))
        for target, online in ((self.ta, self.qa), (self.tb, self.qb), (self.tz, self.za)):
            target += self.polyak * (online - target)


def train_episodes(
    learner,
    collect,
    *,
    batches,
    episodes_per_batch,
    initial_zeta,
    beta=1.0,
    alpha=0.95,
    batch_size=128,
    steps=4,
):
    """collect(learner,batch,index) returns TrainingEpisode on the frozen current actor.

    Caller owns as-of replay, q-weighted training-only sampling and settlement.
    Returns must include all costs and the original entry prefix, in E0 units.
    Freeze zeta per batch; replay for off-policy learners is refreshed when it
    changes since stored utilities use that specific threshold.
    """
    if (
        not 0 < alpha < 1
        or not np.isfinite(initial_zeta)
        or beta < 0
        or batches < 1
        or episodes_per_batch < 1
    ):
        raise ValueError("Invalid training configuration")
    zeta = float(initial_zeta)
    history = []
    for b in range(batches):
        learner.zeta = zeta
        eps = [collect(learner, b, i) for i in range(episodes_per_batch)]
        returns = np.asarray([e.net_return for e in eps], float)
        if not np.isfinite(returns).all():
            raise ValueError("Every sampled handoff requires a terminal score")
        utility = returns - beta * (zeta + np.maximum(-returns - zeta, 0.0) / (1 - alpha))
        trajectories = []
        for e, u in zip(eps, utility):
            seq = e.decisions
            trajectories.append(
                [
                    Transition(
                        s,
                        a,
                        float(u) if i + 1 == len(seq) else 0.0,
                        None if i + 1 == len(seq) else seq[i + 1][0],
                    )
                    for i, (s, a) in enumerate(seq)
                ]
            )
        learner.update(trajectories, batch_size=batch_size, steps=steps)
        new_zeta = float(np.quantile(-returns, alpha, method="inverted_cdf"))
        history.append(
            dict(
                batch=b,
                mean_return=float(returns.mean()),
                zeta=zeta,
                next_zeta=new_zeta,
                paths=len(eps),
                decisions=sum(map(len, trajectories)),
            )
        )
        if new_zeta != zeta:
            learner.replay.clear()
        zeta = new_zeta
    return history
