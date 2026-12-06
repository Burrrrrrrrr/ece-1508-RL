"""Two-decision synthetic H menu. No project accounts, prices, or historical fills."""

import json
from pathlib import Path

import numpy as np


BATCH, BATCHES, EVAL_N = 128, 128, 10000
TRAIN_SEEDS, EVAL_SEED = (11, 29, 47), 20261130
ALGORITHMS = ("Masked MC PG + V", "Masked PPO", "Masked Double DQN", "Discrete SAC", "Masked QR-DQN")
N_STATE, N_ACTION, N_QUANT = 24, 3, 32
TAU = (np.arange(N_QUANT) + 0.5) / N_QUANT
MASK = np.zeros((N_STATE, N_ACTION), dtype=bool)
for state in range(N_STATE):
    capacity = state % 3
    previously_bought = 0 if state < 6 else (state - 6) // 3 % 3
    MASK[state, : 1 + min(capacity, 2 - previously_bought)] = True


def market(seed, count):
    rng = np.random.default_rng(seed)
    alert0 = rng.random(count) < 0.30
    alert1 = rng.random(count) < np.where(alert0, 0.70, 0.13)
    capacity0 = rng.choice(3, count, p=(0.05, 0.35, 0.60))
    capacity1 = rng.choice(3, count, p=(0.20, 0.45, 0.35))
    shock = rng.random(count) < np.where(alert1, 0.45, 0.02)
    return np.column_stack(
        (alert0.astype(int), capacity0, alert1.astype(int), capacity1, shock.astype(int))
    )


def softmax(values, states):
    masked = np.where(MASK[states], values, -np.inf)
    exponent = np.exp(masked - masked.max(axis=1, keepdims=True))
    return exponent / exponent.sum(axis=1, keepdims=True)


class Adam:
    def __init__(self, shape, rate):
        self.m = np.zeros(shape)
        self.v = np.zeros(shape)
        self.t = 0
        self.rate = rate

    def ascend(self, param, derivative):
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * derivative
        self.v = 0.999 * self.v + 0.001 * derivative**2
        param += (
            self.rate * (self.m / (1 - 0.9**self.t)) / (np.sqrt(self.v / (1 - 0.999**self.t)) + 1e-8)
        )


def categorical(prob, rng):
    # Left-closed buckets, including exact-zero support.
    return (rng.random((len(prob), 1)) >= prob.cumsum(axis=1)[:, :-1]).sum(axis=1)


class Agent:
    def __init__(self, name):
        self.name = name
        self.pref = np.zeros((N_STATE, N_ACTION))
        self.v = np.zeros(N_STATE)
        self.q = np.zeros((2, N_STATE, N_ACTION))
        if name == "Discrete SAC":
            # Distinct deterministic starts for the two independent critics.
            index = np.arange(N_STATE * N_ACTION).reshape(N_STATE, N_ACTION)
            self.q[0] = 0.015 * np.sin(index + 0.7)
            self.q[1] = 0.015 * np.cos(index + 1.1)
        self.target = self.q.copy()
        self.z = np.broadcast_to(np.linspace(-0.05, 0.05, N_QUANT), (N_STATE, N_ACTION, N_QUANT)).copy()
        self.target_z = self.z.copy()
        self.pi_update = Adam(self.pref.shape, 0.025)
        self.v_update = Adam(self.v.shape, 0.04)
        self.q_update = [Adam(self.q[0].shape, 0.035) for _ in range(2)]
        self.z_update = Adam(self.z.shape, 0.04)
        self.buffer = []
        self.target_updates = 0

    def policy(self, s, epsilon):
        if self.name == "HOLD":
            return np.broadcast_to([1.0, 0.0, 0.0], (len(s), 3))
        if self.name in ("Buy earliest", "Buy on alert"):
            capacity = MASK[s].sum(axis=1) - 1
            alert = np.where(s < 6, s // 3, (s - 6) // 9)
            action = capacity if self.name == "Buy earliest" else capacity * alert
            return np.eye(N_ACTION)[action]
        if self.name in (ALGORITHMS[0], ALGORITHMS[1], ALGORITHMS[3]):
            return softmax(self.pref[s], s)
        scores = self.z[s].mean(axis=-1) if self.name == ALGORITHMS[4] else self.q[0, s]
        best = np.argmax(np.where(MASK[s], scores, -np.inf), axis=1)
        probs = epsilon * MASK[s] / MASK[s].sum(axis=1, keepdims=True)
        probs[np.arange(len(s)), best] += 1.0 - epsilon
        return probs

    def roll(self, panels, rng, epsilon, greedy=False):
        signal0, capacity0, signal1, capacity1, shock = panels.T
        s0 = 3 * signal0 + capacity0
        p0 = self.policy(s0, epsilon)
        a0 = p0.argmax(axis=1) if greedy else categorical(p0, rng)
        s1 = 6 + 9 * signal1 + 3 * a0 + capacity1
        p1 = self.policy(s1, epsilon)
        a1 = p1.argmax(axis=1) if greedy else categorical(p1, rng)
        assert MASK[s0, a0].all() and MASK[s1, a1].all()
        cost = 5 * a0 + 13 * a1
        net = np.where(shock, -100 + 43 * (a0 + a1), 20) - cost
        # U_zeta in units of 100 bp; fixed loss threshold 40 bp and beta=1.
        u = (net - 40.0 - np.maximum(-net - 40.0, 0.0) / 0.05) / 100.0
        return s0, a0, p0, s1, a1, p1, u, net, cost

    def update_pg(self, roll):
        s0, a0, p0, s1, a1, p1, u, _, _ = roll
        s, a, old = np.r_[s0, s1], np.r_[a0, a1], np.vstack([p0, p1])
        rows = np.arange(len(s))
        returns = np.r_[u, u]
        advantage = returns - self.v[s]
        for _ in range(4 if self.name == ALGORITHMS[1] else 1):
            pi = softmax(self.pref[s], s)
            ratio = pi[rows, a] / old[rows, a]
            scale = advantage
            if self.name == ALGORITHMS[1]:
                clipped = ((advantage > 0) & (ratio > 1.1)) | ((advantage < 0) & (ratio < 0.9))
                scale = np.where(clipped, 0.0, ratio * advantage)
            grad = -pi
            grad[rows, a] += 1.0
            g = np.zeros_like(self.pref)
            np.add.at(g, s, grad * scale[:, None] / BATCH)
            self.pi_update.ascend(self.pref, g)
            gv = np.zeros_like(self.v)
            np.add.at(gv, s, (returns - self.v[s]) / len(s))
            self.v_update.ascend(self.v, gv)

    def update_off(self, roll, rng):
        s0, a0, _, s1, a1, _, u, _, _ = roll
        zeros = np.zeros(len(s0))
        first = np.column_stack((s0, a0, s1, zeros, zeros))
        last = np.column_stack((s1, a1, s1, np.ones(len(s1)), u))
        self.buffer.append(np.vstack([first, last]))
        # FIFO, last 32 batches, up to 8,192 transitions.
        self.buffer = self.buffer[-32:]
        memory = np.vstack(self.buffer)
        for _ in range(4):
            minibatch = memory[rng.integers(len(memory), size=BATCH)]
            s, a, nxt, done = minibatch[:, :4].astype(int).T
            rew = minibatch[:, 4]
            if self.name == ALGORITHMS[4]:
                online = self.z[nxt].mean(axis=-1)
                best = np.where(MASK[nxt], online, -np.inf).argmax(axis=1)
                labels = rew[:, None] + (1 - done[:, None]) * self.target_z[nxt, best]
                err = labels[:, None, :] - self.z[s, a, :, None]
                deriv = (np.abs(TAU[None, :, None] - (err < 0)) * np.clip(err, -1.0, 1.0)).mean(axis=2)
                grad = np.zeros_like(self.z)
                np.add.at(grad, (s, a), deriv / BATCH / N_QUANT)
                self.z_update.ascend(self.z, grad)
                self.target_z += 0.04 * (self.z - self.target_z)
            else:
                if self.name == ALGORITHMS[2]:
                    best = np.where(MASK[nxt], self.q[0, nxt], -np.inf).argmax(axis=1)
                    nextval = self.target[0, nxt, best]
                else:
                    pn = softmax(self.pref[nxt], nxt)
                    nextval = (
                        pn * (self.target[:, nxt].min(axis=0) - 0.04 * np.log(np.maximum(pn, 1e-30)))
                    ).sum(axis=1)
                label = rew + (1 - done) * nextval
                for j in range(1 if self.name == ALGORITHMS[2] else 2):
                    grad = np.zeros_like(self.q[j])
                    np.add.at(grad, (s, a), (label - self.q[j, s, a]) / BATCH)
                    self.q_update[j].ascend(self.q[j], grad)
                if self.name == ALGORITHMS[3]:
                    pi = softmax(self.pref[s], s)
                    pay = self.q[:, s].min(axis=0) - 0.04 * np.log(np.maximum(pi, 1e-30))
                    centered = pay - (pi * pay).sum(axis=1, keepdims=True)
                    grad = np.zeros_like(self.pref)
                    np.add.at(grad, s, pi * centered / BATCH)
                    self.pi_update.ascend(self.pref, grad)
                self.target += 0.04 * (self.q - self.target)
            self.target_updates += 1


def run_training(name, seed, panels):
    agent = Agent(name)
    rng = np.random.default_rng(seed + 51000)
    replay = np.random.default_rng(seed + 72000)
    for i in range(BATCHES):
        epsilon = 0.35 - 0.30 * i / (BATCHES - 1)
        roll = agent.roll(panels[i * BATCH : (i + 1) * BATCH], rng, epsilon)
        if name in ALGORITHMS[:2]:
            agent.update_pg(roll)
        else:
            agent.update_off(roll, replay)
    return agent


def metrics(roll):
    _, a0, _, _, a1, _, _, net, cost = roll
    tail = -float(np.sort(net)[: len(net) // 20].mean())
    avg = float(net.mean())
    return dict(
        mean_net_bp=avg,
        loss_cvar95_bp=tail,
        score_bp=avg - tail,
        mean_premium_and_fee_bp=float(cost.mean()),
        average_wings=float((a0 + a1).mean()),
    )


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    evaluation = market(EVAL_SEED, EVAL_N)
    out = dict(
        scope="Two-decision synthetic mechanism demo only. No historic options or H production solver.",
        batch_size=BATCH,
        batches=BATCHES,
        train_episodes_per_seed=BATCH * BATCHES,
        training_seeds=list(TRAIN_SEEDS),
        evaluation_seed=EVAL_SEED,
        common_evaluation_paths=EVAL_N,
        units="basis points per synthetic account",
        risk=dict(alpha=0.95, beta=1.0, fixed_training_zeta_bp=40),
        deployment="masked greedy; first action breaks ties",
        by_seed={},
        mean_over_seeds={},
        update_counts={},
    )
    hold = Agent("HOLD").roll(evaluation, None, 0, greedy=True)
    out["HOLD"] = metrics(hold)
    paths = {"market": evaluation.astype(np.int8), "hold": hold[-2].astype(np.int16)}
    out["arrays"] = {"HOLD": "hold"}
    out["fixed_rules"], out["rule_arrays"] = {}, {}
    for name, array_id in (("Buy earliest", "early"), ("Buy on alert", "alert")):
        rule_roll = Agent(name).roll(evaluation, None, 0, greedy=True)
        out["fixed_rules"][name] = metrics(rule_roll)
        out["rule_arrays"][name] = array_id
        paths[array_id] = rule_roll[-2].astype(np.int16)
        paths[array_id + "_actions"] = np.column_stack((rule_roll[1], rule_roll[4])).astype(np.int8)
    for seed in TRAIN_SEEDS:
        panels = market(seed, BATCH * BATCHES)
        for name in ALGORITHMS:
            agent = run_training(name, seed, panels)
            eval_roll = agent.roll(evaluation, None, 0, greedy=True)
            array_id = f"m{ALGORITHMS.index(name)}_s{seed}"
            out["arrays"].setdefault(name, {})[str(seed)] = array_id
            paths[array_id] = eval_roll[-2].astype(np.int16)
            paths[array_id + "_actions"] = np.column_stack((eval_roll[1], eval_roll[4])).astype(np.int8)
            measured = metrics(eval_roll)
            out["by_seed"].setdefault(name, {})[str(seed)] = measured
            out["update_counts"][name] = dict(
                actor=agent.pi_update.t,
                state_v=agent.v_update.t,
                scalar_q=[x.t for x in agent.q_update],
                quantile=agent.z_update.t,
                target=agent.target_updates,
            )
    for name, entries in out["by_seed"].items():
        out["mean_over_seeds"][name] = {
            key: float(np.mean([v[key] for v in entries.values()])) for key in out["HOLD"]
        }
    destination = output / "results.json"
    np.savez_compressed(destination.with_name("evaluation_paths.npz"), **paths)
    destination.write_text(
        json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    for name, values in {"HOLD": out["HOLD"], **out["mean_over_seeds"]}.items():
        print(name, *(round(v, 3) for v in values.values()), flush=True)
