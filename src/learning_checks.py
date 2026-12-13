"""Deterministic checks for the policy update boundary. No market data needed."""

from math import log, pi
import json
import torch
from learning import Agent, KEYS, QUANTILES, Replay, TD_STEPS, hybrid_logp, paired_reward


def check_ring(device):
    # Wrap halfway through a trajectory, then reconstruct successors by index.
    buf = Replay(device, capacity=7)
    lane = torch.tensor([0, 0, 1, 1, 1], device=device)
    cash = torch.tensor([100.0, 110.0], device=device)
    for i in range(3):
        x = torch.arange(5, device=device).view(-1, 1).float() + i * 5
        buf.add(x, x > 2, lane, lane, cash, cash)
    assert buf.head == 1 and buf.size == 7
    snapshot = buf.dump()
    assert "nx" not in snapshot["data"]
    copy = Replay(device, capacity=7)
    copy.restore(snapshot)
    for k, v in buf.data.items():
        torch.testing.assert_close(copy.data[k], v, rtol=0, atol=0)
    assert copy.data["nx"][-1, 0] == 14


def check_hedge_only(x, mask, valid, net, hold):
    obs, m = x.flatten(0, 1), mask.flatten(0, 1)
    for key in ("j", "h"):
        opts = dict(hedge_only=True, actor_lr=1e-4, clip=0.3)
        a = Agent(key, x.size(-1), 4, x.device, 47, **opts)
        branch = 0 if key == "j" else 1
        with torch.no_grad():
            a.actor[-1].bias[branch] = 200.0
        for train in (True, False):
            action = a.act(obs, m, train)
            assert (action[:, 0] == 0).all() if key == "j" else (action != 1).all()
        logp = a._logp(obs, m, action)
        logp[valid.flatten()].sum().backward()
        assert a.actor[-1].bias.grad[branch] == 0
        with torch.no_grad():
            a.actor[-1].bias[branch] = -200.0
            torch.testing.assert_close(a._logp(obs, m, action), logp)
        action = action.reshape(*valid.shape, *action.shape[1:])
        metrics = a.update(x, mask, action, valid, net, hold)
        assert metrics["continuations"] == valid.sum()
        assert metrics["actor_lr"] == 1e-4 and metrics["grad_clip"] == 0.3
        if key == "j":
            torch.testing.assert_close(
                metrics["u1_mean"], action[valid][:, 1].mean().item(), atol=1e-6, rtol=1e-6
            )
        Agent(key, x.size(-1), 4, x.device, 47, **opts).restore(a.dump())


def run(device="cpu"):
    torch.set_num_threads(1)
    torch.manual_seed(123)
    # Branch odds are 1:1. Only the continuation density contributes a Jacobian.
    out = torch.zeros((2, 13), device=device, requires_grad=True)
    action = torch.full((2, 7), 0.3, device=device)
    action[:, 0] = action.new_tensor([1.0, 0.0])
    lp = hybrid_logp(out, action)
    u = 0.5 * log(1.3 / 0.7)
    truth = lp.new_tensor([-log(2), -log(2) - 3 * (log(2 * pi) + u * u) - 6 * log(0.91)])
    torch.testing.assert_close(lp, truth)
    lp.sum().backward()
    assert out.grad[0, 1:].abs().sum() == 0 and out.grad[1, 1:].abs().sum() > 0
    assert out.grad[0, 0] == 0.5 and out.grad[1, 0] == -0.5
    net = torch.tensor([100.0, -150.0, -200.0, -50.0], device=device)
    hold = torch.tensor([-200.0, -100.0, -150.0, -75.0], device=device)
    reward = paired_reward(net, hold, 100.0)
    torch.testing.assert_close(reward, net.new_tensor([23.0, -10.5, -10.5, 0.25]))
    valid = torch.tensor(
        [[1, 0, 0, 1], [0, 1, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0]], dtype=torch.bool, device=device
    )
    x = torch.randn(4, 4, 9, device=device)
    x[:, :, 0] = torch.arange(16, device=device).reshape(4, 4)
    # Slot 2 is always illegal. Invalid rows have no actions.
    mask = (torch.arange(4, device=device) != 2) & valid[..., None]
    check_ring(device)
    check_hedge_only(x, mask, valid, net, hold)
    checks = {}
    for key in KEYS:
        agent = Agent(key, 9, 4, device, 47)
        agent.zeta = 100.0
        acts = agent.act(x.flatten(0, 1), mask.flatten(0, 1))
        if key == "j":
            assert acts.shape == (16, 7) and (acts.abs() <= 1).all()
            assert ((acts[:, 0] == 1) | (acts[:, 0] == 0)).all()
        else:
            assert (acts != 2).all() and (acts[~valid.flatten()] == 0).all()
        acts = acts.reshape(4, 4, *acts.shape[1:])
        stats = agent.update(x, mask, acts, valid, net, hold)
        assert stats["decisions"] == 5 and abs(stats["zeta"] - 109.25) < 1e-6
        assert stats["grad_norm"] > 0
        assert stats["step_l2"] > 0 and stats["critic_step_l2"] > 0
        assert 0 <= stats["grad_clip_fraction"] <= 1 and 0 <= stats["clip_fraction"] <= 1
        assert stats["approx_kl"] >= -1e-7
        assert stats["update_steps"] == (1 if key == "mc" else 4 if agent.on_policy else TD_STEPS)
        if key in ("ddqn", "qr"):
            assert abs(stats["epsilon_used"] - 0.35) < 1e-6
            assert abs(agent.epsilon.item() - (0.35 - 0.30 / 511)) < 1e-6
        json.dumps(stats, allow_nan=False)
        snap = agent.dump()
        next_act = agent.act(x[0], mask[0])
        q = Agent(key, 9, 4, device, 47).restore(snap)
        torch.testing.assert_close(q.act(x[0], mask[0]), next_act, rtol=0, atol=0)
        assert q.zeta == agent.zeta and q.batches == 1
        if not agent.on_policy:
            rec = q.replay.data
            assert rec["terminal"][:5].tolist() == [False, True, False, True, True]
            assert rec["x"][:5, 0].tolist() == [0, 12, 5, 9, 3]
            assert rec["nx"][[0, 2], 0].tolist() == [12, 9]
            # A terminal successor may contain a different account. Its
            # predicted value must have exactly zero weight.
            y = q._target(rec["nx"][:5], rec["nm"][:5], rec["terminal"][:5], rec["net"][:5])
            idx = [1, 3, 4]
            assert (y[idx] == rec["net"][idx, None]).all()
            if key in ("ddqn", "qr"):
                # The two networks disagree, and the illegal slot has maximal Q.
                with torch.no_grad():
                    for model, values in zip(
                        (q.q[0], q.target[0]), ([2.0, 4.0, 8.0, 1.0], [9.0, -1.0, 8.0, 1.0])
                    ):
                        for p in model.parameters():
                            p.zero_()
                        model[-1].bias.copy_(x.new_tensor(values).repeat_interleave(q.width))
                y = q._target(rec["nx"][:5], rec["nm"][:5], rec["terminal"][:5], rec["net"][:5])
                assert y.shape == (5, QUANTILES if key == "qr" else 1)
                assert (y[[0, 2]] == -1.0).all()
        no_decisions = agent.update(x, mask, acts, valid & False, net, hold)
        assert no_decisions["grad_norm"] == 0
        checks[key] = True
    return checks


if __name__ == "__main__":
    print(run())
