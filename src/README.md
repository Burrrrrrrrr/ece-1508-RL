# V3 source guide

[Project setup](../README.md) · [Methods and reward](../doc/README.md) · [Experiment protocol](../experiments/v3/README.md)

**Start at [`engine.decision()`](engine.py#L299).** J and H see the same account and take different routes to a proposed portfolio. Both pass it to [`execution()`](engine.py#L342). To follow a complete episode, read [`Runner.collect()`](rollout.py) next.

## Trace one episode

| Step | Where to look | What happens |
| --- | --- | --- |
| Generate a path | [market.py](market.py) · `generate` | Sample a request and simulate the clock, option chain and quotes. |
| Open and observe | [`engine.initial`](engine.py#L99) → [`obs`](engine.py#L164) | Fund the opening pair and build the shared observation. |
| J branch | [`Agent.act`](learning.py#L247) → [`solver.joint`](solver.py#L209) | Choose exit or six controls. On continuation, solve the continuous problem and compare nearby integer holdings with the current portfolio. |
| H branch | [`engine.menu`](engine.py#L233) → [`Agent.act`](learning.py#L247) | Build 16 targets, mask duplicates and infeasible trades, then choose one eligible entry. |
| Execute and settle | [engine.py](engine.py) · `execution`, [rollout.py](rollout.py) · `Runner.collect` | Apply costs and risk checks, close remaining positions and compute net returns. |

## Find each learning rule

In [learning.py](learning.py), [`paired_reward`](learning.py#L37) compares the policy with HOLD on the same path. [`Agent.update`](learning.py#L422) applies the current tail threshold and updates it for the next batch.

| Model keys | Update path |
| --- | --- |
| `j` Hybrid PPO | [`hybrid_logp`](learning.py#L70) combines the branch probability and conditional control density. [`_pg_update`](learning.py#L305) applies PPO clipping. |
| `h` Masked PPO | [`_pg_update`](learning.py#L305) applies PPO clipping to the probabilities of legal menu choices. |
| `mc` Monte Carlo | [`_pg_update`](learning.py#L305) takes one policy step using a learned value baseline. |
| `ddqn` Double DQN | [`_target`](learning.py#L353) selects an action with the online network and values it with the target network. |
| `sac` Discrete SAC | [`_target`](learning.py#L353) averages entropy-adjusted values over legal actions. [`_td_update`](learning.py#L369) trains the actor and twin critics. |
| `qr` QR-DQN | [`_td_update`](learning.py#L369) fits 32 return quantiles with a quantile Huber loss. |

## Follow a full run

- [final.py](final.py) coordinates the run, tests locked models and exports archives. [design.py](design.py) defines the scenario schedule and metrics. [fit.py](fit.py) tunes, trains and selects checkpoints.
- [statistics_v3.py](statistics_v3.py) reads paired test blocks and computes scores and bootstrap intervals. [plots_v3.py](plots_v3.py) renders the figures.
- [learning_checks.py](learning_checks.py) checks learner updates. [solver_check.py](solver_check.py) compares J with Clarabel. [ledger.py](ledger.py) reconstructs cash independently and [fast_audit.py](fast_audit.py) checks accounts in batches.
- [witness.py](witness.py) tests an optimizer step. [pilot.py](pilot.py) checks numerical agreement. [bench.py](bench.py) selects an evaluation batch size.
- [cuda_solver.py](cuda_solver.py), [cuda_menu.py](cuda_menu.py) and [cuda_execution.py](cuda_execution.py) accelerate J sizing, H previews and account transitions.

After editing a module, regenerate the training notebook with [build_notebook.py](../experiments/v3/build_notebook.py).
