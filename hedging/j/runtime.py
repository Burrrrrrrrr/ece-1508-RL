"""J policy entry points for a historical replay driver with a live ledger.

The driver owns tick ordering, the open account, the 1-second activation,
cancellation acknowledgements and the original terminal time. It requests an
actor decision only while the policy has authority. Every subsequent snapshot
must reflect actual fills of this same replay.
"""

from dataclasses import dataclass
from copy import deepcopy
from typing import Protocol

import torch

from . import effective_probability as probability
from .planning import continue_plan, control_config
from .continuous import ControlConfig


@dataclass(frozen=True)
class DecisionTurn:
    frame: object
    observation: dict
    scales: ControlConfig | dict | None = None


def observed_scales(observation):
    """Recover the nine active F1 parameters the profile actually observed."""
    from .effective_encoder import NUMERIC_NAMES

    context = observation["actor_state"]["optimizer_context"]
    if tuple(context["numeric_names"]) != NUMERIC_NAMES or not all(context["numeric_masks"]):
        raise ValueError("All nine registered F1 scale/cap inputs are required for sizing")
    delta, gamma, vega, cost, stress, u, lam, eta, epsilon = map(float, context["raw_values"])
    return ControlConfig((delta, gamma, vega), cost, stress, u, lam, eta, epsilon)


class EpisodeDriver(Protocol):
    def next_actor_turn(self) -> DecisionTurn | None:
        """Advance market and forced actions until an actor decision or terminal."""
        ...

    def dispatch(self, intent: dict) -> None:
        """Submit ordinary orders or accept a persistent exit in the live account."""
        ...

    def terminal(self) -> dict:
        """Return return_value (fraction of E0), terminal_known and all_invariants."""
        ...


@torch.no_grad()
def decide(learner, turn, *, generator=None, deterministic=False, preview=None):
    """Sample exactly once. Return the execution intent and original policy record."""
    state = turn.observation["actor_state"]
    if state != turn.observation["critic_state"]:
        raise ValueError("Actor and critic must see identical current market/account facts")
    flag = state["optimizer_context"]["flags"]["continuous_action_effective"]
    logits, means, log_std = learner.actor(state)
    if deterministic:
        exit_branch = bool(logits.item() >= 0)
        controls = None if exit_branch else probability.transform_latent(means).tolist()
        sample = None
    else:
        if generator is None:
            raise ValueError("Specify a per-trajectory torch generator for sampled rollouts")
        action = probability.sample_action(
            logits, means, log_std, generator, continuous_action_effective=flag
        )
        controls, exit_branch = action["controls"], action["branch_exit"]
        old_value = None if learner.zeta is None else float(learner.critic(state, learner.zeta))
        sample = dict(
            sampled_action=action,
            observation_inline=deepcopy(turn.observation),
            old_exit_logit=float(logits),
            old_mu=means.tolist(),
            old_log_std=log_std.tolist(),
            old_value=old_value,
            old_delta_value=old_value,
            continuous_action_effective=bool(flag),
            policy_version=learner.policy_version,
            critic_version=learner.critic_version,
            zeta_version=learner.zeta_version,
            frozen_zeta=learner.zeta,
            on_policy_eligible=True,
        )
    if exit_branch:
        intent = dict(route="full_exit", orders=())
    elif not flag:
        intent = dict(route="preaction_unavailable", orders=())
    else:
        # The same frozen scales visible to the actor must enter the optimizer.
        cfg = observed_scales(turn.observation) if turn.scales is None else control_config(turn.scales)
        context = state["optimizer_context"]
        expected = (
            *cfg.risk_scales,
            cfg.cost_scale,
            cfg.stress_scale,
            cfg.intervention_max,
            cfg.stress_max,
            cfg.margin_max,
            cfg.epsilon,
        )
        for raw, known, value in zip(
            context["raw_values"], context["numeric_masks"], expected, strict=True
        ):
            if known and float(raw) != float(value):
                raise ValueError("Actor and optimizer scales differ")
        intent = continue_plan(
            turn.frame,
            controls,
            cfg,
            preview=preview,
            freeze_core=bool(context["flags"]["freeze_core"]),
            freeze_auxiliary=not bool(context["flags"]["aux_enabled"]),
        )
    return intent, sample


def rollout(
    learner,
    driver: EpisodeDriver,
    *,
    rollout_id,
    seed,
    hold_return=None,
    deterministic=False,
    phase="train",
    episode_weight=None,
):
    """Collect one whole episode. HOLD control variates are supplied only at scoring."""
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    samples = []
    exit_was_accepted = False
    while (turn := driver.next_actor_turn()) is not None:
        if exit_was_accepted:
            raise ValueError("Driver returned another actor decision after persistent exit")
        intent, sample = decide(learner, turn, generator=generator, deterministic=deterministic)
        driver.dispatch(intent)
        exit_was_accepted = intent["route"] == "full_exit"
        if sample is not None:
            samples.append(sample)
    terminal = driver.terminal()
    return _record(
        learner, samples, terminal, rollout_id, phase, deterministic, hold_return, episode_weight
    )


def _record(learner, samples, terminal, rollout_id, phase, deterministic, hold_return, episode_weight):
    eligible = bool(not deterministic and terminal["terminal_known"] and terminal["all_invariants"])
    result = dict(
        learner_metadata=dict(
            on_policy_eligible=eligible,
            actual_sampled_policy=not deterministic,
            full_episode_known=bool(terminal["terminal_known"]),
        ),
        learner_samples=samples,
    )
    record = dict(
        rollout_id=str(rollout_id),
        phase=phase,
        profile=learner.profile,
        aux_enabled=True,
        mode="center" if deterministic else "sampled_hybrid",
        on_policy_eligible=eligible,
        completed_episode=terminal.get("completed_episode", True),
        terminal_known=bool(terminal["terminal_known"]),
        all_invariants=bool(terminal["all_invariants"]),
        return_value=terminal["return_value"],
        hold_return=hold_return,
        policy_version=learner.policy_version,
        critic_version=learner.critic_version,
        zeta_version=learner.zeta_version,
        critic_target_convention=learner.critic_target_convention,
        result_inline=result,
    )
    if episode_weight is not None:
        record["episode_weight"] = episode_weight
    return record


def replay_episode(
    learner,
    adapter,
    events,
    *,
    rollout_id,
    seed,
    product_scales=None,
    panels=None,
    sessions=(),
    frame_builder=None,
    observation_builder=None,
    invariant_check=None,
    scale_provider=None,
    hold_return=None,
    deterministic=False,
    phase="train",
    episode_weight=None,
):
    """Run the same policy through the common event tape and its live Decimal account.

    Defaults rebuild portfolio facts and decisions from the live ledger, build
    C6/J observations, bind the F1 units, and reconcile the terminal ledger.
    For the packaged 588080 product day, let sample be hedging/core/examples
    and checks the external workbench research_checks directory:

        from hedging.core import load_frames, ReplayAdapter
        from hedging.data import events_with_frames
        from hedging.j.learner import HeadwiseLearner
        rid = 'HDREQ1:train:588080:H00:20240314:00011'
        opening = next(f for f in load_frames(sample/'historical_frames.jsonl.gz')
                       if f.request_id == rid and f.asof.startswith('2024-03-14T10:14:02'))
        events = events_with_frames(sample/'588080_20240314_events.jsonl.gz',
                                    sample/'588080_20240314_market_frames.jsonl.gz')
        learner = HeadwiseLearner.restore(checks/'hd_j_headwise_learning_20261121/checkpoints/M3/post_train8.pt')
        inputs = checks/'hd_j194_inputs_20261120'
        record, trace = replay_episode(learner, ReplayAdapter.from_frame(opening), events,
            product_scales=inputs/'engineering_scales_by_product.json', panels=inputs/'feature_panels',
            sessions=['2024-03-14'], rollout_id=rid, seed=11, deterministic=True)

    Read 'score' in trace for the cash/marked terminal breakdown. Only
    stochastic complete trajectories can enter a subsequent PPO update.
    """
    from ..core import DecisionAction, OrderIntent, audit_episode, rebase_frame, replay_events

    if frame_builder is None:
        frame_builder = rebase_frame
    if observation_builder is None:
        from .live_observation import HistoricalObservation

        if product_scales is None:
            raise ValueError("Supply the frozen product scale register or a custom observation builder")
        observation_builder = HistoricalObservation(
            adapter.frame,
            product_scales=product_scales,
            profile=learner.profile,
            panels=panels,
            sessions=sessions,
        )
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    samples = []

    def policy(frame):
        turn = DecisionTurn(
            frame, observation_builder(frame), scale_provider(frame) if scale_provider else None
        )
        intent, sample = decide(learner, turn, generator=generator, deterministic=deterministic)
        if sample is not None:
            samples.append(sample)
        positions = {leg["contract_id"]: leg["quantity"] for leg in frame.assembled["snapshot"]["legs"]}
        orders = []
        for cid, change in intent["orders"]:
            inventory = positions[cid]
            if change > 0:
                action = "buy_close" if inventory < 0 else "buy_open"
            else:
                action = "sell_close" if inventory > 0 else "sell_open"
            orders.append(OrderIntent(cid, action, abs(change)))
            positions[cid] += change
        return DecisionAction(tuple(orders), close_only=intent["route"] == "full_exit")

    replay = replay_events(adapter, events, frame_builder=frame_builder, policy=policy)
    score = replay["score"] or {}
    known = bool(replay["complete"] and score.get("scorable"))
    terminal = dict(
        return_value=str(score["return"]) if known else None,
        terminal_known=known,
        completed_episode=bool(replay["complete"]),
        all_invariants=(
            audit_episode(replay)["passed"]
            if invariant_check is None
            else bool(invariant_check(replay, adapter.account))
        ),
    )
    record = _record(
        learner, samples, terminal, rollout_id, phase, deterministic, hold_return, episode_weight
    )
    return record, replay
