"""Weighted complete-episode hybrid PPO on packed current observations.

This module never launches market replay. Independent HOLD is a target-only
control variate. Its future utility never enters either network's observation.
"""

from copy import deepcopy
from dataclasses import asdict
import gzip
import json
import math
from pathlib import Path
from time import perf_counter

from .actor import E, HeadwiseActor, HeadwiseCritic, torch, np, ENCODER_VERSION, PROBABILITY_VERSION
from .specs import candidate_spec
from . import probability as P

VERSION = "HD-J-HEADWISE-WEIGHTED-FULL-MC-LEARNER-20261121-v1"
DEFAULT_CONFIG = dict(
    model_seed=20261121,
    init_candidate="A",
    actor_lr=0.0003,
    critic_lr=0.0003,
    actor_epochs=4,
    critic_epochs=4,
    ppo_clip=0.1,
    grad_norm_clip=0.5,
    joint_KL_stop=0.01,
    alpha=0.95,
    beta=1.0,
    gamma=1.0,
    chi=0.0,
    risk_centered_prior=True,
    use_hold_control_variate=True,
    initial_batch_size=None,
    batch_size=None,
    warm_actor_checkpoint=candidate_spec("A")["warm_checkpoint"],
)


def read(path):
    path = Path(path)
    with (
        gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open(encoding="utf-8")
    ) as h:
        return json.load(h)


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def tensor(values):
    return torch.as_tensor(values, dtype=torch.float64)


def parameters(module):
    return torch.cat([p.detach().reshape(-1) for p in module.parameters()])


def finite_model(module):
    return all(bool(torch.isfinite(p).all()) for p in module.parameters())


class HeadwiseLearner:
    @classmethod
    def fresh(cls, config=None, profile="M3"):
        """Start reproducibly without the original warm exit-head checkpoint.

        The registered six-dimensional prior and raw risk-centered means are
        preserved. The exit head starts at the original new-network prior.
        Its weights have not undergone the historical M0 pretraining.
        """
        obj = cls(config, profile, _load_warm=False)
        obj.actor_migration = dict(
            source="fresh_seeded_headwise",
            seed=obj.config["model_seed"],
            warm_exit_head=False,
            native_exit_prior=0.001,
            headwise_candidate=obj.config["init_candidate"],
        )
        obj.actor.initialization = deepcopy(obj.actor_migration)
        return obj

    def __init__(self, config=None, profile="M0", *, _load_warm=True):
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        self.profile = profile
        c = self.config
        if (c["alpha"], c["beta"], c["gamma"], c["chi"]) != (0.95, 1.0, 1.0, 0.0):
            raise ValueError("Retain alpha.95 beta1 gamma1 chi0")
        if not c["risk_centered_prior"]:
            raise ValueError("Registered risk-relative parameterization required")
        torch.manual_seed(c["model_seed"])
        self.actor = HeadwiseActor(profile=profile, init_candidate=c["init_candidate"])
        self.critic = HeadwiseCritic(profile=profile)
        self.actor_migration = None
        if _load_warm:
            if not c["warm_actor_checkpoint"]:
                raise ValueError(
                    "Pass a warm_actor_checkpoint path or restore a retained HeadwiseLearner checkpoint."
                )
            self.actor_migration = self.actor.initialize_from_checkpoint(
                torch.load(c["warm_actor_checkpoint"], map_location="cpu", weights_only=False)
            )
        # Its target is a new residual-utility convention, so no old critic fit.
        with torch.no_grad():
            self.critic.base.head.weight.zero_()
            self.critic.base.head.bias.zero_()
            self.critic.optimizer_residual[-1].weight.zero_()
            self.critic.optimizer_residual[-1].bias.zero_()
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=c["actor_lr"])
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=c["critic_lr"])
        self.policy_version = 0
        self.critic_version = 0
        self.zeta = None
        self.zeta_version = None
        self.critic_target_convention = (
            "delta_utility_vs_independent_HOLD" if c["use_hold_control_variate"] else "raw_utility"
        )
        if {id(p) for p in self.actor.parameters()} & {id(p) for p in self.critic.parameters()}:
            raise AssertionError("Actor and critic cannot share trainable parameters")

    def checkpoint(self, path, stage):
        value = dict(
            version=VERSION,
            stage=stage,
            profile=self.profile,
            config=deepcopy(self.config),
            encoder_version=ENCODER_VERSION,
            probability_version=PROBABILITY_VERSION,
            weighted_math_version=P.VERSION,
            headwise_initialization_spec=candidate_spec(self.config["init_candidate"]),
            actor=self.actor.state_dict(),
            critic=self.critic.state_dict(),
            actor_opt=self.actor_opt.state_dict(),
            critic_opt=self.critic_opt.state_dict(),
            policy_version=self.policy_version,
            critic_version=self.critic_version,
            zeta=self.zeta,
            zeta_version=self.zeta_version,
            actor_migration=deepcopy(self.actor_migration),
            critic_target_convention=self.critic_target_convention,
            torch_rng_state=torch.get_rng_state(),
            numpy_rng_state=np.random.get_state(),
            weighted_objective="episode-sum actor, episode-mean critic; declared masses once",
            initialization_is_not_learning=True,
        )
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".writing")
        torch.save(value, temporary)
        temporary.replace(path)
        return value

    @classmethod
    def restore(cls, path):
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if saved["version"] != VERSION or saved["weighted_math_version"] != P.VERSION:
            raise ValueError("Unknown headwise learner checkpoint")
        obj = cls(saved["config"], saved["profile"], _load_warm=False)
        obj.actor.load_state_dict(saved["actor"], strict=True)
        obj.critic.load_state_dict(saved["critic"], strict=True)
        obj.actor_opt.load_state_dict(saved["actor_opt"])
        obj.critic_opt.load_state_dict(saved["critic_opt"])
        for key in ("policy_version", "critic_version", "zeta", "zeta_version", "actor_migration"):
            setattr(obj, key, saved[key])
        obj.actor.initialization = deepcopy(obj.actor_migration)
        if obj.critic_target_convention != saved["critic_target_convention"]:
            raise ValueError("Critic target differs")
        torch.set_rng_state(saved["torch_rng_state"])
        np.random.set_state(saved["numpy_rng_state"])
        return obj

    def init_critic(self, records, *, episode_weights=None):
        return init_critic(self, records, episode_weights=episode_weights)

    def update_batch(self, records, stage, *, episode_weights=None, write_path=None):
        return update_batch(
            self, records, stage, episode_weights=episode_weights, write_path=write_path
        )


def _same_state(a, b):
    if a is b:
        return True
    if isinstance(a, E.EffectiveEncodedObservation) and isinstance(b, E.EffectiveEncodedObservation):
        return (
            a.profile == b.profile
            and a.version == b.version
            and np.array_equal(a.global_values, b.global_values)
            and all(
                np.array_equal(a.rows[k], b.rows[k]) and np.array_equal(a.row_masks[k], b.row_masks[k])
                for k in a.rows
            )
        )
    return a == b


def observation_for(sample, result):
    if sample.get("observation_inline") is not None:
        observation = sample["observation_inline"]
    elif "observation_pack_index" in sample:
        observation = result["observation_pack"][int(sample["observation_pack_index"])]
    else:
        observation = read(sample["observation_path"])
    if (
        not isinstance(observation, dict)
        or "actor_state" not in observation
        or "critic_state" not in observation
    ):
        raise ValueError("A packed current actor/critic observation envelope is required")
    if not _same_state(observation["actor_state"], observation["critic_state"]):
        raise ValueError("Actor and critic current states differ")
    return observation["actor_state"]


def _flag(sample):
    action = sample["sampled_action"]
    flag = sample["continuous_action_effective"]
    if bool(flag) != bool(action["continuous_action_effective"]):
        raise ValueError("Saved effectiveness copies differ")
    return bool(flag)


def batch_data(learner, records, *, episode_weights=None, require_old_values=True):
    records = [read(r) if isinstance(r, (str, Path)) else r for r in records]
    for r in records:
        if (
            not isinstance(r.get("phase"), str)
            or r["phase"].startswith("diagnostic")
            or r.get("aux_enabled") is not True
            or r.get("mode") != "sampled_hybrid"
            or r.get("on_policy_eligible") is not True
        ):
            raise ValueError("Only actual auxiliary-on sampled-hybrid training records enter updates")
        if any(r.get(k) is not True for k in ("all_invariants", "completed_episode", "terminal_known")):
            raise ValueError("Whole selected batch needs known complete terminal and all invariants")
        if (
            r["profile"] != learner.profile
            or r["policy_version"] != learner.policy_version
            or r["critic_version"] != learner.critic_version
        ):
            raise ValueError("On-policy model/profile version mismatch")
        if (
            r["zeta_version"] != learner.zeta_version
            or r["critic_target_convention"] != learner.critic_target_convention
        ):
            raise ValueError("Frozen-zeta or critic target mismatch")
    ids = [r.get("rollout_id", str(i)) for i, r in enumerate(records)]
    returns = [r.get("return_value") for r in records]
    holds = [r.get("hold_return") for r in records]
    gate = P.batch_gate(returns, ids)
    hold_gate = (
        P.batch_gate(holds, ids) if learner.config["use_hold_control_variate"] else dict(passed=True)
    )
    if not gate["passed"] or not hold_gate["passed"]:
        raise P.UnknownTerminal("Unknown policy/HOLD blocks the entire selected batch")
    declared = [
        r.get(
            "episode_weight",
            r.get("episode_objective_weight", (r.get("job") or {}).get("episode_weight")),
        )
        for r in records
    ]
    if episode_weights is None and any(w is not None for w in declared):
        if any(w is None for w in declared):
            raise ValueError("Partial episode-weight specification")
        episode_weights = declared
    if episode_weights is not None and all(w is not None for w in declared):
        given = P.validate_episode_weights([1] * len(records), episode_weights)
        if given != P.validate_episode_weights([1] * len(records), declared):
            raise ValueError("Explicit/record masses disagree")
    weights = P.validate_episode_weights([1] * len(records), episode_weights)
    rows = []
    encoded = []
    lengths = []
    for r in records:
        result = (
            r.get("result_inline") if r.get("result_inline") is not None else read(r["result_path"])
        )
        meta = result.get("learner_metadata", {})
        if any(
            meta.get(k) is not True
            for k in ("on_policy_eligible", "actual_sampled_policy", "full_episode_known")
        ):
            raise ValueError("Result does not establish actual sampled complete-policy data")
        samples = result["learner_samples"]
        lengths.append(len(samples))
        for sample in samples:
            if sample.get("on_policy_eligible") is not True:
                raise ValueError("Diagnostic action cannot be trained")
            if (
                any(sample[k] != r[k] for k in ("policy_version", "critic_version", "zeta_version"))
                or sample["frozen_zeta"] != learner.zeta
            ):
                raise ValueError("Sample model/zeta version mismatch")
            if sample["sampled_action"]["probability_version"] != PROBABILITY_VERSION:
                raise ValueError("Action density version differs")
            enc = E.encode_observation(observation_for(sample, result), learner.profile)
            if _flag(sample) != enc.continuous_action_effective:
                raise ValueError("Preaction flag mismatch")
            old = sample.get("old_delta_value", sample.get("old_value"))
            if require_old_values and (old is None or not math.isfinite(float(old))):
                raise ValueError("Saved old critic required")
            if (
                old is not None
                and sample.get("old_value") is not None
                and float(old) != float(sample["old_value"])
            ):
                raise ValueError("Old value aliases differ")
            rows.append(sample)
            encoded.append(enc)
    return dict(
        records=records,
        ids=ids,
        raw_returns_exact=returns,
        raw_hold_returns_exact=holds,
        returns=list(map(float, returns)),
        hold_returns=list(map(float, holds)) if learner.config["use_hold_control_variate"] else None,
        rows=rows,
        encoded=encoded,
        lengths=lengths,
        weights=weights,
        weights_arg=episode_weights,
        gate=gate,
    )


def freeze_targets(learner, data):
    if learner.zeta is None:
        raise ValueError("Initialize old zeta/critic first")
    policy = P.terminal_utilities(data["returns"], learner.zeta)
    hold = (
        P.terminal_utilities(data["hold_returns"], learner.zeta)
        if learner.config["use_hold_control_variate"]
        else np.zeros(len(policy))
    )
    delta = policy - hold
    old_delta = [float(r.get("old_delta_value", r.get("old_value"))) for r in data["rows"]]
    row_hold = [float(u) for n, u in zip(data["lengths"], hold) for _ in range(n)]
    old_total = [value + base for value, base in zip(old_delta, row_hold)]
    actor = P.freeze_batch_targets(
        data["returns"], old_total, data["lengths"], learner.zeta, learner.zeta_version
    )
    return dict(
        actor=actor,
        policy_utilities=policy.tolist(),
        hold_utilities=hold.tolist(),
        delta_utilities=delta.tolist(),
        old_delta_values=old_delta,
        old_total_values=old_total,
        row_hold_utilities=row_hold,
        row_delta_targets=[float(u) for n, u in zip(data["lengths"], delta) for _ in range(n)],
        zeta=learner.zeta,
        zeta_version=learner.zeta_version,
    )


def fit_critic(learner, data, delta_utilities):
    before = parameters(learner.critic).clone()
    if not data["rows"]:
        return dict(epochs=0, parameter_delta=0.0, zero_decisions=True)
    targets = tensor([float(u) for n, u in zip(data["lengths"], delta_utilities) for _ in range(n)])
    losses = []
    norms = []
    for _ in range(learner.config["critic_epochs"]):
        learner.critic_opt.zero_grad(set_to_none=True)
        values = learner.critic(data["encoded"], learner.zeta)
        loss = P.critic_loss(values, targets, data["lengths"], episode_weights=data["weights_arg"])
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite critic loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            learner.critic.parameters(), learner.config["grad_norm_clip"], error_if_nonfinite=True
        )
        learner.critic_opt.step()
        losses.append(float(loss.detach()))
        norms.append(float(norm))
        if not finite_model(learner.critic):
            raise ValueError("Nonfinite critic parameters")
    with torch.no_grad():
        post = float(
            P.critic_loss(
                learner.critic(data["encoded"], learner.zeta),
                targets,
                data["lengths"],
                episode_weights=data["weights_arg"],
            )
        )
    learner.critic_version += 1
    return dict(
        epochs=len(losses),
        losses=losses,
        gradient_norms=norms,
        post_fit_loss=post,
        parameter_delta=float(torch.linalg.vector_norm(parameters(learner.critic) - before)),
        objective="sum episode mass * mean squared error within episode; zero-length contributes zero",
    )


def init_critic(learner, records, *, episode_weights=None):
    if learner.zeta is not None:
        raise ValueError("Already initialized")
    if (
        learner.config["initial_batch_size"] is not None
        and len(records) != learner.config["initial_batch_size"]
    ):
        raise ValueError("Initial budget size differs")
    start = perf_counter()
    data = batch_data(learner, records, episode_weights=episode_weights, require_old_values=False)
    before = parameters(learner.actor).clone()
    learner.zeta = P.next_zeta(data["returns"], learner.config["alpha"], data["weights_arg"])
    learner.zeta_version = "initial_complete_weighted_batch"
    policy = P.terminal_utilities(data["returns"], learner.zeta)
    hold = (
        P.terminal_utilities(data["hold_returns"], learner.zeta)
        if learner.config["use_hold_control_variate"]
        else np.zeros(len(policy))
    )
    critic = fit_critic(learner, data, (policy - hold).tolist())
    if not torch.equal(before, parameters(learner.actor)):
        raise AssertionError("Critic initialization changed actor")
    return dict(
        version=VERSION,
        stage="init_critic",
        selected_ids=data["ids"],
        episode_lengths=data["lengths"],
        episode_weights=data["weights"],
        raw_policy_returns=data["returns"],
        raw_hold_returns=data["hold_returns"],
        zeta=learner.zeta,
        zeta_version=learner.zeta_version,
        zeta_source="weighted raw policy losses only",
        actor_updated=False,
        policy_version=learner.policy_version,
        critic=critic,
        zero_action_episodes_retained=True,
        self_normalized=False,
        q_multiplied_again=False,
        elapsed_seconds=perf_counter() - start,
    )


def update_batch(learner, records, stage, *, episode_weights=None, write_path=None):
    if learner.config["batch_size"] is not None and len(records) != learner.config["batch_size"]:
        raise ValueError("Update budget size differs")
    start = perf_counter()
    data = batch_data(learner, records, episode_weights=episode_weights)
    target = freeze_targets(learner, data)
    rows = data["rows"]
    lengths = data["lengths"]
    weights = data["weights_arg"]
    before = parameters(learner.actor).clone()
    critic_before = parameters(learner.critic).clone()
    old_logp = tensor([r["sampled_action"]["log_prob"] for r in rows])
    branches = torch.tensor([r["sampled_action"]["branch_exit"] for r in rows], dtype=torch.bool)
    latent = tensor([r["sampled_action"]["latent"] or [0.0] * 6 for r in rows]).reshape(-1, 6)
    flags = torch.tensor([_flag(r) for r in rows], dtype=torch.bool)
    old_logit = tensor([r["old_exit_logit"] for r in rows])
    old_mu = tensor([r["old_mu"] for r in rows]).reshape(-1, 6)
    old_std = tensor([r["old_log_std"] for r in rows]).reshape(-1, 6)
    epochs = []
    stopped = False
    if rows:
        anchor = learner.actor.anchor_means(data["encoded"]).detach()
        for epoch in range(learner.config["actor_epochs"]):
            learner.actor_opt.zero_grad(set_to_none=True)
            logit, mu, std = learner.actor(data["encoded"], anchor_mu=anchor)
            logp = P.joint_log_prob(logit, mu, std, branches, latent, continuous_action_effective=flags)
            difference = float((logp.detach() - old_logp).abs().max())
            if epoch == 0 and difference > 1e-10:
                raise ValueError("Policy/effectiveness differs from frozen collector")
            loss = P.ppo_actor_loss(
                logp,
                old_logp,
                tensor(target["actor"].advantages),
                lengths,
                clip=learner.config["ppo_clip"],
                episode_weights=weights,
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite actor loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                learner.actor.parameters(), learner.config["grad_norm_clip"], error_if_nonfinite=True
            )
            learner.actor_opt.step()
            if not finite_model(learner.actor):
                raise ValueError("Nonfinite actor parameters")
            with torch.no_grad():
                nl, nm, ns = learner.actor(data["encoded"], anchor_mu=anchor)
                kl = float(
                    P.weighted_state_mean(
                        P.joint_kl(
                            old_logit, old_mu, old_std, nl, nm, ns, continuous_action_effective=flags
                        ),
                        lengths,
                        weights,
                    )
                )
                entropy = float(P.weighted_state_mean(P.branch_entropy(nl), lengths, weights))
            epochs.append(
                dict(
                    epoch=epoch,
                    loss=float(loss.detach()),
                    gradient_norm=float(norm),
                    joint_KL=kl,
                    branch_entropy=entropy,
                    pre_epoch_max_logprob_difference=difference,
                )
            )
            if kl > learner.config["joint_KL_stop"]:
                stopped = True
                break
        learner.policy_version += 1
    if not torch.equal(critic_before, parameters(learner.critic)):
        raise AssertionError("Actor changed critic")
    critic = fit_critic(learner, data, target["delta_utilities"])
    old_zeta = learner.zeta
    old_version = learner.zeta_version
    learner.zeta = P.next_zeta(data["returns"], learner.config["alpha"], weights)
    learner.zeta_version = stage + "_next"
    result = dict(
        version=VERSION,
        stage=stage,
        profile=learner.profile,
        batch_size=len(records),
        selected_ids=data["ids"],
        selected_ids_retained=data["ids"],
        dropped_ids=[],
        replacement_ids=[],
        episode_lengths=lengths,
        episode_weights=data["weights"],
        raw_policy_returns_exact=data["raw_returns_exact"],
        raw_hold_returns_exact=data["raw_hold_returns_exact"],
        returns=data["returns"],
        hold_returns=data["hold_returns"],
        frozen_targets=asdict(target["actor"]),
        frozen_effective_targets={k: v for k, v in target.items() if k != "actor"},
        actor_epochs=epochs,
        actor_epochs_completed=len(epochs),
        KL_stop_triggered=stopped,
        actor_parameter_delta=float(torch.linalg.vector_norm(parameters(learner.actor) - before)),
        critic=critic,
        used_zeta=old_zeta,
        used_zeta_version=old_version,
        next_zeta=learner.zeta,
        next_zeta_version=learner.zeta_version,
        zeta_updated_only_after_target_use=True,
        zeta_source="same episode masses on raw policy losses, never HOLD/delta utility",
        q_multiplied_again=False,
        self_normalized=False,
        advantage_normalization=False,
        duration_normalization=False,
        actor_objective="sum_i mass_i * sum_t PPO surrogate",
        critic_objective="sum_i mass_i * mean_t squared delta-utility error",
        KL_diagnostic="sum_i mass_i sum_t KL / sum_i mass_i length_i; uniform reduces to original pooled state mean",
        mean_R=P.weighted_mean(data["returns"], weights),
        mean_delta_utility=P.weighted_mean(target["delta_utilities"], weights),
        empirical_current_batch_CVaR=P.empirical_cvar(
            [-r for r in data["returns"]], learner.config["alpha"], weights
        ),
        zero_decision_episodes=sum(n == 0 for n in lengths),
        actor_baseline_recomputed_after_critic_update=False,
        HOLD_target_never_network_input=True,
        no_tail_stability_or_initialization_success_claim=True,
        finite_models=finite_model(learner.actor) and finite_model(learner.critic),
        elapsed_seconds=perf_counter() - start,
    )
    if write_path is not None:
        dump(write_path, result)
    return result
