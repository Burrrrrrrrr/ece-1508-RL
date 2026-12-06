"""Original action density plus explicit complete-episode probability masses."""

import math
from fractions import Fraction
import torch
from . import effective_probability as P

VERSION = "HD-J-WEIGHTED-FULL-MC-HYBRID-PPO-MATH-20261121-v1"
PROBABILITY_VERSION = P.VERSION
sample_action = P.sample_action
joint_log_prob = P.joint_log_prob
joint_kl = P.joint_kl
conditional_log_prob = P.conditional_log_prob
transform_latent = P.transform_latent
branch_entropy = P.branch_entropy
terminal_utilities = P.terminal_utilities
freeze_batch_targets = P.freeze_batch_targets
batch_gate = P.batch_gate
UnknownTerminal = P.UnknownTerminal


def validate_episode_weights(lengths, episode_weights=None):
    if not lengths or any(type(n) is not int or n < 0 for n in lengths):
        raise ValueError("All episode lengths, including zero, required")
    weights = (
        [1.0 / len(lengths)] * len(lengths)
        if episode_weights is None
        else [float(Fraction(str(w))) for w in episode_weights]
    )
    if len(weights) != len(lengths) or any(not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError("One finite nonnegative mass per selected episode required")
    if not math.isclose(math.fsum(weights), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("Declared episode masses must already sum to one; no self-normalization")
    return weights


def _reduce(values, lengths, weights, *, episode_mean=False):
    if sum(lengths) != values.numel():
        raise ValueError("Rows do not match complete episode lengths")
    w = validate_episode_weights(lengths, weights)
    at = 0
    answer = values.sum() * 0.0
    for n, mass in zip(lengths, w):
        if n:
            block = values[at : at + n]
            answer = answer + mass * (block.mean() if episode_mean else block.sum())
        at += n
    return answer


def ppo_actor_loss(
    new_log_probs, old_log_probs, advantages, episode_lengths, *, clip=0.1, episode_weights=None
):
    if episode_weights is None:
        return P.ppo_actor_loss(new_log_probs, old_log_probs, advantages, episode_lengths, clip=clip)
    if not 0 < clip < 1:
        raise ValueError("PPO clip must lie in (0,1)")
    new, old, adv = [v.reshape(-1) for v in (new_log_probs, old_log_probs, advantages)]
    ratio = torch.exp(new - old)
    surrogate = torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
    return -_reduce(surrogate, episode_lengths, episode_weights)


def mc_actor_loss(log_probs, advantages, episode_lengths, *, episode_weights=None):
    if episode_weights is None:
        return P.mc_actor_loss(log_probs, advantages, episode_lengths)
    return -_reduce(log_probs.reshape(-1) * advantages.reshape(-1), episode_lengths, episode_weights)


def critic_loss(values, targets, episode_lengths, *, episode_weights=None):
    if episode_weights is None:
        return P.critic_loss(values, targets, episode_lengths)
    return _reduce(
        (values.reshape(-1) - targets.reshape(-1)).square(),
        episode_lengths,
        episode_weights,
        episode_mean=True,
    )


def weighted_state_mean(values, lengths, episode_weights=None):
    """KL/entropy diagnostic only: weighted row sums / weighted row counts.

    With uniform episode masses this is the original pooled-state mean. It is
    not used to normalize the actor's complete-episode sum objective.
    """
    if episode_weights is None:
        return values.mean() if values.numel() else values.sum() * 0.0
    weights = validate_episode_weights(lengths, episode_weights)
    denominator = math.fsum(w * n for w, n in zip(weights, lengths))
    if not denominator:
        return values.sum() * 0.0
    return _reduce(values.reshape(-1), lengths, weights) / denominator


def weighted_mean(values, episode_weights=None):
    values = [float(x) for x in values]
    weights = validate_episode_weights([1] * len(values), episode_weights)
    if not all(math.isfinite(x) for x in values):
        raise ValueError("Finite raw values required")
    return math.fsum(w * x for w, x in zip(weights, values))


def empirical_quantile(losses, alpha=0.95, weights=None):
    values = [float(x) for x in losses]
    if not values or not all(math.isfinite(x) for x in values):
        raise ValueError("Finite complete raw losses required")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0,1)")
    if weights is None:
        return P.empirical_quantile(values, alpha)
    masses = validate_episode_weights([1] * len(values), weights)
    cumulative = 0.0
    for loss, mass in sorted(zip(values, masses), key=lambda item: item[0]):
        if not mass:
            continue
        cumulative = math.fsum((cumulative, mass))
        if cumulative >= alpha or math.isclose(cumulative, alpha, rel_tol=0.0, abs_tol=2e-14):
            return loss
    raise AssertionError("Validated probability mass did not reach alpha")


def empirical_cvar(losses, alpha=0.95, weights=None):
    values = [float(x) for x in losses]
    masses = validate_episode_weights([1] * len(values), weights)
    zeta = empirical_quantile(values, alpha, weights)
    return dict(
        zeta=zeta,
        value=zeta + math.fsum(w * max(v - zeta, 0.0) for w, v in zip(masses, values)) / (1 - alpha),
        mean_loss=weighted_mean(values, masses),
        alpha=alpha,
        losses_floored_at_zero=False,
        weights_used_once=masses,
        self_normalized=False,
    )


def next_zeta(returns, alpha=0.95, episode_weights=None):
    return empirical_quantile([-float(r) for r in returns], alpha, episode_weights)
