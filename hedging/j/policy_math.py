"""Joint hybrid PPO and complete-episode targets for the bounded J pilot.

This module has no market/account imports, learned normalizers, or optimizer
backpropagation. A sampled continue action keeps its score even if execution
later holds, rejects, or flattens. A forced environment action has no score.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING
import math
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

VERSION = "HD-J-M0-JOINT-PPO-MATH-20261120-v1"
OBJECTIVE_VERSION = "HD-OBJECTIVE-REWARD-J-HYBRID-ADDENDUM-v2"
LOG2 = math.log(2.0)
LOG2PI = math.log(2.0 * math.pi)


class UnknownTerminal(ValueError):
    """A selected incomplete return blocks the whole update, without dropping it."""


def _finite(values, name):
    if not torch.isfinite(values).all():
        raise ValueError(name + " contains NaN or Inf")


def transform_latent(latent: torch.Tensor) -> torch.Tensor:
    if latent.shape[-1] != 6:
        raise ValueError("Exactly six conditional controls are required")
    value = torch.tanh(latent)
    return torch.cat((value[..., :3], (value[..., 3:] + 1.0) / 2.0), dim=-1)


def log_abs_det_jacobian(latent: torch.Tensor) -> torch.Tensor:
    """Stable even when floating tanh rounds to an endpoint at large |x|."""
    if latent.shape[-1] != 6:
        raise ValueError("Expected six latent components")
    elementwise = 2.0 * (LOG2 - latent - F.softplus(-2.0 * latent))
    # Last three coordinates include a 1/2 affine scale.
    return elementwise.sum(dim=-1) - 3.0 * LOG2


def conditional_log_prob(mu: torch.Tensor, log_std: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
    """Density of the transformed action, with the saved latent held fixed."""
    if mu.shape[-1] != 6 or latent.shape[-1] != 6 or log_std.shape[-1] != 6:
        raise ValueError("Expected six components")
    standardized = (latent - mu) * torch.exp(-log_std)
    normal = (-0.5 * standardized.square() - log_std - 0.5 * LOG2PI).sum(dim=-1)
    return normal - log_abs_det_jacobian(latent)


def joint_log_prob(
    exit_logits: torch.Tensor,
    mu: torch.Tensor,
    log_std: torch.Tensor,
    branch_exit: torch.Tensor,
    latent: torch.Tensor | None,
) -> torch.Tensor:
    """Return one log density per row; exits never read conditional parameters.

    Inputs may be a single 6-vector or [N,6]. branch_exit=True means full_exit.
    Exit rows may contain arbitrary/NaN latent placeholders: they are not
    evaluated. This prevents an absent conditional action becoming a score.
    """
    logits = exit_logits.reshape(-1)
    branches = torch.as_tensor(branch_exit, device=logits.device, dtype=torch.bool).reshape(-1)
    if branches.numel() != logits.numel():
        raise ValueError("Branch/logit row count mismatch")
    _finite(logits, "exit logits")
    out = torch.where(branches, F.logsigmoid(logits), F.logsigmoid(-logits))
    cont = ~branches
    if cont.any():
        if latent is None:
            raise ValueError("Continue requires a saved latent action")
        means = mu.reshape(-1, 6)
        scales = log_std.reshape(-1, 6)
        if scales.shape[0] == 1 and means.shape[0] > 1:
            scales = scales.expand_as(means)
        latent_rows = latent.reshape(-1, 6)
        if means.shape[0] != logits.numel() or latent_rows.shape[0] != logits.numel():
            raise ValueError("Conditional row count mismatch")
        for label, values in (
            ("means", means[cont]),
            ("log std", scales[cont]),
            ("latent", latent_rows[cont]),
        ):
            _finite(values, label)
        cond = conditional_log_prob(means[cont], scales[cont], latent_rows[cont])
        out = out.clone()
        out[cont] = out[cont] + cond
    _finite(out, "joint log probability")
    return out


@torch.no_grad()
def sample_action(
    exit_logits: torch.Tensor, mu: torch.Tensor, log_std: torch.Tensor, generator: torch.Generator
) -> dict:
    """Sample one raw hybrid action and save exact density inputs for PPO."""
    logits = exit_logits.reshape(-1)
    if logits.numel() != 1 or mu.numel() != 6 or log_std.numel() != 6:
        raise ValueError("sample_action operates on one observation at a time")
    _finite(logits, "exit logits")
    prob = torch.sigmoid(logits)[0]
    branch = bool(torch.rand((), generator=generator, device=logits.device, dtype=logits.dtype) < prob)
    branch_logp = float(F.logsigmoid(logits if branch else -logits)[0])
    record = dict(
        branch="full_exit" if branch else "continue",
        branch_exit=branch,
        exit_probability=float(prob),
        branch_log_prob=branch_logp,
        latent=None,
        controls=None,
        conditional_log_prob=None,
        log_prob=branch_logp,
        joint_log_prob=branch_logp,
        continuous_density_evaluated=False,
        raw_action=dict(branch="full_exit", controls=None),
    )
    if not branch:
        mean, scale = mu.reshape(6), log_std.reshape(6)
        _finite(mean, "means")
        _finite(scale, "log std")
        x = mean + torch.exp(scale) * torch.randn(
            (6,), generator=generator, device=mean.device, dtype=mean.dtype
        )
        controls = transform_latent(x)
        conditional = float(conditional_log_prob(mean, scale, x))
        joint = branch_logp + conditional
        record.update(
            latent=x.tolist(),
            controls=controls.tolist(),
            conditional_log_prob=conditional,
            log_prob=joint,
            joint_log_prob=joint,
            continuous_density_evaluated=True,
            raw_action=dict(branch="continue", controls=controls.tolist()),
            rounded_control_endpoint=bool(
                ((controls[:3].abs() == 1).any() | ((controls[3:] == 0) | (controls[3:] == 1)).any())
            ),
        )
    return record


def _lengths(episode_lengths: Sequence[int], rows: int) -> tuple[int, ...]:
    lens = tuple(episode_lengths)
    if not lens or any(type(n) is not int or n < 0 for n in lens) or sum(lens) != rows:
        raise ValueError("Lengths must include every selected episode, including zero-action episodes")
    return lens


def ppo_actor_loss(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    episode_lengths: Sequence[int],
    clip: float = 0.1,
) -> torch.Tensor:
    """Mean over episodes, sum over real actor decisions within each episode."""
    if not 0 < clip < 1:
        raise ValueError("PPO clip must lie in (0,1)")
    new, old, adv = (v.reshape(-1) for v in (new_log_probs, old_log_probs, advantages))
    if not (len(new) == len(old) == len(adv)):
        raise ValueError("Actor row mismatch")
    lens = _lengths(episode_lengths, len(new))
    ratio = torch.exp(new - old.detach())
    _finite(ratio, "probability ratios")
    # No advantage normalization, no decision-count or duration normalization.
    objective = torch.minimum(
        ratio * adv.detach(), torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv.detach()
    )
    return -objective.sum() / len(lens)


def mc_actor_loss(
    log_probs: torch.Tensor, advantages: torch.Tensor, episode_lengths: Sequence[int]
) -> torch.Tensor:
    logp, adv = log_probs.reshape(-1), advantages.reshape(-1)
    if len(logp) != len(adv):
        raise ValueError("Actor row mismatch")
    lens = _lengths(episode_lengths, len(logp))
    return -(logp * adv.detach()).sum() / len(lens)


def critic_loss(
    values: torch.Tensor, targets: torch.Tensor, episode_lengths: Sequence[int]
) -> torch.Tensor:
    """Each selected episode has weight 1/B; its positive T rows have 1/T."""
    value, target = values.reshape(-1), targets.reshape(-1)
    if len(value) != len(target):
        raise ValueError("Critic row mismatch")
    lens = _lengths(episode_lengths, len(value))
    terms, pos = [], 0
    for count in lens:
        if count:
            terms.append(
                (value[pos : pos + count] - target[pos : pos + count].detach()).square().mean()
            )
        pos += count
    return sum(terms, value.sum() * 0.0) / len(lens)


def joint_kl(
    old_logits: torch.Tensor,
    old_mu: torch.Tensor,
    old_log_std: torch.Tensor,
    new_logits: torch.Tensor,
    new_mu: torch.Tensor,
    new_log_std: torch.Tensor,
) -> torch.Tensor:
    """Exact KL(old||new), independent of the shared invertible transform.

    KL(branches) + P_old(continue)*KL(old conditional Gaussian||new).
    This is one value per current observation, with no sampled-action estimator.
    """
    old_l, new_l = old_logits.reshape(-1), new_logits.reshape(-1)
    p = torch.sigmoid(old_l)
    branch = p * (F.logsigmoid(old_l) - F.logsigmoid(new_l))
    branch += (1.0 - p) * (F.logsigmoid(-old_l) - F.logsigmoid(-new_l))
    om, nm = old_mu.reshape(-1, 6), new_mu.reshape(-1, 6)
    os, ns = old_log_std.reshape(-1, 6), new_log_std.reshape(-1, 6)
    gaussian = (
        ns - os + 0.5 * (torch.exp(2.0 * (os - ns)) + (om - nm).square() * torch.exp(-2.0 * ns) - 1.0)
    ).sum(dim=-1)
    return branch + (1.0 - p) * gaussian


def branch_entropy(exit_logits: torch.Tensor) -> torch.Tensor:
    logits = exit_logits.reshape(-1)
    p = torch.sigmoid(logits)
    return -p * F.logsigmoid(logits) - (1.0 - p) * F.logsigmoid(-logits)


def _returns(values):
    out = []
    for i, value in enumerate(values):
        if value is None or isinstance(value, bool):
            raise UnknownTerminal(f"Incomplete terminal at selected draw {i}")
        parsed = float(value)
        if not math.isfinite(parsed):
            raise UnknownTerminal(f"Nonfinite terminal at selected draw {i}")
        out.append(parsed)
    if not out:
        raise ValueError("Empty complete-episode batch")
    return tuple(out)


def empirical_quantile(
    losses: Sequence[float], alpha: float = 0.95, weights: Sequence[float] | None = None
) -> float:
    values = _returns(losses)
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0,1)")
    if weights is None:
        rank = int((Decimal(str(alpha)) * len(values)).to_integral_value(rounding=ROUND_CEILING))
        return sorted(values)[rank - 1]
    if len(weights) != len(values):
        raise ValueError("Loss/weight count mismatch")
    pairs = []
    for loss, weight in zip(values, weights):
        if not math.isfinite(float(weight)) or float(weight) < 0:
            raise ValueError("Weights must be finite nonnegative")
        pairs.append((loss, Decimal(str(weight))))
    total = sum((w for _, w in pairs), Decimal(0))
    if total <= 0:
        raise ValueError("Positive weight mass required")
    threshold = Decimal(str(alpha)) * total
    cumulative = Decimal(0)
    for loss, weight in sorted(pairs, key=lambda row: row[0]):
        cumulative += weight
        if cumulative >= threshold:
            return loss
    raise AssertionError("Valid quantile not reached")


def empirical_cvar(
    losses: Sequence[float], alpha: float = 0.95, weights: Sequence[float] | None = None
) -> dict:
    values = _returns(losses)
    zeta = empirical_quantile(values, alpha, weights)
    masses = (
        tuple(1.0 / len(values) for _ in values)
        if weights is None
        else tuple(float(w) / math.fsum(map(float, weights)) for w in weights)
    )
    excess = math.fsum(w * max(loss - zeta, 0.0) for loss, w in zip(values, masses))
    return dict(
        zeta=zeta,
        value=zeta + excess / (1.0 - alpha),
        mean_loss=math.fsum(w * loss for loss, w in zip(values, masses)),
        alpha=alpha,
        losses_floored_at_zero=False,
        quantile_rule="inf{x:CDF(x)>=alpha}",
        ties_rule="zeta_plus_weighted_excess",
        weighting="equal_per_q_sampled_draw" if weights is None else "explicit_mass_once",
    )


def terminal_utilities(
    returns: Sequence[float], zeta: float, *, alpha=0.95, beta=1.0, chi=0.0
) -> np.ndarray:
    values = np.asarray(_returns(returns), dtype=np.float64)
    if zeta is None or not math.isfinite(float(zeta)):
        raise UnknownTerminal("Frozen zeta is unavailable")
    if not 0 < alpha < 1 or beta < 0 or chi != 0:
        raise ValueError("This main contract requires alpha in (0,1), beta>=0, chi=0")
    losses = -values
    out = values - float(beta) * (float(zeta) + np.maximum(losses - float(zeta), 0.0) / (1.0 - alpha))
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite terminal utility")
    return out


@dataclass(frozen=True)
class FrozenTargets:
    """A batch's immutable objective and old-critic targets, outside autograd."""

    zeta: float
    zeta_version: str
    episode_returns: tuple[float, ...]
    episode_lengths: tuple[int, ...]
    episode_utilities: tuple[float, ...]
    row_targets: tuple[float, ...]
    old_values: tuple[float, ...]
    advantages: tuple[float, ...]
    objective_version: str = OBJECTIVE_VERSION


def freeze_batch_targets(
    returns: Sequence[float],
    old_values: Sequence[float],
    episode_lengths: Sequence[int],
    zeta: float,
    zeta_version="unspecified",
) -> FrozenTargets:
    values = _returns(returns)
    old = tuple(float(x) for x in old_values)
    lens = _lengths(episode_lengths, len(old))
    if len(lens) != len(values) or not all(math.isfinite(x) for x in old):
        raise ValueError("Returns, lengths and old-critic rows mismatch")
    utilities = tuple(map(float, terminal_utilities(values, zeta)))
    rows = tuple(u for count, u in zip(lens, utilities) for _ in range(count))
    return FrozenTargets(
        float(zeta),
        str(zeta_version),
        values,
        lens,
        utilities,
        rows,
        old,
        tuple(u - v for u, v in zip(rows, old)),
    )


def batch_gate(returns: Sequence[float | None], selected_ids: Sequence[str] | None = None) -> dict:
    identities = list(range(len(returns))) if selected_ids is None else list(selected_ids)
    if len(identities) != len(returns):
        raise ValueError("Selected identities count mismatch")
    bad = [
        identities[i]
        for i, x in enumerate(returns)
        if x is None or isinstance(x, bool) or not math.isfinite(float(x))
    ]
    passed = len(returns) > 0 and not bad
    return dict(
        passed=passed,
        actor_update=passed,
        critic_update=passed,
        zeta_update=passed,
        selected_ids=identities,
        retained_ids=identities,
        unknown_terminal_ids=bad,
        dropped_ids=[],
        replacement_ids=[],
        reason=(
            None
            if passed
            else ("empty_batch" if not len(returns) else "unknown_terminal_blocks_entire_batch")
        ),
    )


def next_zeta(returns: Sequence[float], alpha: float = 0.95) -> float:
    """Call only after all current batch actor/critic target use has finished."""
    return empirical_quantile(tuple(-r for r in _returns(returns)), alpha)
