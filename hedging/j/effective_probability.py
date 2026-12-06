"""Hybrid PPO probability on exogenously equivalent ineffective controls.

Only the six-dimensional conditional density is marginalized on a pre-action
input/quote/exact-zero-domain effectiveness flag. The branch remains scored.
Solved HOLD, integer HOLD and financial rejection must never set this flag.
"""

import torch
import torch.nn.functional as F
from . import policy_math as PM

VERSION = "HD-J-EXOGENOUS-EFFECTIVENESS-JOINT-PROBABILITY-20261120-v1"


def _flags(values, logits):
    flags = torch.as_tensor(values, dtype=torch.bool, device=logits.device).reshape(-1)
    if flags.numel() == 1 and logits.numel() > 1:
        flags = flags.expand(logits.numel())
    if flags.numel() != logits.numel():
        raise ValueError("Effectiveness flag row mismatch")
    return flags


def joint_log_prob(exit_logits, mu, log_std, branch_exit, latent, *, continuous_action_effective):
    logits = exit_logits.reshape(-1)
    flags = _flags(continuous_action_effective, logits)
    if bool(flags.all()):
        return PM.joint_log_prob(exit_logits, mu, log_std, branch_exit, latent)
    branches = torch.as_tensor(branch_exit, dtype=torch.bool, device=logits.device).reshape(-1)
    if branches.numel() != logits.numel():
        raise ValueError("Branch/logit row mismatch")
    PM._finite(logits, "exit logits")
    out = torch.where(branches, F.logsigmoid(logits), F.logsigmoid(-logits))
    means = mu.reshape(-1, 6)
    scales = log_std.reshape(-1, 6)
    if scales.shape[0] == 1 and means.shape[0] > 1:
        scales = scales.expand_as(means)
    if means.shape[0] != len(logits) or scales.shape[0] != len(logits):
        raise ValueError("Conditional parameter row mismatch")
    active = (~branches) & flags
    # Empty indexed sums provide an exact zero conditional gradient without
    # reading ignored NaN placeholders or multiplying them by zero.
    out = out + means[active].sum() * 0.0 + scales[active].sum() * 0.0
    if active.any():
        if latent is None:
            raise ValueError("Effective continue requires saved latent controls")
        saved = latent.reshape(-1, 6)
        if saved.shape[0] != len(logits):
            raise ValueError("Latent row mismatch")
        for label, v in (
            ("means", means[active]),
            ("log std", scales[active]),
            ("latent", saved[active]),
        ):
            PM._finite(v, label)
        out = out.clone()
        out[active] += PM.conditional_log_prob(means[active], scales[active], saved[active])
    PM._finite(out, "effective joint log probability")
    return out


@torch.no_grad()
def sample_action(exit_logits, mu, log_std, generator, *, continuous_action_effective):
    # Reuse the exact branch/latent random draws and transformed six controls.
    # Ineffective controls remain an auditable raw action, not a forced HOLD.
    record = PM.sample_action(exit_logits, mu, log_std, generator)
    flag = _flags(continuous_action_effective, exit_logits.reshape(-1))
    if flag.numel() != 1:
        raise ValueError("sample_action expects a single effectiveness flag")
    effective = bool(flag[0])
    record["probability_version"] = VERSION
    record["continuous_action_effective"] = effective
    record["effectiveness_source"] = (
        "frozen_preaction_readiness_quote_signature_and_exact_zero_domain_not_solver_result"
    )
    record["raw_full_joint_log_prob"] = record["joint_log_prob"]
    record["raw_conditional_log_prob"] = record["conditional_log_prob"]
    if not effective and not record["branch_exit"]:
        record["joint_log_prob"] = record["branch_log_prob"]
        record["log_prob"] = record["branch_log_prob"]
        record["conditional_log_prob"] = None
        record["continuous_density_evaluated"] = False
    record["probability_space"] = "branch_plus_transformed6_if_effective_continue_else_branch_only"
    return record


def joint_kl(
    old_logits, old_mu, old_log_std, new_logits, new_mu, new_log_std, *, continuous_action_effective
):
    old = old_logits.reshape(-1)
    new = new_logits.reshape(-1)
    flags = _flags(continuous_action_effective, old)
    if bool(flags.all()):
        return PM.joint_kl(old_logits, old_mu, old_log_std, new_logits, new_mu, new_log_std)
    if old.shape != new.shape:
        raise ValueError("KL branch row mismatch")
    p = torch.sigmoid(old)
    out = p * (F.logsigmoid(old) - F.logsigmoid(new)) + (1 - p) * (
        F.logsigmoid(-old) - F.logsigmoid(-new)
    )
    om = old_mu.reshape(-1, 6)
    nm = new_mu.reshape(-1, 6)
    os = old_log_std.reshape(-1, 6)
    ns = new_log_std.reshape(-1, 6)
    if os.shape[0] == 1 and om.shape[0] > 1:
        os = os.expand_as(om)
    if ns.shape[0] == 1 and nm.shape[0] > 1:
        ns = ns.expand_as(nm)
    if flags.any():
        gaussian = (
            ns[flags]
            - os[flags]
            + 0.5
            * (
                torch.exp(2 * (os[flags] - ns[flags]))
                + (om[flags] - nm[flags]).square() * torch.exp(-2 * ns[flags])
                - 1
            )
        ).sum(dim=-1)
        out = out.clone()
        out[flags] += (1 - p[flags]) * gaussian
    PM._finite(out, "effective joint KL")
    return out


# Objective, complete-episode weighting, frozen MC targets and zeta updates are
# the accepted original functions, not alternate reward definitions.
transform_latent = PM.transform_latent
conditional_log_prob = PM.conditional_log_prob
log_abs_det_jacobian = PM.log_abs_det_jacobian
ppo_actor_loss = PM.ppo_actor_loss
mc_actor_loss = PM.mc_actor_loss
critic_loss = PM.critic_loss
branch_entropy = PM.branch_entropy
freeze_batch_targets = PM.freeze_batch_targets
terminal_utilities = PM.terminal_utilities
next_zeta = PM.next_zeta
batch_gate = PM.batch_gate
empirical_cvar = PM.empirical_cvar
empirical_quantile = PM.empirical_quantile
UnknownTerminal = PM.UnknownTerminal
FrozenTargets = PM.FrozenTargets
