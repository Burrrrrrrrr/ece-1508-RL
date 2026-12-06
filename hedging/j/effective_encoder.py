"""Versioned optimizer-aware actor/critic with explicit legacy warm-start.

The accepted103-value common vector and all variable-row C6 market encodings
retain their meanings. A separate30-value current optimizer context is added;
zero-output residual heads preserve old outputs at the migration boundary.
"""

from copy import deepcopy
from dataclasses import dataclass
import math
import numpy as np
import torch
from torch import nn
from . import observation_encoder as LEGACY

VERSION = "HD-J-OPTIMIZER-CONTEXT-ENCODER-20261120-v1"
MODEL_VERSION = "HD-J-EFFECTIVE-HYBRID-ACTOR-CRITIC-20261120-v1"
NUMERIC_NAMES = (
    "risk_scale_delta",
    "risk_scale_gamma",
    "risk_scale_vega",
    "cost_scale",
    "stress_scale",
    "intervention_max",
    "stress_max",
    "margin_max",
    "epsilon",
)
FLAG_NAMES = (
    "ready",
    "risk_locked",
    "cost_locked",
    "freeze_core",
    "aux_enabled",
    "continuous_action_effective",
)
CONTEXT_WIDTH = 30
BASE_GLOBAL_WIDTH = LEGACY.GLOBAL_WIDTH
GLOBAL_WIDTH = BASE_GLOBAL_WIDTH + CONTEXT_WIDTH


PROFILE_ENCODER = LEGACY.ObservationEncoder(m0_only=False)


def _bit(value, name):
    if value not in (False, True, 0, 1):
        raise ValueError(name + " must be a boolean mask/flag")
    return float(value)


def context_vector(context):
    if not isinstance(context, dict) or tuple(context.get("numeric_names", ())) != NUMERIC_NAMES:
        raise ValueError("Explicit current optimizer numeric schema is required")
    raw = context.get("raw_values")
    refs = context.get("product_reference_values")
    masks = context.get("numeric_masks")
    if not all(isinstance(v, (list, tuple)) and len(v) == 9 for v in (raw, refs, masks)):
        raise ValueError("Optimizer raw/reference/mask vectors must each contain9values")
    flags = context.get("flags")
    if not isinstance(flags, dict) or set(flags) != set(FLAG_NAMES):
        raise ValueError("Optimizer flag schema changed")
    values = []
    bits = []
    for name, current, reference, known in zip(NUMERIC_NAMES, raw, refs, masks):
        bit = _bit(known, name + "_known")
        bits.append(bit)
        if not bit:
            values.append(0.0)
            continue
        current = float(current)
        reference = float(reference)
        if not (math.isfinite(current) and math.isfinite(reference) and current > 0 and reference > 0):
            raise ValueError(
                "Known optimizer units must have finite positive current and reference values: " + name
            )
        # Log separately prevents a finite ratio overflowing before logarithm.
        values.append(math.log(current) - math.log(reference))
    current_risk = context.get("current_portfolio_risk_over_E0")
    risk_masks = context.get("current_portfolio_risk_masks")
    if not all(isinstance(v, (list, tuple)) and len(v) == 3 for v in (current_risk, risk_masks)):
        raise ValueError("Current optimizer portfolio risk requires3values and3masks")
    ratios = []
    risk_bits = []
    for i, (amount, known) in enumerate(zip(current_risk, risk_masks)):
        bit = _bit(known, "current_risk_known")
        risk_bits.append(bit)
        if not bit:
            ratios.append(0.0)
            continue
        if not bits[i]:
            raise ValueError("Known portfolio risk needs known active risk units")
        amount = float(amount)
        if not math.isfinite(amount):
            raise ValueError("Nonfinite current portfolio risk")
        ratios.append(amount / (2 * float(raw[i])))
    if flags["continuous_action_effective"] and (not flags["ready"] or not all(risk_bits)):
        raise ValueError("Effective continuous action needs ready current optimizer risk")
    out = np.asarray(
        values + bits + [_bit(flags[k], k) for k in FLAG_NAMES] + ratios + risk_bits, dtype=np.float64
    )
    if len(out) != CONTEXT_WIDTH or not np.isfinite(out).all():
        raise ValueError("Nonfinite optimizer context")
    return out


@dataclass
class EffectiveEncodedObservation:
    base: LEGACY.EncodedObservation
    optimizer_values: np.ndarray
    profile: str
    continuous_action_effective: bool
    version: str = VERSION

    @property
    def global_values(self):
        return np.concatenate((self.base.global_values, self.optimizer_values))

    @property
    def rows(self):
        return self.base.rows

    @property
    def row_masks(self):
        return self.base.row_masks

    def copy(self):
        return deepcopy(self)


class EffectiveEncoder:
    version = VERSION
    global_width = GLOBAL_WIDTH
    context_width = CONTEXT_WIDTH
    row_widths = LEGACY.ROW_WIDTHS

    def __init__(self, profile="M0"):
        if profile not in LEGACY.REGISTRY["profiles"]:
            raise ValueError("Registered M0–M3 profile required")
        self.profile = profile

    def encode(self, state):
        if isinstance(state, EffectiveEncodedObservation):
            if state.profile != self.profile or state.version != VERSION:
                raise ValueError("Encoded profile/version mismatch")
            return state
        if not isinstance(state, dict) or set(state) != {
            "common",
            "micro",
            "operation_context",
            "optimizer_context",
        }:
            raise ValueError("Pass only current actor/critic state with explicit optimizer_context")
        LEGACY._reject_future(state)
        profile = LEGACY.REGISTRY["profiles"][self.profile]
        for kind, disabled in (
            ("legs", profile["disabled_leg_columns"]),
            ("expiry_pools", profile["disabled_pool_micro_columns"]),
        ):
            for block in state["micro"][kind]:
                if any(float(v) != 0 for n, v in zip(block["names"], block["values"]) if n in disabled):
                    raise ValueError("Nonzero disabled feature group for " + self.profile)
        common = {k: state[k] for k in ("common", "micro", "operation_context")}
        if self.profile == "M0":
            base = LEGACY.encode_observation(common)
        else:
            temporary = PROFILE_ENCODER.encode(common)
            base = LEGACY.EncodedObservation(
                temporary.global_values, temporary.rows, temporary.row_masks
            )
        current = context_vector(state["optimizer_context"])
        return EffectiveEncodedObservation(
            base,
            current,
            self.profile,
            bool(state["optimizer_context"]["flags"]["continuous_action_effective"]),
        )

    __call__ = encode


def encode_observation(state, profile="M0"):
    return EffectiveEncoder(profile).encode(state)


def _batch(observations, encoder):
    single = isinstance(observations, (dict, EffectiveEncodedObservation))
    sources = [observations] if single else list(observations)
    if not sources:
        raise ValueError("Empty observation batch")
    encoded = [encoder.encode(s) for s in sources]
    return encoded, single


def continuous_action_mask(observations, profile="M0"):
    encoded, single = _batch(observations, EffectiveEncoder(profile))
    values = torch.tensor([o.continuous_action_effective for o in encoded], dtype=torch.bool)
    return values[0] if single else values


def _residual(width, outputs):
    network = nn.Sequential(
        nn.Linear(width, 32, dtype=torch.float64),
        nn.Tanh(),
        nn.Linear(32, outputs, dtype=torch.float64),
    )
    nn.init.zeros_(network[-1].weight)
    nn.init.zeros_(network[-1].bias)
    return network


class EffectiveActor(nn.Module):
    version = MODEL_VERSION

    def __init__(self, profile="M0", exit_probability=0.001, *, risk_centered_prior=False):
        super().__init__()
        self.profile = profile
        self.encoder = EffectiveEncoder(profile)
        self.base = LEGACY.Actor(exit_probability=exit_probability)
        self.optimizer_residual = _residual(64 + CONTEXT_WIDTH, 13)
        self.risk_centered_prior = bool(risk_centered_prior)
        self.frozen_anchor = (
            deepcopy(self.base).requires_grad_(False) if self.risk_centered_prior else None
        )
        self.migration = None

    def load_legacy_state_dict(self, state):
        self.base.load_state_dict(state, strict=True)
        if self.frozen_anchor is not None:
            self.frozen_anchor.load_state_dict(state, strict=True)
            self.frozen_anchor.requires_grad_(False)
        nn.init.zeros_(self.optimizer_residual[-1].weight)
        nn.init.zeros_(self.optimizer_residual[-1].bias)
        self.migration = dict(
            old_encoder_version=LEGACY.VERSION,
            new_encoder_version=VERSION,
            method="explicit_old_network_base_plus_zero_output_current_context_residual",
            old_global_width=BASE_GLOBAL_WIDTH,
            new_logical_global_width=GLOBAL_WIDTH,
            old_optimizer_state_migrated=False,
            profile=self.profile,
            risk_centered_prior=self.risk_centered_prior,
        )
        return self.migration

    def forward(self, observations):
        enc, single = _batch(observations, self.encoder)
        h, _ = self.base.backbone([o.base for o in enc])
        raw = self.base.head(h)
        current = torch.as_tensor(
            np.stack([o.optimizer_values for o in enc]), dtype=torch.float64, device=h.device
        )
        change = self.optimizer_residual(torch.cat((h, current), dim=-1))
        logit = raw[:, 0] + change[:, 0]
        mu = raw[:, 1:] + change[:, 1:7]
        if self.risk_centered_prior:
            with torch.no_grad():
                _, anchor_mu, _ = self.frozen_anchor([o.base for o in enc])
            ratios = current[:, 24:27]
            known = current[:, 27:30].bool()
            centers = torch.where(known, ratios, torch.zeros_like(ratios)).clamp(-(1 - 1e-6), 1 - 1e-6)
            prior_first = torch.atanh(centers)
            # Last controls use(tanh(z)+1)/2=sigmoid(2z), so the exact latent
            # inverse of desired control p is half its logit.
            last = torch.tensor(
                [0.5 * math.log(0.1 / 0.9), 0.5 * math.log(0.01 / 0.99), 0.5 * math.log(0.01 / 0.99)],
                dtype=torch.float64,
                device=h.device,
            )
            prior = torch.cat((prior_first, last.expand(len(enc), -1)), dim=-1)
            mu = prior + (raw[:, 1:] - anchor_mu) + change[:, 1:7]
        logstd = self.base.log_std.expand(len(enc), -1) + change[:, 7:]
        return (logit[0], mu[0], logstd[0]) if single else (logit, mu, logstd)

    def prior_diagnostics(self, observation):
        encoded = self.encoder.encode(observation)
        ratios = encoded.optimizer_values[24:27]
        masks = encoded.optimizer_values[27:30].astype(bool)
        clipped = np.clip(np.where(masks, ratios, 0.0), -(1 - 1e-6), 1 - 1e-6)
        return dict(
            enabled=self.risk_centered_prior,
            current_risk_over_two_active_scales=ratios.tolist(),
            risk_masks=masks.tolist(),
            bounded_prior_target_centers=clipped.tolist(),
            center_clipped=[bool(k and x != y) for k, x, y in zip(masks, ratios, clipped)],
            desired_last_control_centers=[0.1, 0.01, 0.01],
            latent_last_inverse="half_logit_because_action_transform_is_sigmoid_2z",
            final_sampled_controls_are_not_clipped=True,
            guaranteed_HOLD=False,
        )


class EffectiveCritic(nn.Module):
    version = MODEL_VERSION

    def __init__(self, profile="M0"):
        super().__init__()
        self.profile = profile
        self.encoder = EffectiveEncoder(profile)
        self.base = LEGACY.Critic()
        self.optimizer_residual = _residual(64 + CONTEXT_WIDTH + 4, 1)
        self.migration = None

    def load_legacy_state_dict(self, state):
        self.base.load_state_dict(state, strict=True)
        nn.init.zeros_(self.optimizer_residual[-1].weight)
        nn.init.zeros_(self.optimizer_residual[-1].bias)
        self.migration = dict(
            old_encoder_version=LEGACY.VERSION,
            new_encoder_version=VERSION,
            method="explicit_old_critic_base_plus_zero_output_current_context_residual",
            old_global_width=BASE_GLOBAL_WIDTH,
            new_logical_global_width=GLOBAL_WIDTH,
            old_optimizer_state_migrated=False,
            profile=self.profile,
        )
        return self.migration

    def forward(self, observations, zeta, alpha=0.95, beta=1.0, chi=0.0):
        enc, single = _batch(observations, self.encoder)
        count = len(enc)
        zs = [float(zeta)] * count if np.ndim(zeta) == 0 else list(zeta)
        if len(zs) != count or not all(math.isfinite(float(z)) for z in zs):
            raise ValueError("Invalid critic zeta")
        objective = [[math.asinh(float(z)), float(alpha), float(beta), float(chi)] for z in zs]
        h, _ = self.base.backbone([o.base for o in enc], objective)
        current = torch.as_tensor(
            np.stack([o.optimizer_values for o in enc]), dtype=torch.float64, device=h.device
        )
        objective = torch.as_tensor(objective, dtype=torch.float64, device=h.device)
        change = self.optimizer_residual(torch.cat((h, current, objective), dim=-1)).squeeze(-1)
        result = self.base.head(h).squeeze(-1) + change
        return result[0] if single else result


Actor = EffectiveActor
Critic = EffectiveCritic


def encoder_contract():
    return dict(
        version=VERSION,
        model_version=MODEL_VERSION,
        original_encoder_version=LEGACY.VERSION,
        base_global_width=BASE_GLOBAL_WIDTH,
        additional_optimizer_width=CONTEXT_WIDTH,
        logical_global_width=GLOBAL_WIDTH,
        row_widths=LEGACY.ROW_WIDTHS,
        profiles=list(LEGACY.REGISTRY["profiles"]),
        optimizer_numeric_names=list(NUMERIC_NAMES),
        optimizer_flag_names=list(FLAG_NAMES),
        optimizer_transform="9log(current)-log(frozen product reference),9known masks,6current flags,3current optimizer portfolio risks/(2active risk scales),3risk masks",
        empirical_normalization=False,
        optimizer_solution_or_future_inputs=False,
        actor_and_critic_current_context_identical=True,
        critic_only_extra=["asinh(zeta)", "alpha", "beta", "chi"],
        old_103_semantics_preserved_and_optimizer_omission_explicitly_added=True,
        ordinary_permissions="Read corrected current action_statuses from the effective environment, never inferred from this encoder.",
        migration="New version; explicitly load old weights into base and zero output residual; new optimizer state starts separately.",
        optional_risk_centered_prior="atanh(bounded current risk/(2activeS)) plus trainable base mean minus frozen migrated anchor mean, plus context residual; last3latent centers half-logit(.1,.01,.01)",
        prior_unknown_risk="Explicitly masked; no imputed nonzero risk. Ineffective-action conditional likelihood is marginalized.",
        dtype="float64",
    )
