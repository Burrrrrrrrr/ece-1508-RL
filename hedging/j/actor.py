"""Same current-state encoder/action space, with learnable headwise priors."""

from copy import deepcopy
import math
from .specs import VERSION as SPEC_VERSION, candidate_spec
import numpy as np
import torch
from . import effective_encoder as E
from . import effective_probability as P

VERSION = "HD-J-LEARNABLE-HEADWISE-DIAGONAL-ACTOR-20261121-v1"
ENCODER_VERSION = E.VERSION
PROBABILITY_VERSION = P.VERSION


class HeadwiseActor(E.EffectiveActor):
    version = VERSION

    def __init__(
        self, profile="M0", *, init_candidate="A", risk_centered_prior=True, exit_probability=0.001
    ):
        if risk_centered_prior is not True:
            raise ValueError("Registered current-risk mean parameterization required")
        self.init_candidate = init_candidate
        self.headwise_spec = candidate_spec(init_candidate)
        super().__init__(profile=profile, exit_probability=exit_probability, risk_centered_prior=True)
        with torch.no_grad():
            self.base.log_std.copy_(
                torch.tensor(np.log(self.headwise_spec["initial_latent_std"]), dtype=torch.float64)
            )
        self.initialization = None

    def initialize_from_checkpoint(self, saved):
        state = saved["actor"] if "actor" in saved else saved
        self.load_state_dict(state, strict=True)
        # Preserve the entire warm exit logit function and common features.
        # Mean/std residual output rows reset; their weights remain learnable.
        with torch.no_grad():
            final = self.optimizer_residual[-1]
            final.weight[1:].zero_()
            final.bias[1:].zero_()
            self.base.log_std.copy_(
                torch.tensor(np.log(self.headwise_spec["initial_latent_std"]), dtype=torch.float64)
            )
        self.frozen_anchor.load_state_dict(self.base.state_dict(), strict=True)
        self.frozen_anchor.requires_grad_(False)
        self.initialization = dict(
            version=VERSION,
            spec_version=SPEC_VERSION,
            init_candidate=self.init_candidate,
            source_policy_version=saved.get("policy_version") if isinstance(saved, dict) else None,
            exit_function="warm native logit including its context residual; no argmax override",
            means="exact registered prior plus zero learnable residual at initialization",
            std="registered headwise diagonal initial std; mean and std trainable afterward",
            initial_protection_is_baseline_not_learned=True,
        )
        return deepcopy(self.initialization)

    def anchor_means(self, observations):
        enc, single = E._batch(observations, self.encoder)
        with torch.no_grad():
            _, means, _ = self.frozen_anchor([o.base for o in enc])
        return means[0] if single else means

    def forward(self, observations, *, anchor_mu=None):
        enc, single = E._batch(observations, self.encoder)
        h, _ = self.base.backbone([o.base for o in enc])
        raw = self.base.head(h)
        current = torch.as_tensor(
            np.stack([o.optimizer_values for o in enc]), dtype=torch.float64, device=h.device
        )
        change = self.optimizer_residual(torch.cat((h, current), dim=-1))
        ratios = current[:, 24:27]
        known = current[:, 27:30].bool()
        centers = torch.where(known, ratios, torch.zeros_like(ratios)).clamp(-(1 - 1e-6), 1 - 1e-6)
        tail = torch.tensor(
            [0.5 * math.log(p / (1 - p)) for p in self.headwise_spec["tail_mean_controls"]],
            dtype=torch.float64,
            device=h.device,
        ).expand(len(enc), -1)
        prior = torch.cat((torch.atanh(centers), tail), dim=-1)
        if anchor_mu is None:
            with torch.no_grad():
                _, anchor_mu, _ = self.frozen_anchor([o.base for o in enc])
        else:
            anchor_mu = torch.as_tensor(anchor_mu, dtype=torch.float64, device=h.device).reshape(
                len(enc), 6
            )
        mu = prior + (raw[:, 1:] - anchor_mu.detach()) + change[:, 1:7]
        logit = raw[:, 0] + change[:, 0]
        logstd = self.base.log_std.expand(len(enc), -1) + change[:, 7:]
        return (logit[0], mu[0], logstd[0]) if single else (logit, mu, logstd)


HeadwiseCritic = E.EffectiveCritic
