"""Two initializations, selected by current-state reachability, never returns."""

from copy import deepcopy

VERSION = "HD-J-HEADWISE-DIAGONAL-INITIALIZATIONS-20261121-v1"
HEAD_NAMES = (
    "target_delta",
    "target_gamma",
    "target_vega",
    "intervention_u",
    "stress_lambda",
    "margin_eta",
)
_COMMON = dict(
    head_names=list(HEAD_NAMES),
    tail_mean_controls=[0.10, 0.25, 0.10],
    risk_mean="current qualified portfolio risk / (2 active scale), original box clip, then atanh",
    mean_and_log_std_all_learnable=True,
    runtime_fixed_protection=False,
    covariance="diagonal",
    native_action_transform_unchanged=True,
    warm_checkpoint=None,
    warm_exit_function_preserved=True,
    mean_residuals_reset_at_initialization=True,
    initialization_not_learning=True,
    selection="current-asof risk/cost/integer reachability only; no future return; prefer A if both pass",
)
CANDIDATES = {
    "A": dict(_COMMON, name="A", initial_latent_std=[0.25, 0.20, 0.20, 0.55, 0.65, 0.65]),
    "B": dict(_COMMON, name="B", initial_latent_std=[0.25, 0.25, 0.25, 0.75, 0.85, 0.85]),
}


def candidate_spec(name):
    if name not in CANDIDATES:
        raise ValueError("Registered headwise candidate A/B required")
    return deepcopy(CANDIDATES[name])
