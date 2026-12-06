"""Fixed C6 M0 inputs and independent small actor/critic Deep Sets networks.

Only actor_state is accepted. Literal IDs, audit envelopes, outcomes and fitted
normalization statistics never enter these modules. Structural indices are used
only to join current rows; they are not fed as ordinal numeric features.
"""

from copy import deepcopy
from dataclasses import dataclass
import math
import numpy as np
import torch
from torch import nn

from .fields import REGISTRY

BLOCKS = REGISTRY["common_state_block_schemas"]
LEG_NAMES = REGISTRY["leg_column_order"]
POOL_NAMES = REGISTRY["pool_micro_column_order"]
RISKS = ("delta_f", "gamma_f", "vega_raw")
ACTIONS = ("buy_open", "buy_close", "sell_open", "sell_close")
STATUS_KEYS = ("permission", "identity", "quote", "inventory", "funding", "path")
STATUSES = ("pass", "fail", "unknown", "not_evaluated")
VERSION = "HD-J-M0-FIXED-ENCODER-20261120-v1"
GLOBAL_WIDTH = 103
ROW_WIDTHS = {"legs": 250, "pools": 35, "orders": 270, "relations": 504}
ROW_HIDDEN = 32
FORBIDDEN = {
    "audit",
    "common_observation",
    "zeta",
    "frozen_zeta",
    "target",
    "targets",
    "training_target",
    "future_return",
    "future_returns",
    "terminal_return",
    "terminal_reward",
    "reward",
    "future_label",
    "future_labels",
    "current_solver_output",
    "solver_output",
    "current_solution",
    "h_previews",
    "training_logprob",
}


def _number(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Nonfinite encoded observation")
    return result


def _safe(value):
    return math.asinh(_number(value))


def _reject_future(value):
    if isinstance(value, dict):
        if set(value) & FORBIDDEN:
            raise ValueError("Actor input contains target/audit/solver information")
        for item in value.values():
            _reject_future(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_future(item)


def _vector(block, kind):
    schema = BLOCKS[kind]
    if block is None:
        return [0.0] * schema["width"]
    names = list(block["flat_names"])
    values = list(block["flat_values"])
    if len(values) != schema["width"] or len(names) != len(values):
        raise ValueError("C6 block width changed")
    expected = schema.get("flat_names")
    if expected is None:
        expected = [v for n in schema["numeric_names"] for v in (n, n + "_valid")]
        expected += ["coverage_" + n for n in schema["coverage_names"]]
    if names != expected:
        raise ValueError("C6 block field order changed")
    numeric = set(schema["numeric_names"])
    return [_safe(v) if n in numeric else _number(v) for n, v in zip(names, values)]


def _micro(row, names, *, M0=True):
    if row is None:
        return [0.0] * len(names)
    if row["names"] != names or len(row["values"]) != len(names):
        raise ValueError("Micro field order changed")
    values = [_number(x) for x in row["values"]]
    enabled = 12 if len(names) == 46 else 0
    if M0 and any(x != 0 for x in values[enabled:]):
        raise ValueError("M0 received enabled higher feature group")
    return [v if name.endswith("_valid") else _safe(v) for name, v in zip(names, values)]


def _risk(block):
    out = []
    for name in RISKS:
        row = block[name]
        partial = row["known_partial_over_E0"]
        complete = row["complete_over_E0"]
        out.extend(
            [
                0.0 if partial is None else _safe(partial),
                float(partial is not None),
                0.0 if complete is None else _safe(complete),
                float(row["complete_valid"]),
                float(row["structural_zero"]),
                math.log1p(len(row["missing_leg_indices"])),
            ]
        )
    return out


def _status(value):
    if value not in STATUSES:
        raise ValueError("Unregistered action status")
    return [float(value == s) for s in STATUSES]


@dataclass
class EncodedObservation:
    global_values: np.ndarray
    rows: dict
    row_masks: dict

    def copy(self):
        return deepcopy(self)


class ObservationEncoder:
    """Stateless mapping; dimensions come from contracts, never outcome data."""

    version = VERSION
    global_width = GLOBAL_WIDTH
    row_widths = ROW_WIDTHS

    def __init__(self, *, m0_only=True):
        self.m0_only = m0_only

    def encode(self, state):
        if isinstance(state, EncodedObservation):
            return state
        if not isinstance(state, dict) or set(state) != {"common", "micro", "operation_context"}:
            raise ValueError("Pass actor_state only, never a whole observation or audit envelope")
        _reject_future(state)
        common = state["common"]
        micro = state["micro"]
        op = state["operation_context"]
        if not op["quantity_specific_legality_not_inferred"] or not op["execution_recheck_required"]:
            raise ValueError("Action execution contract flags changed")
        clock = common["clock"]
        rv = common["market_rv"]
        global_values = (
            _vector(common["global_account"], "global_account")
            + _vector(rv, "market_rv")
            + _risk(common["portfolio_risk"])
            + [
                0.0 if clock["snapshot_lag_seconds"] is None else _safe(clock["snapshot_lag_seconds"]),
                float(clock["lag_valid"]),
                float(clock["current_book_same_segment"]),
                float(clock["market_open"]),
                float(common["account_present"]),
                float(common["account_summary_present"]),
                float(rv is not None and rv.get("component_present", False)),
            ]
            + [float(x) for x in (rv.get("coverage_known", [False] * 4) if rv else [False] * 4)]
            + [1.0, 1.0]
        )
        pools = {}
        pool_masks = {}
        micro_pools = {r["pool_index"]: r for r in micro["expiry_pools"]}
        for pool in common["expiry_pools"]:
            i = pool["pool_index"]
            if i in pools:
                raise ValueError("Duplicate pool index")
            pools[i] = (
                _vector(pool["surface"], "expiry_surface")
                + _risk(pool["risk"])
                + _micro(micro_pools.get(i), POOL_NAMES, M0=self.m0_only)
                + [math.log1p(len(pool["leg_indices"]))]
            )
            pool_masks[i] = float(pool["row_present"])
        micro_legs = {r["leg_index"]: r for r in micro["legs"]}
        core = {r["leg_index"]: r for r in common["core_reference"]}
        statuses = {r["leg_index"]: r["actions"] for r in op["action_statuses"]}
        links = {r["leg_index"]: r["permission_status"] for r in op["candidate_links"]}
        legs = {}
        leg_masks = {}
        for leg in common["legs"]:
            i = leg["leg_index"]
            pool_i = leg["pool_index"]
            if i in legs:
                raise ValueError("Duplicate leg index")
            action = []
            if i not in statuses:
                raise ValueError("Missing action context for leg")
            for direction in ACTIONS:
                for key in STATUS_KEYS:
                    action.extend(_status(statuses[i][direction][key]))
            cr = core.get(i)
            pool_features = (
                ([0.0] * 35 + [0.0]) if pool_i is None else pools[pool_i] + [pool_masks[pool_i]]
            )
            legs[i] = (
                _vector(leg["identity"], "leg_identity")
                + _vector(leg["unit_risk"], "leg_unit_risk")
                + _micro(micro_legs.get(i), LEG_NAMES, M0=self.m0_only)
                + _vector(None if cr is None else cr["numeric"], "core_reference")
                + [float(cr is not None and cr["row_present"])]
                + action
                + ([0.0] * 4 if i not in links else _status(links[i]))
                + [float(i in links)]
                + [float(i in common["portfolio_risk"][name]["missing_leg_indices"]) for name in RISKS]
                + pool_features
            )
            leg_masks[i] = float(leg["row_present"])
        order_rows = []
        order_masks = []
        for row in common["orders"]:
            order_rows.append(legs[row["leg_index"]] + _vector(row["numeric"], "order") + [1.0])
            order_masks.append(float(row["row_present"]))
        relations = []
        for relation in op["inventory_relations"]:
            data = []
            for side in ("long_locks", "short_locks"):
                locked = relation[side]
                total = sum(_number(x["quantity"]) for x in locked)
                summed = np.zeros(ROW_WIDTHS["legs"], dtype=np.float64)
                for item in locked:
                    summed += np.asarray(legs[item["leg_index"]]) * _number(item["quantity"])
                data.extend(np.arcsinh(summed).tolist() + [math.log1p(total), math.log1p(len(locked))])
            relations.append(data)
        rows = {
            "legs": list(legs.values()),
            "pools": list(pools.values()),
            "orders": order_rows,
            "relations": relations,
        }
        masks = {
            "legs": list(leg_masks.values()),
            "pools": list(pool_masks.values()),
            "orders": order_masks,
            "relations": [1.0] * len(relations),
        }
        if len(global_values) != GLOBAL_WIDTH:
            raise AssertionError(("global", len(global_values)))
        row_arrays = {
            k: np.asarray(v, dtype=np.float64).reshape(-1, ROW_WIDTHS[k]) for k, v in rows.items()
        }
        arrays = [np.asarray(global_values, dtype=np.float64)] + list(row_arrays.values())
        if not all(np.isfinite(a).all() for a in arrays):
            raise ValueError("Nonfinite encoded state")
        return EncodedObservation(
            arrays[0], row_arrays, {k: np.asarray(v, dtype=np.float64) for k, v in masks.items()}
        )

    __call__ = encode


ENCODER = ObservationEncoder()
encode_observation = ENCODER.encode


class SetBackbone(nn.Module):
    def __init__(self, extra_context=0):
        super().__init__()
        self.extra_context = extra_context
        self.row_nets = nn.ModuleDict(
            {
                k: nn.Sequential(nn.Linear(width, 32, dtype=torch.float64), nn.Tanh())
                for k, width in ROW_WIDTHS.items()
            }
        )
        self.trunk = nn.Sequential(
            nn.Linear(GLOBAL_WIDTH + 4 * 33 + extra_context, 64, dtype=torch.float64),
            nn.Tanh(),
            nn.Linear(64, 64, dtype=torch.float64),
            nn.Tanh(),
        )

    def forward(self, observations, context=None):
        single = isinstance(observations, (dict, EncodedObservation))
        observations = [observations] if single else list(observations)
        output = []
        for j, source in enumerate(observations):
            enc = ENCODER.encode(source)
            parts = [torch.as_tensor(enc.global_values, dtype=torch.float64)]
            for key, net in self.row_nets.items():
                rows = torch.as_tensor(enc.rows[key], dtype=torch.float64)
                mask = torch.as_tensor(enc.row_masks[key], dtype=torch.float64)
                pooled = (net(rows) * mask[:, None]).sum(dim=0)
                parts.extend([pooled, torch.log1p(mask.sum()).reshape(1)])
            if self.extra_context:
                parts.append(torch.as_tensor(context[j], dtype=torch.float64))
            output.append(torch.cat(parts))
        return self.trunk(torch.stack(output)), single


class Actor(nn.Module):
    def __init__(self, exit_probability=0.001):
        super().__init__()
        self.backbone = SetBackbone()
        self.head = nn.Linear(64, 7, dtype=torch.float64)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[0] = math.log(exit_probability / (1 - exit_probability))
        self.log_std = nn.Parameter(torch.full((6,), math.log(0.5), dtype=torch.float64))

    def forward(self, observations):
        h, single = self.backbone(observations)
        raw = self.head(h)
        logit, mu, log_std = raw[:, 0], raw[:, 1:], self.log_std.expand(len(raw), -1)
        return (logit[0], mu[0], log_std[0]) if single else (logit, mu, log_std)


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = SetBackbone(extra_context=4)
        self.head = nn.Linear(64, 1, dtype=torch.float64)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, observations, zeta, alpha=0.95, beta=1.0, chi=0.0):
        single = isinstance(observations, (dict, EncodedObservation))
        count = 1 if single else len(observations)
        zs = [float(zeta)] * count if np.ndim(zeta) == 0 else list(zeta)
        if len(zs) != count or not all(math.isfinite(float(z)) for z in zs):
            raise ValueError("Invalid frozen critic context")
        context = [[math.asinh(float(z)), float(alpha), float(beta), float(chi)] for z in zs]
        h, _ = self.backbone(observations, context)
        v = self.head(h).squeeze(-1)
        return v[0] if single else v


def encoder_contract():
    return dict(
        version=VERSION,
        profile="M0",
        schema_source="hedging.j.fields",
        global_width=GLOBAL_WIDTH,
        row_widths=ROW_WIDTHS,
        row_embedding_width=32,
        trunk_widths=[64, 64],
        actor_outputs=["exit_logit", "latent_mu6", "latent_log_std6"],
        variable_rows="all supplied rows; masked sum pooling plus log1p count; no truncation or padding cap",
        fixed_numeric_transform="asinh applied to economic continuous C6 values only; C6 masks, categories and action-status one-hot retained. No empirical normalization or clipping.",
        structural_indices="used only for current leg/pool/core/order/lock joins; never fed as ordinal features",
        actor_target_context=False,
        critic_extra_context=["asinh(frozen_zeta)", "alpha", "beta", "chi"],
        actor_critic_parameters_shared=False,
        initial_exit_probability=0.001,
        initial_latent_mean=0.0,
        initial_latent_std=0.5,
        actor_final_head_weight_initialization="zero",
        critic_final_head_initialization="zero",
        dtype="float64",
        trainable_row_encoders=True,
    )
