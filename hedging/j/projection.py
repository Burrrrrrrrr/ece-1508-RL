"""Approved C7-4(2) state consumers; no policy, solver, targets or fitted transform.

The input is the C7-4(1) common result, including its detached audit envelope.
Only the requested micro module is read. Literal identities and provenance stay
in audit; actor and critic receive independent copies of the same state view.
"""

from __future__ import annotations

from copy import deepcopy
from decimal import Decimal, InvalidOperation
import math
from numbers import Integral, Real


VERSION = "HD-C7-4-CONSUMERS-v1"
COMMON_VERSION = "HD-C7-4-COMMON-v1"
PROFILE_WIDTHS = {"M0": 12, "M1": 24, "M2": 38, "M3": 46}
from .fields import REGISTRY as _REGISTRY

SCHEMAS = _REGISTRY["common_state_block_schemas"]
CATEGORIES = _REGISTRY["common_state_category_dictionaries"]
LEG_NAMES = tuple(_REGISTRY["leg_column_order"])
POOL_NAMES = tuple(_REGISTRY["pool_micro_column_order"])
ACTIONS = ("buy_open", "buy_close", "sell_open", "sell_close")
STATUS_KEYS = ("permission", "identity", "quote", "inventory", "funding", "path")
STATUSES = ("pass", "fail", "unknown", "not_evaluated")
FORBIDDEN_KEYS = frozenset(
    {
        "j_solver_output",
        "current_solver_output",
        "solver_output",
        "current_solution",
        "h_previews",
        "cost_preview",
        "quantity_cost_preview",
        "history",
        "raw_history",
        "history_window",
        "history_sequence",
        "action_history",
        "market_history",
        "observation_history",
        "previous_solver_output",
        "current_action",
        "hidden_state",
        "rnn_state",
        "recurrent_state",
        "latent_state",
        "target",
        "targets",
        "training_target",
        "training_targets",
        "future_target",
        "future_return",
        "future_returns",
        "future_fills",
        "terminal_return",
        "terminal_reward",
        "terminal_result",
        "realized_future_fills",
        "future_label",
        "future_labels",
        "future_outcomes",
        "outcomes",
        "outcome",
        "reward",
        "rewards",
        "reward_to_go",
        "return_target",
    }
)


class ProjectionError(ValueError):
    """The supplied observation is outside the registered consumer contract."""


def _reject_forbidden(value, path):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in FORBIDDEN_KEYS:
                raise ProjectionError(f"{path}.{key}: forbidden current-state field")
            _reject_forbidden(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _reject_forbidden(item, f"{path}[{i}]")


def _object(value, path):
    if not isinstance(value, dict):
        raise ProjectionError(f"{path}: expected object")
    return value


def _list(value, path):
    if not isinstance(value, (list, tuple)):
        raise ProjectionError(f"{path}: expected array")
    return list(value)


def _number(value, path, *, nullable=False):
    if value is None and nullable:
        return None
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ProjectionError(f"{path}: expected finite encoded number")
    return deepcopy(value)


def _bool(value, path):
    if not isinstance(value, bool):
        raise ProjectionError(f"{path}: expected boolean")
    return value


def _index(value, path, *, nullable=False):
    if value is None and nullable:
        return None
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ProjectionError(f"{path}: expected nonnegative structural index")
    return int(value)


def _numbers(value, length, path):
    values = _list(value, path)
    if len(values) != length:
        raise ProjectionError(f"{path}: wrong encoded width")
    return [_number(x, f"{path}[{i}]") for i, x in enumerate(values)]


def _names(value, expected, path):
    if _list(value, path) != list(expected):
        raise ProjectionError(f"{path}: names/order differ from registered C6 fields")
    return list(expected)


def _vector(value, kind, path):
    if value is None:
        return None
    block = _object(value, path)
    schema = SCHEMAS[kind]
    names = schema["numeric_names"]
    flat_names = schema.get("flat_names")
    if kind == "market_rv":
        flat_names = [x for n in names for x in (n, n + "_valid")]
        flat_names += ["coverage_" + x for x in schema["coverage_names"]]
    values = _numbers(block.get("values"), len(names), path + ".values")
    masks = _list(block.get("masks"), path + ".masks")
    if len(masks) != len(names):
        raise ProjectionError(f"{path}.masks: wrong mask width")
    masks = [_bool(x, f"{path}.masks[{i}]") for i, x in enumerate(masks)]
    flat = _numbers(block.get("flat_values"), schema["width"], path + ".flat_values")
    for i, (number, valid) in enumerate(zip(values, masks)):
        if (not valid and number != 0) or flat[2 * i : 2 * i + 2] != [number, float(valid)]:
            raise ProjectionError(f"{path}: inconsistent values/masks/flat encoding")
    if block.get("width") != schema["width"]:
        raise ProjectionError(f"{path}.width: differs from registered C6 width")
    result = {
        "names": _names(block.get("names"), names, path + ".names"),
        "values": values,
        "masks": masks,
        "flat_names": _names(block.get("flat_names"), flat_names, path + ".flat_names"),
        "flat_values": flat,
        "width": schema["width"],
    }
    categories = _object(block.get("categories", {}), path + ".categories")
    result["categories"] = {}
    cursor = 2 * len(names)
    for name in schema.get("category_order", ()):
        cat = _object(categories.get(name), path + ".categories." + name)
        labels = CATEGORIES[name]
        one_hot = _numbers(cat.get("one_hot"), len(labels), path + ".categories." + name)
        known = _bool(cat.get("known"), path + ".categories." + name + ".known")
        if any(x not in (0, 1) for x in one_hot) or sum(one_hot) != int(known):
            raise ProjectionError(f"{path}.categories.{name}: inconsistent known/one_hot")
        if flat[cursor : cursor + len(labels) + 1] != one_hot + [float(known)]:
            raise ProjectionError(f"{path}.categories.{name}: differs from flat encoding")
        cursor += len(labels) + 1
        result["categories"][name] = {
            "labels": _names(cat.get("labels"), labels, path + ".categories." + name + ".labels"),
            "one_hot": one_hot,
            "known": known,
        }
    for role in schema.get("role_bits", ()):
        if flat[cursor] not in (0, 1):
            raise ProjectionError(f"{path}: invalid structural role bit {role}")
        cursor += 1
    if kind == "market_rv":
        coverage_names = schema["coverage_names"]
        coverage = _numbers(
            block.get("coverage_values"), len(coverage_names), path + ".coverage_values"
        )
        known = _list(block.get("coverage_known"), path + ".coverage_known")
        if len(known) != len(coverage_names):
            raise ProjectionError(f"{path}: wrong coverage-known width")
        known = [_bool(x, path + ".coverage_known") for x in known]
        if any(x < 0 or x > 1 or (not k and x != 0) for x, k in zip(coverage, known)):
            raise ProjectionError(f"{path}: invalid coverage encoding")
        if flat[cursor:] != coverage:
            raise ProjectionError(f"{path}: coverage differs from flat encoding")
        result.update(
            coverage_names=_names(
                block.get("coverage_names"), coverage_names, path + ".coverage_names"
            ),
            coverage_values=coverage,
            coverage_known=known,
            component_present=_bool(block.get("component_present"), path + ".component_present"),
        )
    return result


def _risk(value, leg_indices, path):
    if value is None:
        return None
    block = _object(value, path)
    out = {}
    for name in ("delta_f", "gamma_f", "vega_raw"):
        row = _object(block.get(name), path + "." + name)
        missing = [
            _index(x, path + ".missing_leg_indices")
            for x in _list(row.get("missing_leg_indices"), path + ".missing_leg_indices")
        ]
        if any(x not in leg_indices for x in missing):
            raise ProjectionError(f"{path}: risk refers to an absent leg")
        projected = {
            "known_partial_over_E0": _number(row.get("known_partial_over_E0"), path, nullable=True),
            "complete_over_E0": _number(row.get("complete_over_E0"), path, nullable=True),
            "complete_valid": _bool(row.get("complete_valid"), path),
            "structural_zero": _bool(row.get("structural_zero"), path),
            "missing_leg_indices": missing,
        }
        if projected["complete_valid"] and (missing or projected["complete_over_E0"] is None):
            raise ProjectionError(f"{path}.{name}: complete risk conflicts with missing inputs")
        if projected["structural_zero"] and (
            missing
            or not projected["complete_valid"]
            or projected["complete_over_E0"] != 0
            or projected["known_partial_over_E0"] != 0
        ):
            raise ProjectionError(f"{path}.{name}: structural zero requires complete known zero risk")
        out[name] = projected
    return out


def _common(value):
    base = _object(value, "common_inputs")
    _reject_forbidden(base, "common_inputs")
    legs = _list(base.get("legs"), "common_inputs.legs")
    pools = _list(base.get("expiry_pools"), "common_inputs.expiry_pools")
    leg_indices = [_index(r.get("leg_index"), "legs.leg_index") for r in legs]
    pool_indices = [_index(r.get("pool_index"), "pools.pool_index") for r in pools]
    if len(set(leg_indices)) != len(leg_indices) or len(set(pool_indices)) != len(pool_indices):
        raise ProjectionError("duplicate common structural indices")
    clock = _object(base.get("clock"), "clock")
    result = {
        "global_account": _vector(base.get("global_account"), "global_account", "global_account"),
        "account_present": _bool(base.get("account_present"), "account_present"),
        "account_summary_present": _bool(
            base.get("account_summary_present"), "account_summary_present"
        ),
        "clock": {
            "snapshot_lag_seconds": _number(
                clock.get("snapshot_lag_seconds"), "clock.lag", nullable=True
            ),
            **{
                k: _bool(clock.get(k), "clock." + k)
                for k in ("lag_valid", "current_book_same_segment", "market_open")
            },
        },
        "legs": [],
        "orders": [],
        "core_reference": [],
        "expiry_pools": [],
        "market_rv": _vector(base.get("market_rv"), "market_rv", "market_rv"),
        "portfolio_risk": _risk(base.get("portfolio_risk"), leg_indices, "portfolio_risk"),
    }
    for row in legs:
        pool = _index(row.get("pool_index"), "legs.pool_index", nullable=True)
        if pool is not None and pool not in pool_indices:
            raise ProjectionError("leg refers to absent pool")
        result["legs"].append(
            {
                "row_present": _bool(row.get("row_present"), "legs.row_present"),
                "leg_index": row["leg_index"],
                "pool_index": pool,
                "identity": _vector(row.get("identity"), "leg_identity", "legs.identity"),
                "unit_risk": _vector(row.get("unit_risk"), "leg_unit_risk", "legs.unit_risk"),
            }
        )
    for key, kind in (("orders", "order"), ("core_reference", "core_reference")):
        for row in _list(base.get(key), key):
            index = _index(row.get("leg_index"), key + ".leg_index")
            if index not in leg_indices:
                raise ProjectionError(f"{key}: refers to absent leg")
            result[key].append(
                {
                    "row_present": _bool(row.get("row_present"), key + ".row_present"),
                    "leg_index": index,
                    "numeric": _vector(row.get("numeric"), kind, key + ".numeric"),
                }
            )
    for row in pools:
        members = [
            _index(x, "pool.leg_indices") for x in _list(row.get("leg_indices"), "pool.leg_indices")
        ]
        if any(x not in leg_indices for x in members):
            raise ProjectionError("pool refers to absent leg")
        result["expiry_pools"].append(
            {
                "row_present": _bool(row.get("row_present"), "pool.row_present"),
                "pool_index": row["pool_index"],
                "leg_indices": members,
                "surface": _vector(row.get("surface"), "expiry_surface", "pool.surface"),
                "risk": _risk(row.get("risk"), leg_indices, "pool.risk"),
            }
        )
    return result


def _context(value, leg_indices):
    source = _object(value, "structural_context")
    _reject_forbidden(source, "structural_context")

    def ref(value):
        index = _index(value, "structural_context.leg_index")
        if index not in leg_indices:
            raise ProjectionError("operation context refers to absent leg")
        return index

    def status(value):
        if value not in STATUSES:
            raise ProjectionError("unregistered operation status")
        return value

    result = {
        "inventory_relations": [],
        "action_statuses": [],
        "candidate_links": [],
        "quantity_specific_legality_not_inferred": True,
        "execution_recheck_required": True,
    }
    for flag in ("quantity_specific_legality_not_inferred", "execution_recheck_required"):
        if source.get(flag) is not True:
            raise ProjectionError("common operation contract flags must remain true")
    for relation in _list(source.get("inventory_relations"), "inventory_relations"):
        result["inventory_relations"].append(
            {
                side: [
                    {
                        "leg_index": ref(r.get("leg_index")),
                        "quantity": _number(r.get("quantity"), "locked quantity"),
                    }
                    for r in _list(relation.get(side), side)
                ]
                for side in ("long_locks", "short_locks")
            }
        )
    for row in _list(source.get("action_statuses"), "action_statuses"):
        actions = _object(row.get("actions"), "actions")
        result["action_statuses"].append(
            {
                "leg_index": ref(row.get("leg_index")),
                "actions": {
                    action: {
                        key: status(_object(actions.get(action), action).get(key))
                        for key in STATUS_KEYS
                    }
                    for action in ACTIONS
                },
            }
        )
    for row in _list(source.get("candidate_links"), "candidate_links"):
        result["candidate_links"].append(
            {
                "leg_index": ref(row.get("leg_index")),
                "permission_status": status(row.get("permission_status")),
            }
        )
    return result


def _micro(value, common, profile):
    # Do not iterate, validate or copy other profiles, including their metadata.
    module = _object(_object(value, "micro_modules").get(profile), "micro_modules." + profile)
    width = PROFILE_WIDTHS[profile]
    result = {"legs": [], "expiry_pools": []}

    def rows_for(kind, index_key, allowed):
        rows = {}
        for row in _list(module.get(kind), "micro." + kind):
            row = _object(row, "micro row")
            index = _index(row.get(index_key), "micro." + index_key)
            if index not in allowed or index in rows:
                raise ProjectionError("duplicate or unbound active micro row")
            rows[index] = row
        return rows

    def encoded(row, names, active_width, row_present):
        if row is None or not row_present:
            return [0.0] * len(names)
        present = _bool(row.get("component_present"), "micro.component_present")
        if not present:
            return [0.0] * len(names)
        raw_names = _list(row.get("names"), "micro.names")
        raw_values = _list(row.get("values"), "micro.values")
        if len(raw_names) < active_width or len(raw_values) < active_width:
            raise ProjectionError("active micro component has truncated coordinates")
        _names(raw_names[:active_width], names[:active_width], "micro.names")
        values = _numbers(raw_values[:active_width], active_width, "micro.values")
        for i, name in enumerate(names[:active_width]):
            if name.endswith("_valid"):
                if values[i] not in (0, 1):
                    raise ProjectionError("active micro mask is not binary")
                if (
                    name not in ("bid_price_valid", "ask_price_valid")
                    and values[i] == 0
                    and values[i - 1] != 0
                ):
                    raise ProjectionError("invalid active micro value is not the C6 zero placeholder")
        return values + [0.0] * (len(names) - active_width)

    legs = rows_for("legs", "leg_index", {x["leg_index"] for x in common["legs"]})
    for row in common["legs"]:
        result["legs"].append(
            {
                "row_present": row["row_present"],
                "leg_index": row["leg_index"],
                "names": list(LEG_NAMES),
                "values": encoded(legs.get(row["leg_index"]), LEG_NAMES, width, row["row_present"]),
            }
        )
    pools = (
        rows_for("expiry_pools", "pool_index", {x["pool_index"] for x in common["expiry_pools"]})
        if profile == "M3"
        else {}
    )
    for row in common["expiry_pools"]:
        result["expiry_pools"].append(
            {
                "row_present": row["row_present"],
                "pool_index": row["pool_index"],
                "names": list(POOL_NAMES),
                "values": encoded(pools.get(row["pool_index"]), POOL_NAMES, 8, row["row_present"]),
            }
        )
    return result


def _initial_capital(audit):
    def mapping(value):
        return value if isinstance(value, dict) else {}

    raw = mapping(mapping(audit.get("raw_state")).get("exact_ledger_facts"))
    exported = mapping(audit.get("account_export"))
    # Some saved exports use this key for a descriptive audit string, not facts.
    ledger = mapping(exported.get("full_raw_ledger_and_quote_consumption"))
    candidates = [
        x.get("initial_capital")
        for x in (raw, exported, ledger)
        if x.get("initial_capital") is not None
    ]
    if not candidates:
        return None
    try:
        numbers = [Decimal(str(x)) for x in candidates]
    except InvalidOperation as exc:
        raise ProjectionError("invalid audit initial capital") from exc
    if any(not x.is_finite() or x <= 0 or x != numbers[0] for x in numbers):
        raise ProjectionError("conflicting or invalid exact initial capital")
    return str(numbers[0])


def _identity_bindings(common, audit):
    """H preview indices are positions in these exact saved identity tables."""
    for kind, index_key, audit_key in (
        ("legs", "leg_index", "leg_ids"),
        ("expiry_pools", "pool_index", "pool_ids"),
    ):
        identities = _list(audit.get(audit_key), "audit." + audit_key)
        if any(not isinstance(identity, str) or not identity for identity in identities):
            raise ProjectionError(f"audit.{audit_key}: expected nonempty identity strings")
        if len(identities) != len(set(identities)):
            raise ProjectionError(f"audit.{audit_key}: duplicate identities")
        indices = [row[index_key] for row in common[kind]]
        if len(indices) != len(identities) or indices != list(range(len(identities))):
            raise ProjectionError(f"{kind}: indices must match audit.{audit_key} positions 0..n-1")
