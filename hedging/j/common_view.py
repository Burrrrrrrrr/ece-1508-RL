"""C7-4(1): an explicit learner whitelist over the validated C6 state.

This module does not generate actions, fit preprocessing or call live accounts.
The common basis and optional M0--M3 modules are delivered separately; no
feature profile, critic permission or network architecture is selected here.
"""

from __future__ import annotations

from copy import deepcopy
import math
from . import state_blocks as c6

VERSION = "HD-C7-4-COMMON-v1"
PROFILES = {"M0": 12, "M1": 24, "M2": 38, "M3": 46}
STATUS_KEYS = ("permission", "identity", "quote", "inventory", "funding", "path")


def vector(block):
    """Only named encoded values and explicit validity; never raw_source."""
    if block is None:
        return None
    keys = ("names", "values", "masks", "flat_names", "flat_values", "width")
    out = {k: deepcopy(block[k]) for k in keys if k in block}
    if "categories" in block:
        out["categories"] = {
            k: {j: deepcopy(v[j]) for j in ("labels", "one_hot", "known")}
            for k, v in block["categories"].items()
        }
    for key in ("coverage_names", "coverage_values", "coverage_known", "component_present"):
        if key in block:
            out[key] = deepcopy(block[key])
    return out


def normalized_risk(block, leg_indices):
    if block is None:
        return None
    out = {}
    for name in ("delta_f", "gamma_f", "vega_raw"):
        row = block[name]
        out[name] = {
            "known_partial_over_E0": row["known_partial_over_E0"],
            "complete_over_E0": row["complete_over_E0"],
            "complete_valid": row["complete_valid"],
            "structural_zero": row["structural_zero"],
            "missing_leg_indices": [leg_indices[c] for c in row["missing_contract_ids"]],
        }
    return out


def _status(value):
    if isinstance(value, dict):
        value = value.get("status")
    return value if value in c6.STATUSES else "not_evaluated"


def _action_statuses(context):
    """Quantity-specific audit results are never inferred from a quote/mask."""
    context = context or {}
    results = {}
    for action in c6.ACTIONS:
        statuses = (context.get("actions", {}).get(action, {}) or {}).get("status", {})
        results[action] = {
            k: _status(statuses.get(k, context.get("action_" + k + "_status"))) for k in STATUS_KEYS
        }
        side = "buy" if action.startswith("buy") else "sell"
        explicit_quote = context.get(side + "_quote_status")
        if explicit_quote in c6.STATUSES:
            results[action]["quote"] = explicit_quote
    return results


def project_common_state(state):
    """Strip literal IDs, ledger, costs, diagnostic sources and previews.

    Relational integer indices remain structural context, not scalar prices.
    Optional micro modules are materialized for comparison, never activated.
    """
    indices = {r["contract_id"]: r["leg_index"] for r in state["legs"]}
    base = {
        "global_account": vector(state["global_account"]["numeric"]),
        "account_present": state["global_account"]["account_present"],
        "account_summary_present": state["global_account"]["summary_present"],
        "clock": {
            k: deepcopy(state["clock"][k])
            for k in ("snapshot_lag_seconds", "lag_valid", "current_book_same_segment", "market_open")
        },
        "legs": [],
        "orders": [],
        "core_reference": [],
        "expiry_pools": [],
        "market_rv": vector(state["market_rv"]),
        "portfolio_risk": normalized_risk(state["portfolio_risk"], indices),
    }
    modules = {p: {"legs": [], "expiry_pools": []} for p in PROFILES}
    for row in state["legs"]:
        base["legs"].append(
            {
                "row_present": row["row_present"],
                "leg_index": row["leg_index"],
                "pool_index": row["pool_index"],
                "identity": vector(row["identity"]),
                "unit_risk": vector(row["risk"]),
            }
        )
        micro = row["micro"]
        for profile, width in PROFILES.items():
            present = micro is not None and len(micro["values"]) >= width
            modules[profile]["legs"].append(
                {
                    "row_present": True,
                    "leg_index": row["leg_index"],
                    "component_present": present,
                    "names": list(micro["names"][:width]) if present else [],
                    "values": list(micro["values"][:width]) if present else [],
                }
            )
    for row in state["orders"]:
        base["orders"].append(
            {"row_present": True, "leg_index": row["leg_index"], "numeric": vector(row["numeric"])}
        )
    for row in state["core_reference"]:
        base["core_reference"].append(
            {"row_present": True, "leg_index": row["leg_index"], "numeric": vector(row["numeric"])}
        )
    for i, row in enumerate(state["expiry_pools"]):
        base["expiry_pools"].append(
            {
                "row_present": True,
                "pool_index": i,
                "leg_indices": list(row["leg_indices"]),
                "surface": vector(row["surface"]),
                "risk": normalized_risk(row["risk"], indices),
            }
        )
        micro = row["micro"]
        modules["M3"]["expiry_pools"].append(
            {
                "row_present": True,
                "pool_index": i,
                "component_present": micro is not None,
                "names": list(micro["names"]) if micro else [],
                "values": list(micro["values"]) if micro else [],
            }
        )
    relations = []
    for row in state["inventory_relations"]:
        relations.append(
            {
                side: [{"leg_index": x["leg_index"], "quantity": x["quantity"]} for x in row[side]]
                for side in ("long_locks", "short_locks")
            }
        )
    constraints = {
        "inventory_relations": relations,
        "action_statuses": [
            {"leg_index": row["leg_index"], "actions": _action_statuses(row["action_context"])}
            for row in state["legs"]
        ],
        "candidate_links": [
            {
                "leg_index": indices[str(c["contract_id"])],
                "permission_status": _status(c.get("permission_status", c.get("permission"))),
            }
            for c in state["action_context"]["candidates"]
        ],
        "quantity_specific_legality_not_inferred": True,
        "execution_recheck_required": True,
    }
    return {
        "common_inputs": base,
        "micro_modules": modules,
        "structural_context": constraints,
        "active_micro_profile": None,
        "critic_permissions_frozen": False,
        "fixed_total_tensor_width": None,
    }


def merge_metadata(account_metadata, market_metadata):
    """Fill absent pool/source fields, but never overwrite conflicting economics."""
    result = deepcopy(account_metadata or {})
    conflicts = []
    aliases = [
        ("K", "strike"),
        ("multiplier",),
        ("tick_size",),
        ("option_type",),
        ("product_id", "product"),
        ("terms_version_id", "terms_version"),
        ("pool_id",),
        ("pool_kind",),
        ("expiry_date", "expiry"),
        ("price_unit",),
        ("settlement_kind",),
        ("settlement_basis",),
        ("deliverable_mapping",),
        ("adjustment_series",),
    ]
    for cid, market in (market_metadata or {}).items():
        cid = str(cid)
        account = result.get(cid, {})
        disagreements = []
        for names in aliases:
            a = next((account[k] for k in names if account.get(k) is not None), None)
            b = next((market[k] for k in names if market.get(k) is not None), None)
            if a is None or b is None:
                continue
            if names[0] in ("K", "multiplier", "tick_size"):
                # Compare exact decimal representations; no market tolerance policy.
                from decimal import Decimal

                equal = Decimal(str(a)) == Decimal(str(b))
            elif names[0] == "expiry_date":
                equal = str(a)[:10] == str(b)[:10]
            else:
                equal = str(a) == str(b)
            if not equal:
                disagreements.append(names[0])
        if disagreements:
            conflicts.append(
                {
                    "contract_id": cid,
                    "fields": disagreements,
                    "status": "binding_missing",
                    "reason": "account_market_metadata_conflict",
                }
            )
            continue
        result[cid] = {**deepcopy(market), **{k: v for k, v in account.items() if v is not None}}
    return result, conflicts


def build_common_observation(bundle, market_result=None, *, branch="J"):
    """Pure bridge from a causally frozen account bundle and provider result."""
    if branch not in ("J", "H"):
        raise ValueError("branch must be J or H")
    if bundle.get("h_previews") or bundle.get("j_solver_output") is not None:
        raise ValueError("this-decision previews/solutions are outside the common basis")
    market_result = market_result or {}
    metadata, conflicts = merge_metadata(bundle.get("metadata"), market_result.get("metadata"))
    snapshots = deepcopy(market_result.get("snapshots", bundle.get("snapshots", [])))
    for conflict in conflicts:
        for snapshot in snapshots:
            snapshot.get("contracts", {}).pop(conflict["contract_id"], None)
    state = c6.build_state(
        bundle["decision_ns"],
        bundle["product_id"],
        account_facts=bundle.get("account_facts"),
        account_summary=bundle.get("account_summary"),
        core_reference=bundle.get("core_reference", ()),
        candidates=bundle.get("candidates", ()),
        observed_contracts=bundle.get("observed_contracts", ()),
        metadata=metadata,
        snapshots=snapshots,
        branch=branch,
        decision_segment_id=bundle.get("decision_segment_id"),
        market_open=bundle.get("market_open"),
    )
    projection = project_common_state(state)
    return {
        "version": VERSION,
        "branch": branch,
        **projection,
        "audit": {
            "product_id": state["product_id"],
            "decision_ns": state["decision_ns"],
            "clock": deepcopy(state["clock"]),
            "leg_ids": [r["contract_id"] for r in state["legs"]],
            "pool_ids": [r["pool_id"] for r in state["expiry_pools"]],
            "order_ids": [r["order_id"] for r in state["orders"]],
            "metadata_conflicts": conflicts,
            "market_coverage": deepcopy(market_result.get("coverage", {})),
            "source": deepcopy(bundle.get("source", {})),
            "account_export": deepcopy(bundle.get("audit", {})),
            "raw_state": state,
        },
    }


def check_finite_inputs(result):
    """Check learner-facing numeric material only; null denotes explicit unknown."""

    def walk(v):
        if isinstance(v, dict):
            return all(walk(x) for x in v.values())
        if isinstance(v, (list, tuple)):
            return all(walk(x) for x in v)
        return not isinstance(v, float) or math.isfinite(v)

    return all(walk(result[k]) for k in ("common_inputs", "micro_modules", "structural_context"))
