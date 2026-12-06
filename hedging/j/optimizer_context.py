"""Causal control units and atomic permissions for the effective J learner.

This is action semantics, not an optimizer result. Current cash, market C6
publication clocks, and quantity-specific funding/path statuses are preserved.
"""

from copy import deepcopy
import math

VERSION = "HD-J-EFFECTIVE-OPTIMIZER-CONTEXT-20261120-v2"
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
ACTIONS = ("buy_open", "buy_close", "sell_open", "sell_close")


def config_values(config):
    values = [
        *config.risk_scales,
        config.cost_scale,
        config.stress_scale,
        config.intervention_max,
        config.stress_max,
        config.margin_max,
        config.epsilon,
    ]
    if len(values) != len(NUMERIC_NAMES) or any(
        isinstance(x, bool) or not math.isfinite(float(x)) or float(x) <= 0 for x in values
    ):
        raise ValueError("Effective pilot requires nine known positive control units")
    return [float(x) for x in values]


def quote_signature(account):
    # Exactly the exogenous signature checked by CallbackEpisodeEngine before
    # running a continue plan. It is not inferred from the selected quantity.
    return tuple((cid, q.tick_id) for cid, q in sorted(account.quotes.items()))


def build_optimizer_context(planner, engine, assembled, *, aux_enabled):
    risk = getattr(planner, "scale_origin", {})
    cost = getattr(planner, "cost_scale_origin", {})
    ready = assembled is not None
    new_quote = quote_signature(engine.account) != engine.last_management_signature
    # Exact pre-solution domain collapse is exogenous to the sampled controls.
    # This includes the matched core-frozen/aux-disabled arm. A nonzero domain
    # that happens to solve to HOLD must never use this shortcut.
    ordinary_zero = False
    if ready:
        domain = planner._row_for_plan(assembled)["bounds_lots"]
        ordinary_zero = all(float(x) == 0.0 for x in domain["low"] + domain["high"])
    reason = (
        "missing_current_optimizer_inputs"
        if not ready
        else (
            "no_new_related_quote"
            if not new_quote
            else "all_ordinary_trade_bounds_zero" if ordinary_zero else "active_ordinary_domain"
        )
    )
    flags = dict(
        ready=ready,
        risk_locked=risk.get("status") == "account_gross_locked",
        cost_locked=cost.get("status") == "account_close_friction_locked",
        freeze_core=bool(planner.freeze_core),
        aux_enabled=bool(aux_enabled),
        continuous_action_effective=bool(ready and new_quote and not ordinary_zero),
    )
    current_risk = [None] * 3
    if ready:
        # These are held-position facts on the current qualified optimizer
        # clock, explicitly separate from the published C6 market clock.
        current_risk = [
            math.fsum(
                float(leg["quantity"]) * float(leg["unit_risk"][i])
                for leg in assembled["snapshot"]["legs"]
            )
            for i in range(3)
        ]
        if not all(math.isfinite(v) for v in current_risk):
            raise ValueError("Complete current input has nonfinite actual held risk")
    return dict(
        version=VERSION,
        numeric_names=list(NUMERIC_NAMES),
        raw_values=config_values(planner.config),
        product_reference_values=config_values(planner.product_config),
        numeric_masks=[1] * len(NUMERIC_NAMES),
        flags=flags,
        current_portfolio_risk_over_E0=current_risk,
        current_portfolio_risk_masks=[int(ready)] * 3,
        current_portfolio_risk_clock="current_qualified_optimizer_asof",
        continuous_action_effectiveness_reason=reason,
        ordinary_leg_domains=[],
        raw_control_map="r[:3]=2*S*z[:3]; u=uMax*z3; lambda=lambdaMax*z4; eta=etaMax*z5",
        known_at=str(engine.account.now),
        quantity_specific_feasibility_not_claimed=True,
        solver_output_read=False,
        market_publication_clock_unchanged=True,
    )


def _physical_permissions(cid, leg, rules, account, core_ids, direction, compatible):
    """Scope permissions, independently of a particular quantity or solvency.

    Quotes keep their separately declared published C6 status. A covered rule's
    explicit opening admission is a current domain fact; actual submit/fill
    still rechecks historical coverage, every cash freeze, and full margin.
    """
    out = dict(buy_open="fail", buy_close="pass", sell_open="fail", sell_close="pass")
    if cid in core_ids:
        return out
    if leg is None:
        # We have no complete current action domain. Never retain the legacy
        # unconditional short-open denial as if it described this optimizer.
        out.update(buy_open="unknown", sell_open="unknown")
        return out
    alive = any(
        c in account.positions and (account.positions[c].long or account.positions[c].short)
        for c in core_ids
    )
    if not alive or getattr(account, "j_exit_intent", None) or not compatible:
        return out
    quantity = leg["quantity"]
    if direction == "long":
        # Fixed orientations: covered short-only auxiliary, no long-to-short
        # crossing. Incumbent auxiliary longs remain reducible if encountered.
        rule = rules.get(cid)
        if rule and quantity <= 0:
            out["sell_open"] = "pass" if rule.get("new_open_admitted", True) else "fail"
    else:
        # The accepted short-core strategy retains its original auxiliary longs.
        out["buy_open"] = "pass" if quantity >= 0 else "fail"
    return out


def add_optimizer_observation(full, planner, engine, row, assembled, *, aux_enabled):
    """Return a detached observation with actual current J action semantics.

    Core physical closes remain allowed for full_exit and mandatory disposal;
    the ordinary continue-domain restriction is stored separately. This avoids
    falsely telling the learner that frozen core cannot ever be closed.
    """
    out = deepcopy(full)
    account = engine.account
    ctx = build_optimizer_context(planner, engine, assembled, aux_enabled=aux_enabled)
    plan_row = None if assembled is None else planner._row_for_plan(assembled)
    legs = {} if assembled is None else {x["contract_id"]: x for x in assembled["snapshot"]["legs"]}
    rules = {} if assembled is None else assembled.get("covered_short_rules", {})
    ids = out["audit"]["projection"]["audit"]["leg_ids"]
    # project_observation keeps these exact current-ID bindings in its audit.
    if len(ids) != len(out["actor_state"]["common"]["legs"]):
        raise ValueError("Projected leg identity binding changed")
    index = {cid: i for i, cid in enumerate(ids)}
    core_ids = (
        set(row["contract_ids"])
        | set(getattr(account, "j_core_ids", ()))
        | set(getattr(account, "j_core_lineage_ids", ()))
    )
    bounds = (
        {}
        if plan_row is None
        else {
            x["contract_id"]: (plan_row["bounds_lots"]["low"][i], plan_row["bounds_lots"]["high"][i])
            for i, x in enumerate(plan_row["snapshot"]["legs"])
        }
    )
    metadata = {
        x["contract_id"]: x["metadata"] for x in out["common_observation"]["audit"]["raw_state"]["legs"]
    }
    domains = []
    for cid in ids:
        leg = legs.get(cid)
        compatible = bool(metadata[cid].get("compatibility_valid"))
        physical = _physical_permissions(
            cid, leg, rules, account, core_ids, row["direction"], compatible
        )
        ordinary = deepcopy(physical)
        if leg is None:
            ordinary = {a: "unknown" if assembled is None else "fail" for a in ACTIONS}
        elif cid in core_ids or not aux_enabled:
            ordinary = {a: "fail" for a in ACTIONS}
        else:
            lo, hi = bounds.get(cid, (0.0, 0.0))
            q = leg["quantity"]
            # A nonzero interval asserts only domain support, not that a whole
            # lot or a particular sequence can pass the real ledger auditor.
            for action in ACTIONS:
                direction_enabled = hi > 0 if action.startswith("buy") else lo < 0
                orientation = (
                    (action == "buy_close" and q < 0)
                    or (action == "sell_close" and q > 0)
                    or (action == "buy_open" and q >= 0)
                    or (action == "sell_open" and q <= 0)
                )
                if not direction_enabled or not orientation:
                    ordinary[action] = "fail"
        domains.append(
            dict(
                leg_index=index[cid],
                physical_permissions=physical,
                ordinary_actions=ordinary,
                core=cid in core_ids,
                quantity_specific_funding="not_evaluated",
                quantity_specific_path="not_evaluated",
            )
        )
    ctx["ordinary_leg_domains"] = domains
    mapped = {x["leg_index"]: x for x in domains}
    for state_name in ("actor_state", "critic_state"):
        state = out[state_name]
        for item in state["operation_context"]["action_statuses"]:
            values = mapped[item["leg_index"]]["physical_permissions"]
            for action in ACTIONS:
                item["actions"][action]["permission"] = values[action]
                # Preserve original per-side quote, inventory and identity facts;
                # no whole/unit candidate has been audited to create this state.
                item["actions"][action]["funding"] = "not_evaluated"
                item["actions"][action]["path"] = "not_evaluated"
        for item in state["operation_context"]["candidate_links"]:
            rights = mapped[item["leg_index"]]["ordinary_actions"]
            item["permission_status"] = (
                "pass"
                if any(rights[a] == "pass" for a in ACTIONS)
                else "unknown" if any(rights[a] == "unknown" for a in ACTIONS) else "fail"
            )
        state["optimizer_context"] = deepcopy(ctx)
    if out["actor_state"] != out["critic_state"]:
        raise AssertionError("Actor/critic current state differs before critic-only objective context")
    out["audit"]["optimizer_observation"] = dict(
        version=VERSION,
        active_config_source="current_planner.config_after_causal_lock_before_actor",
        no_new_solution_or_future_data=True,
        current_financial_state_unchanged=True,
        physical_and_ordinary_permissions_separate=True,
        original_market_common_clock_preserved=True,
        original_projection_retained_as_pre_optimizer_semantics_audit=True,
        auxiliary_ablation_changes_only_ordinary_action_domain=not aux_enabled,
        numeric_names=list(NUMERIC_NAMES),
        flags=deepcopy(ctx["flags"]),
    )
    return out
