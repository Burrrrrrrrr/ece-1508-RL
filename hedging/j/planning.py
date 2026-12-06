"""Current-snapshot J decisions, using sequential previews from the common ledger."""

from dataclasses import asdict, fields
from decimal import Decimal

from .continuous import ControlConfig, Leg, Snapshot, coefficients, solve
from .integer_plans import build_candidates, exact_score, sequences


def control_config(frozen):
    """Read the named economic scales in a historical engineering/F1 record."""
    if isinstance(frozen, ControlConfig):
        return frozen
    names = {item.name for item in fields(ControlConfig)}
    return ControlConfig(**{key: value for key, value in frozen.items() if key in names})


def snapshot_from_row(row, *, freeze_core=True, freeze_auxiliary=False):
    """Parse an assembled risk row. Prices and margins are already CNY per lot."""
    source = row["snapshot"]
    rules = row.get("covered_short_rules") or {}
    legs = []
    for entry in source["legs"]:
        leg = dict(entry)
        rule = rules.get(leg["contract_id"])
        if rule is not None:
            call = rule["option_type"] == "C"
            kc, ka = Decimal(str(rule["core_strike"])), Decimal(str(rule["aux_strike"]))
            if (
                rule["option_type"] not in ("C", "P")
                or not rule["expiry"]
                or Decimal(str(rule["multiplier"])) <= 0
                or rule["pool_id"] != leg["pool_id"]
                or (call and kc > ka)
                or (not call and kc < ka)
            ):
                raise ValueError("Invalid historical covering series or strike relation")
            leg["cover_id"] = rule["core_id"]
            leg["covered_open_allowed"] = rule.get("new_open_admitted", True)
        if freeze_core and leg["role"] == "core":
            leg["closeable"] = 0
        legs.append(Leg(**leg))
    if set(rules) - {leg.contract_id for leg in legs}:
        raise ValueError("A covered permission references an absent contract")
    bounds = row.get("bounds_lots", {})
    if freeze_auxiliary:
        if not bounds:
            raise ValueError("A reduced lot domain requires registered bounds")
        bounds = {
            name: [0 if leg.role == "auxiliary" else v for leg, v in zip(legs, values, strict=True)]
            for name, values in bounds.items()
            if name in ("low", "high")
        }
    return Snapshot(
        **{name: source[name] for name in ("E0", "cash", "freeze", "fee_payable", "nav")},
        legs=tuple(legs),
        scenario_names=tuple(source["scenario_names"]),
        scenario_losses=tuple(tuple(v) for v in source["scenario_losses"]),
        lower=tuple(bounds.get("low", ())),
        upper=tuple(bounds.get("high", ()))
    )


def continue_plan(frame, controls, scales, *, preview=None, freeze_core=True, freeze_auxiliary=False):
    """Return signed orders, in execution order. A preview never commits a fill.

    A custom preview receives (ordered signed lots, mode). The default runs
    the common historical account on an isolated copy of the current frame.
    """
    from ..core import preview_signed

    if preview is None:
        preview = lambda orders, mode: preview_signed(frame, orders, mode=mode)
    row = frame.assembled
    if row is None or not row.get("snapshot"):
        return dict(route="input_unavailable", orders=())
    snapshot = snapshot_from_row(row, freeze_core=freeze_core, freeze_auxiliary=freeze_auxiliary)
    cfg = control_config(scales)
    cf = coefficients(snapshot)
    result = solve(snapshot, controls, cfg)
    if result["status"] != "optimal":
        return dict(route="solver_wait", orders=(), solver_status=result["status"])
    normalized = dict(
        row, snapshot=asdict(snapshot), bounds_lots=dict(low=cf["lo"].tolist(), high=cf["hi"].tolist())
    )
    scale_values = asdict(cfg)
    candidates = build_candidates(normalized, result["quantities"], controls, scale_values)
    feasible = []
    for item in candidates:
        n = item["quantities"]
        for seq in sequences(normalized, n):
            ordered = tuple((cid, n[cid]) for cid in seq)
            checked = preview(ordered, "ordinary")
            if checked["passed"]:
                cost = float(checked["cost_cny"])
                score = exact_score(
                    normalized, n, controls, scale_values, cost, checked["margin_after"]
                )
                feasible.append((score["objective"], cost, item["id"], ordered))
    for objective, cost, name, ordered in sorted(feasible):
        # Unit-by-unit and whole-order schedules must both pass the actual
        # funding audit and agree to within one fen at the same frozen tick.
        unit = tuple((cid, 1 if n > 0 else -1) for cid, n in ordered for _ in range(abs(n)))
        checked = preview(unit, "ordinary") if unit != ordered else {"passed": True, "cost_cny": cost}
        if checked["passed"] and abs(float(checked["cost_cny"]) - cost) <= 0.0100001:
            return dict(
                route="ordinary" if ordered else "hold",
                orders=ordered,
                plan_id=name,
                objective=objective,
                cost_cny=cost,
                continuous=result["quantities"],
            )
    return dict(route="funding_or_execution_wait", orders=(), continuous=result["quantities"])
