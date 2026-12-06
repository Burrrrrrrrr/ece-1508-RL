"""Join exogenous market inputs at t to the portfolio actually carried into t."""

from copy import deepcopy
from decimal import Decimal

from .execution import money
from .frames import DecisionFrame, civil
from .option_account import Contract, MissingInput, Position


def rebase_frame(adapter, event):
    """A numerical row's per-lot Greeks and fixed repricing columns are market inputs.

    Rebuild account quantities, alpha-independent risk totals, prices, eligibility,
    bound lengths, consumption, exact fees, available cash and dynamic reserve on
    the live book. Never use a previously recorded action, aggregate loss or reward.
    """
    raw = event.get("market_frame")
    if raw is None and civil(adapter.frame.asof) == civil(event["at"]):
        raw = adapter.frame
    if raw is None:
        raise MissingInput("No assembled market input at this exact decision timestamp")
    t = (
        raw
        if isinstance(raw, DecisionFrame)
        else DecisionFrame(raw["assembled"], raw["intake"], raw.get("metadata", {}))
    )
    ledger = adapter.account
    if t.request_id != adapter.frame.request_id or civil(t.asof) != ledger.now:
        raise ValueError("Only a matching request and exact as-of market frame can be rebased")
    source = t.assembled
    s = source["snapshot"]
    original_capital = money(s["E0"])
    if original_capital != ledger.initial_capital:
        raise MissingInput("Normalized risk/scenario units require original capital in this request")
    records = {r["contract_id"]: r for r in t.intake.get("candidates", []) + t.intake.get("holds", [])}
    prices = {r["contract_id"]: r for r in source["repricing_inputs"]}
    cores = {
        l["contract_id"] for l in adapter.frame.assembled["snapshot"]["legs"] if l["role"] == "core"
    }
    cores.update(adapter.frame.metadata.get("initial_core_lineage_ids", []))
    ids = [l["contract_id"] for l in s["legs"]]
    if any((p.short or p.long) and cid not in ids for cid, p in ledger.positions.items()):
        raise MissingInput("Available market risk columns omit a carried contract")
    rules = source.get("covered_short_rules", {})
    # Check every identity before installing newly eligible contracts on the account.
    bound = {}
    for cid in ids:
        if not adapter.adjustments.quote_allowed(cid):
            raise MissingInput("Historical terms are unresolved for " + cid)
        row = records.get(cid)
        if not row or cid not in prices:
            raise MissingInput("No causal pricing/contract evidence for " + cid)
        c = Contract(
            cid,
            t.product_id,
            money(row["multiplier"]),
            money(row["tick_size"]),
            row["option_type"],
            money(row["strike"]),
            row["expiry"],
        )
        if cid in ledger.contracts and ledger.contracts[cid] != c:
            raise MissingInput(
                "Changed historical terms require the approved adjustment operator: " + cid
            )
        q = adapter.market_book.get(cid)
        if not q:
            raise MissingInput("No observed market quote for " + cid)
        if row["quote"]["tick_id"] != q.tick_id or prices[cid]["quote_tick_id"] != q.tick_id:
            raise MissingInput("Risk/price input does not match the live raw quote ID: " + cid)
        if not row.get("risk", {}).get("ready") or prices[cid]["risk_tick_id"] != row["risk"].get(
            "tick_id"
        ):
            raise MissingInput("Missing verified pricing-risk lineage for " + cid)
        bound[cid] = (c, q)
    for cid, (c, q) in bound.items():
        if cid not in ledger.contracts:
            ledger.contracts[cid] = c
            ledger.positions[cid] = Position()
            ledger.update_quote(q)
    a = deepcopy(ledger)
    nav = a.valuation()
    if nav["nav"] is None or not nav["reliable"]:
        raise MissingInput("Live ordinary frame requires reliable pre-action NAV")
    reserve = a.disposal_reserve()
    if not reserve["known"]:
        raise MissingInput("Live disposal reserve is unknown")
    before_margin = a._margin()
    legs = []
    kept = []
    holds = []
    candidates = []
    total = [0.0, 0.0, 0.0]
    for i, source_leg in enumerate(s["legs"]):
        cid = ids[i]
        p = a.positions[cid]
        if p.long and p.short:
            raise MissingInput("Gross long and short in the same contract need separate action buckets")
        n = p.long - p.short
        if not n and cid in cores:
            continue
        role = "core" if cid in cores else "auxiliary"
        close_action = "buy_close" if n < 0 else "sell_close"
        closeable = a.closeable(cid, close_action)
        c, q = bound[cid]
        if not q.side_valid("buy", False) or not q.side_valid("sell", False):
            raise MissingInput("Missing two-sided price needed by the continuous solver")
        leg = dict(
            source_leg,
            quantity=n,
            closeable=closeable,
            role=role,
            mid_cny=float((q.ask + q.bid) * c.multiplier / 2),
            halfspread_cny=float((q.ask - q.bid) * c.multiplier / 2),
        )
        margin = Decimal(0)
        if n < 0 or cid in rules:
            margin = a.margin_model({cid: Position(short=1)}, {}, a.now).amount
        leg["short_margin_cny"] = float(margin)
        actions = {}
        if n > 0:
            actions["sell"] = "sell_close"
        if n < 0:
            actions["buy"] = "buy_close"
        if role == "auxiliary" and cid not in rules and n >= 0:
            actions["buy"] = "buy_open"
        if (
            role == "auxiliary"
            and cid in rules
            and n <= 0
            and rules[cid].get("new_open_admitted", True)
        ):
            actions["sell"] = "sell_open"
        for side in ("buy", "sell"):
            leg[side + "_consumed"] = int(a.consumed.get((cid, side, q.tick_id), 0))
            leg[side + "_depth"] = leg[side + "_fee_cny"] = None
            if side in actions:
                try:
                    a._quote(cid, side)
                    leg[side + "_fee_cny"] = float(a._fee(cid, actions[side], 1).amount)
                    leg[side + "_depth"] = q.ask_depth if side == "buy" else q.bid_depth
                except MissingInput:
                    pass
        kept.append(i)
        legs.append(leg)
        row = dict(records[cid], signed_current_qty=n, closeable=closeable, role=role)
        # Discard archived action-dependent monetary/eligibility fields. Recreate
        # them for this portfolio instead of carrying another policy's fills.
        for k in (
            "fee_components",
            "fee_error",
            "one_lot_impact",
            "one_lot_mid_friction",
            "one_lot_premium",
        ):
            row.pop(k, None)
        active = close_action if n else actions.get("buy", actions.get("sell"))
        row["action"] = active
        side = active.split("_")[0] if active else None
        ready = bool(side and leg[side + "_fee_cny"] is not None)
        row.update(
            direction_execution_ready=ready,
            action_reasons=[] if ready else ["missing_action_side"],
            fee_amount=str(a._fee(cid, active, 1).amount) if ready else None,
            fee_version=a._fee(cid, active, 1).version if ready else None,
            consumed_lots=leg[side + "_consumed"] if side else None,
            per_short_margin_release=str(margin),
        )
        (holds if n else candidates).append(row)
        total = [value + n * w for value, w in zip(total, leg["unit_risk"])]
    cash_cap = float(a.cash) + sum(
        l["closeable"] * (l["mid_cny"] - l["halfspread_cny"])
        for l in legs
        if l["quantity"] > 0 and l["sell_depth"]
    )
    surviving = {l["pool_id"] for l in legs if l["role"] == "core"}
    lo = []
    hi = []
    for l in legs:
        cid = l["contract_id"]
        limit = l["closeable"]
        low = -limit if l["quantity"] > 0 and l["sell_depth"] else 0
        high = limit if l["quantity"] < 0 and l["buy_depth"] else 0
        if l["role"] == "auxiliary" and l["pool_id"] in surviving:
            if cid in rules and l["sell_depth"]:
                core = rules[cid]["core_id"]
                used = sum(
                    a.positions[k].short
                    for k, r in rules.items()
                    if r["core_id"] == core and k in a.positions
                )
                low = -max(0, a.positions[core].long - used)
            elif l["buy_depth"] and l["quantity"] >= 0:
                high = cash_cap / (l["mid_cny"] + l["halfspread_cny"])
        lo.append(low)
        hi.append(high)
    # Historical repriced_losses stores negative *one-long-lot* mark change / E0.
    # Columns stay valid for new holdings. Portfolio scenario loss is evaluated
    # later as A @ actual_inventory; restrict columns to the same ordered legs.
    matrix = [[row[i] for i in kept] for row in s["scenario_losses"]]
    snap = dict(
        s,
        E0=float(a.initial_capital),
        cash=float(a.cash),
        fee_payable=float(a.fee_payable),
        freeze=float(a.order_freeze),
        nav=float(nav["nav"]),
        legs=legs,
        scenario_losses=matrix,
    )
    assembled = dict(
        source,
        snapshot=snap,
        repricing_inputs=[prices[ids[i]] for i in kept],
        bounds_lots=dict(low=lo, high=hi),
        baseline_margin_cny=float(before_margin.amount),
        baseline_available_cash_cny=float(a._available()),
        current_dynamic_reserve_cny=str(reserve["reserve"]),
        planning_reserve_floor_cny=float(a.initial_capital * Decimal(".05")),
        planning_margin_cap_cny=float(nav["nav"] * Decimal(".5")),
        core_ids=sorted(cores),
    )
    finance = dict(
        E0=str(a.initial_capital),
        cash=str(a.cash),
        fee_payable=str(a.fee_payable),
        order_freeze=str(a.order_freeze),
        available_cash=str(a._available()),
        margin=str(before_margin.amount),
        margin_version=before_margin.version,
        reserve=str(reserve["reserve"]),
        valuation=nav,
        checked_risk_triggered=a.risk_triggered,
        pending_order_count=sum(o.status == "pending" for o in a.orders.values()),
        registrations_count=len(a.registrations),
    )
    eligible = [
        l["contract_id"]
        for l in legs
        if l["role"] == "auxiliary" and (l["buy_depth"] or l["sell_depth"])
    ]
    intake = dict(
        request_id=t.request_id,
        product_id=t.product_id,
        asof=t.asof,
        direction=t.intake.get("direction"),
        ordinary_joint_inputs_ready=True,
        finance=finance,
        holds=holds,
        candidates=candidates,
        eligible_aux_ids=eligible,
        held_risk_over_E0=dict(zip(("delta", "gamma", "vega"), total)),
    )
    ledger.covered_aux_rules = {**getattr(ledger, "covered_aux_rules", {}), **deepcopy(rules)}
    return DecisionFrame(assembled, intake, dict(adapter.frame.metadata)).with_account(ledger)
