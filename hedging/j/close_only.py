"""Approved J hybrid action and persistent close-only routing.

The policy chooses an intent, never an accounting authority string.  Orders are
submitted through the existing Decimal ledger.  This module has no market
reader, clock guess, optimizer or trained network.
"""

from __future__ import annotations

from copy import deepcopy
import math
from ..core.option_account import MissingInput, Rejected

VERSION = "HD-J-HYBRID-RUNTIME-20261119-v1"


def hybrid_action_record(branch, branch_probability, controls=None, conditional_logprob=None):
    """Record the sampled hybrid action, not a repaired execution.

    ``branch_probability`` is probability of the branch actually sampled.
    A continuous density's logarithm may be positive.  No evaluation policy or
    probability is fabricated by this helper.
    """
    if branch not in {"continue", "full_exit"}:
        raise ValueError("unknown hybrid branch")
    if not isinstance(branch_probability, (float, int)) or isinstance(branch_probability, bool):
        raise ValueError("sampled-branch probability must be numeric")
    probability = float(branch_probability)
    if not math.isfinite(probability) or not 0 < probability <= 1:
        raise ValueError("sampled branch must have finite positive probability")
    branch_logprob = math.log(probability)
    if branch == "full_exit":
        if controls is not None or conditional_logprob is not None:
            raise ValueError("full_exit has no continuous sample or density")
        sampled_controls = None
        joint = branch_logprob
    else:
        if controls is None or len(controls) != 6:
            raise ValueError("continue requires six controls")
        sampled_controls = [float(v) for v in controls]
        if not all(math.isfinite(v) for v in sampled_controls):
            raise ValueError("finite controls required")
        if not all(-1 <= v <= 1 for v in sampled_controls[:3]) or not all(
            0 <= v <= 1 for v in sampled_controls[3:]
        ):
            raise ValueError("controls outside the approved domains")
        if conditional_logprob is None or not math.isfinite(float(conditional_logprob)):
            raise ValueError("continue requires conditional joint six-control log density")
        conditional_logprob = float(conditional_logprob)
        joint = branch_logprob + conditional_logprob
    return dict(
        version=VERSION,
        sampled_branch=branch,
        sampled_branch_probability=probability,
        branch_logprob=branch_logprob,
        continuous_controls=sampled_controls,
        conditional_continuous_logprob=conditional_logprob,
        joint_logprob=joint,
        actor_selection=True,
        actual_route=None,
    )


def execution_record(action, actual_route):
    """Preserve the latent sampled action when continue happens to flatten."""
    result = deepcopy(action)
    result["actual_route"] = actual_route
    return result


def environment_action_record(source):
    if source not in {"persistent_exit", "loss_trigger", "uniform_terminal", "entry_cleanup"}:
        raise ValueError("unknown environment source")
    return dict(
        version=VERSION,
        actor_selection=False,
        source=source,
        sampled_branch=None,
        continuous_controls=None,
        branch_logprob=None,
        conditional_continuous_logprob=None,
        joint_logprob=None,
    )


def _event(account, event, **detail):
    account.__dict__.setdefault("j_exit_events", []).append(dict(at=account.now, event=event, **detail))


def _live_inventory(account):
    return {
        cid: dict(long=p.long, short=p.short)
        for cid, p in sorted(account.positions.items())
        if p.long or p.short
    }


def _intent(account):
    intent = getattr(account, "j_exit_intent", None)
    if not isinstance(intent, dict) or intent.get("version") != VERSION:
        raise Rejected("no supervisor-accepted J exit intent")
    if intent.get("product") != account.product:
        raise Rejected("exit intent/account product mismatch")
    return intent


def exit_status(account):
    """No valuation query: observing lifecycle cannot change a risk latch."""
    intent = getattr(account, "j_exit_intent", None)
    inventory = _live_inventory(account)
    pending = [
        o.order_id
        for o in sorted(account.orders.values(), key=lambda o: o.sequence)
        if o.status == "pending"
    ]
    obligations = bool(
        inventory or pending or account.order_freeze or account.registrations or account.fee_payable
    )
    core_ids = set(intent.get("core_ids", [])) if intent else set(getattr(account, "j_core_ids", []))
    core_remaining = any(cid in core_ids for cid in inventory)
    if not intent:
        mode = "managed"
    elif not obligations:
        mode = "closed_wait_score"
    elif intent.get("owner") == "mandatory_control":
        mode = "mandatory_control"
    else:
        mode = "liquidating"
    return dict(
        mode=mode,
        exit_requested=bool(intent),
        exit_complete=bool(intent) and not obligations,
        core_empty=not core_remaining,
        inventory=inventory,
        pending_orders=pending,
        order_freeze=account.order_freeze,
        fee_payable=account.fee_payable,
        registrations=list(sorted(account.registrations)),
    )


def assert_new_open_allowed(account, contract_id):
    """Guard for the caller's ordinary submission route, not the raw ledger."""
    if getattr(account, "j_exit_intent", None):
        raise Rejected("accepted exit is persistent: reopening is prohibited")
    core_ids = set(getattr(account, "j_core_ids", []))
    if core_ids and not any(
        account.positions[c].long or account.positions[c].short
        for c in core_ids
        if c in account.positions
    ):
        raise Rejected("core empty: existing auxiliary inventory is close-only")
    if (
        contract_id not in account.contracts
        or account.contracts[contract_id].product != account.product
    ):
        raise Rejected("managed-product contract required")


def accept_exit_intent(account, intent_id, core_ids=()):
    """Trusted supervisor admission, independent of quote/Greeks completeness.

    No filled quantity, fee, available cash or registration is changed here.
    Cancelling a conflicting ordinary order is a request; it releases nothing.
    The caller, not the policy, owns this trusted routing entry point.
    """
    if not isinstance(intent_id, str) or not intent_id:
        raise Rejected("unique nonempty intent identity required")
    existing = getattr(account, "j_exit_intent", None)
    if existing:
        if existing["intent_id"] != intent_id:
            raise Rejected("accepted exit cannot be replaced by another policy intent")
        return exit_status(account)
    account._at()
    if any(c.product != account.product for c in account.contracts.values()):
        raise Rejected("exit scope contains another product")
    core_ids = list(sorted(set(core_ids or getattr(account, "j_core_ids", ()))))
    if not set(core_ids).issubset(account.contracts):
        raise Rejected("unknown core identity")
    account.j_core_ids = core_ids
    account.j_exit_intent = dict(
        version=VERSION,
        intent_id=intent_id,
        product=account.product,
        accepted_at=account.now,
        owner="voluntary_full_exit",
        authority="voluntary_full_exit:" + intent_id,
        core_ids=core_ids,
        accepted_without_full_cost_certificate=True,
    )
    for order in sorted(account.orders.values(), key=lambda o: o.sequence):
        if order.status == "pending" and order.mode == "ordinary":
            account.request_cancel(order.order_id)
    _event(
        account,
        "exit_intent_accepted",
        intent_id=intent_id,
        cost_certificate="unknown_or_partial_not_imputed",
        actor_logprob_emitted=False,
    )
    return exit_status(account)


def submit_exit_close(account, order_id, contract_id, action, quantity, *, allow_reduce=True):
    """Narrow capability: only actual, currently unreserved closing inventory."""
    intent = _intent(account)
    if intent["owner"] != "voluntary_full_exit":
        raise Rejected("mandatory controller owns submission after takeover")
    if action not in {"buy_close", "sell_close"}:
        raise Rejected("voluntary exit authorization is close-only")
    if contract_id not in account.positions or contract_id not in account.contracts:
        raise Rejected("unknown actual inventory")
    if account.contracts[contract_id].product != intent["product"]:
        raise Rejected("exit contract outside managed product")
    if type(quantity) is not int or quantity < 1 or quantity > account.closeable(contract_id, action):
        raise Rejected("exit quantity exceeds actual unreserved closeable inventory")
    order = account.submit(
        order_id,
        contract_id,
        action,
        quantity,
        mode="disposal",
        authority=intent["authority"],
        allow_reduce=allow_reduce,
    )
    _event(
        account,
        "exit_close_submitted",
        order_id=order_id,
        contract_id=contract_id,
        action=action,
        accepted=order.accepted,
    )
    return order


def takeover(account, source):
    if source not in {"loss_trigger", "uniform_terminal"}:
        raise Rejected("only registered common controllers can take over")
    intent = _intent(account)
    intent["owner"] = "mandatory_control"
    intent["takeover_source"] = source
    intent["takeover_at"] = account.now
    _event(
        account,
        "mandatory_takeover",
        source=source,
        original_intent_id=intent["intent_id"],
        actor_logprob_emitted=False,
    )
    return exit_status(account)


def process_exit_event(
    account, *, cancel_acknowledgements=(), sequence=None, fill_limit_per_order=None
):
    """Process already-known event state; never advances or reads a market clock.

    Caller first advances the verified session and applies known quotes/rules.
    Existing eligible orders fill before explicit cancellation acknowledgements.
    New orders are submitted afterward, and cannot fill before their one-second
    activation.  Failed legs do not block unrelated legal closing legs.
    """
    intent = _intent(account)
    fills, cancellations, submitted, blocked = [], [], [], []
    for order in sorted(list(account.orders.values()), key=lambda o: o.sequence):
        if order.status != "pending":
            continue
        amount = (
            order.remaining
            if fill_limit_per_order is None
            else min(order.remaining, fill_limit_per_order)
        )
        try:
            filled = account.fill(order.order_id, quantity=amount, allow_reduce=True)
            if filled:
                fills.append(dict(order_id=order.order_id, quantity=filled))
        except (Rejected, MissingInput) as exc:
            blocked.append(dict(order_id=order.order_id, stage="existing_fill", reason=str(exc)))
    for oid in cancel_acknowledgements:
        order = account.orders.get(oid)
        if order is None:
            raise Rejected("unknown cancellation acknowledgement")
        if order.status != "pending":
            continue
        if order.mode != "ordinary":
            raise Rejected("policy route cannot acknowledge another disposal authority's cancellation")
        account.confirm_cancel(oid)
        cancellations.append(oid)

    conflict = [
        o.order_id for o in account.orders.values() if o.status == "pending" and o.mode == "ordinary"
    ]
    if conflict:
        blocked.append(
            dict(
                stage="await_cancel",
                orders=conflict,
                reason="ordinary cancellation acknowledgement not received",
            )
        )
    if not conflict and intent["owner"] == "voluntary_full_exit":
        ids = list(sorted(account.positions)) if sequence is None else list(sequence)
        if len(set(ids)) != len(ids) or not set(ids).issubset(account.positions):
            raise Rejected("invalid closing sequence")
        for cid in ids:
            for action in ("buy_close", "sell_close"):
                qty = account.closeable(cid, action)
                if qty < 1:
                    continue
                if not account.market_open:
                    blocked.append(
                        dict(contract_id=cid, action=action, stage="submit", reason="market closed")
                    )
                    continue
                next_number = len(account.orders) + 1
                oid = f"JEXIT:{intent['intent_id']}:{next_number}:{cid}:{action}"
                try:
                    order = submit_exit_close(account, oid, cid, action, qty)
                    submitted.append(dict(order_id=oid, quantity=order.accepted))
                except (Rejected, MissingInput) as exc:
                    blocked.append(
                        dict(contract_id=cid, action=action, stage="submit", reason=str(exc))
                    )
    state = exit_status(account)
    _event(
        account,
        "exit_event",
        fills=fills,
        cancellations=cancellations,
        submitted=submitted,
        blocked=blocked,
        mode=state["mode"],
        actor_logprob_emitted=False,
    )
    return dict(
        fills=fills,
        cancellations=cancellations,
        submitted=submitted,
        blocked=blocked,
        state=state,
        actor_record=environment_action_record(
            "persistent_exit"
            if intent["owner"] == "voluntary_full_exit"
            else intent.get("takeover_source", "loss_trigger")
        ),
    )
