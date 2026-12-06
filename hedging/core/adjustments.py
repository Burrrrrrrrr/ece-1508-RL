"""Bounded, evidence-driven migration of held ETF option contract terms.

The adapter changes terms at effectiveness, never creates a roll or cash flow.
Old-unit market anchors are archived, not mechanically rescaled. Pending old-unit
orders retain their quantities/freezes and are suspended through an exclusive
deadline; cancellation/reissue requires an explicit later external decision.
"""

from __future__ import annotations
from decimal import Decimal as D
from .option_account import OptionAccount, Contract, Position, Margin, MissingInput, Rejected
from .replay_account import ReplayAccount
from .frames import civil
from .coverage import GuardedAccount

VERSION = "HD-C7-P5-HELD-ADJUSTMENT-20261006-v1"


class AdjustmentMarginGuard:
    def __init__(self, base):
        self.base = base
        self.affected = {}  # cid -> current version: old facts are inadmissible.
        self.current_facts = {}

    def mark_changed(self, cid, signature, effective_at, event_id):
        self.affected[cid] = {
            "signature": signature,
            "effective_at": effective_at,
            "event_id": event_id,
        }
        self.current_facts.pop(cid, None)

    def admit_reference(self, cid, *, amount, known_at, signature, version):
        if cid not in self.affected or signature != self.affected[cid]["signature"]:
            raise MissingInput("adjusted margin reference terms do not match")
        if not isinstance(amount, D) or not amount.is_finite() or amount <= 0 or not version:
            raise MissingInput("explicit positive adjusted short-margin amount/version required")
        if civil(known_at) < civil(self.affected[cid]["effective_at"]):
            raise MissingInput("adjusted funding reference cannot predate effective terms")
        self.current_facts[cid] = {
            "amount": amount,
            "known_at": known_at,
            "signature": signature,
            "version": version,
        }

    def additive_per_short(self, cid, at):
        if cid not in self.affected:
            method = getattr(self.base, "additive_per_short", None)
            if method is None:
                raise MissingInput("base margin has no additive reference")
            return method(cid, at)
        fact = self.current_facts.get(cid)
        if fact is None or civil(fact["known_at"]) > civil(at):
            raise MissingInput(cid + ": adjusted funding reference unknown/not yet known")
        return fact["amount"]

    per_contract_amount = additive_per_short

    def __call__(self, positions, registrations, at):
        if registrations:
            raise MissingInput("adjustment adapter cannot infer registered-combination migration")
        unaffected = {
            cid: Position(p.long, 0 if cid in self.affected else p.short)
            for cid, p in positions.items()
        }
        base = self.base(unaffected, registrations, at)
        extra = D(0)
        versions = [base.version]
        for cid, p in positions.items():
            if cid in self.affected and p.short:
                extra += p.short * self.additive_per_short(cid, at)
                versions.append(self.current_facts[cid]["version"])
        return Margin(base.amount + extra, VERSION + ":" + "+".join(versions))


class _AdjustmentAware:
    def update_quote(self, quote):
        boundary = getattr(self, "adjustment_effective_at", {}).get(quote.contract_id)
        if boundary is not None and civil(quote.source_time) < civil(boundary):
            raise Rejected("quote belongs to previous contract-term epoch")
        return super().update_quote(quote)


class AdjustedOptionAccount(_AdjustmentAware, OptionAccount):
    pass


class AdjustedReplayAccount(_AdjustmentAware, ReplayAccount):
    pass


class AdjustedGuardedAccount(_AdjustmentAware, GuardedAccount):
    """Compose the existing coverage and version guards."""


def signature(contract):
    return (
        contract.contract_id,
        contract.product,
        contract.option_type,
        contract.strike,
        contract.multiplier,
        contract.tick_size,
        contract.expiry,
    )


def apply_adjustment(account, event):
    """Atomically apply known/effective, fully matched contract-version mappings.

    event fields: event_id, announcement_date, known_at (explicit availability
    assumption permitted when labelled), known_at_basis, effective_at,
    rows [{contract_id, old_contract: Contract, new_contract: Contract,
           source_ids, mapping_basis}]. Returns a disclosed non-applied result
    for missing evidence or premature calls; an inconsistent mapping is not used.
    """
    event_id = event.get("event_id")
    result = {"event_id": event_id, "adapter_version": VERSION, "status": "not_applied", "reason": None}
    if event_id in getattr(account, "applied_adjustment_events", {}):
        return {**result, "status": "already_applied", "reason": "idempotent_event"}
    required = ("event_id", "known_at", "effective_at", "known_at_basis", "rows")
    if any(event.get(k) is None for k in required) or not event.get("rows"):
        return {**result, "reason": "evidence_unknown"}
    at = account._at()
    if civil(at) < civil(event["known_at"]):
        return {**result, "reason": "announcement_not_yet_known"}
    if civil(at) < civil(event["effective_at"]):
        return {**result, "reason": "announced_not_effective"}
    rows = event["rows"]
    if len({r.get("contract_id") for r in rows}) != len(rows):
        return {**result, "reason": "duplicate_contract_mapping"}
    for row in rows:
        cid = row.get("contract_id")
        old, new = row.get("old_contract"), row.get("new_contract")
        if not isinstance(old, Contract) or not isinstance(new, Contract) or not row.get("source_ids"):
            return {**result, "reason": "terms_or_sources_unknown"}
        if cid not in account.contracts or signature(account.contracts[cid]) != signature(old):
            return {**result, "reason": "old_terms_mismatch"}
        if any(
            getattr(old, k) != getattr(new, k)
            for k in ("contract_id", "product", "option_type", "expiry", "tick_size")
        ):
            return {**result, "reason": "unsupported_identity_or_tick_change"}
    if type(account) is GuardedAccount:
        account.__class__ = AdjustedGuardedAccount
    elif type(account) is ReplayAccount:
        account.__class__ = AdjustedReplayAccount
    elif type(account) is OptionAccount:
        account.__class__ = AdjustedOptionAccount
    elif type(account) not in (AdjustedReplayAccount, AdjustedOptionAccount, AdjustedGuardedAccount):
        raise TypeError("unsupported adjustment account class")
    if not isinstance(account.margin_model, AdjustmentMarginGuard):
        account.margin_model = AdjustmentMarginGuard(account.margin_model)
    for field in (
        "adjustment_effective_at",
        "applied_adjustment_events",
        "adjustment_suspended_orders",
    ):
        if not hasattr(account, field):
            setattr(account, field, {})
    if not hasattr(account, "adjustment_archives"):
        account.adjustment_archives = []
    affected = {r["contract_id"] for r in rows}
    # All previously observed values/consumption remain in the archive. They no
    # longer supply executable or valuation state under the new multiplier.
    archive = {
        "event_id": event_id,
        "at": at,
        "contracts": {cid: account.contracts[cid] for cid in affected},
    }
    for name in ("quotes", "anchors", "cost_anchors", "seen_ticks", "consumed"):
        original = getattr(account, name)
        belongs = lambda k: (k[0] if isinstance(k, tuple) else k) in affected
        archive[name] = {k: v for k, v in original.items() if belongs(k)}
        setattr(account, name, {k: v for k, v in original.items() if not belongs(k)})
    account.adjustment_archives.append(archive)
    suspended = []
    for oid, order in account.orders.items():
        if order.contract_id in affected and order.status == "pending":
            account.adjustment_suspended_orders[oid] = {
                "event_id": event_id,
                "at": at,
                "original_deadline": order.deadline,
                "remaining": order.remaining,
                "freeze_retained": order.freeze,
                "disposition": "suspended_pending_explicit_reconciliation_no_automatic_cancel",
            }
            boundary = event["effective_at"]
            if order.deadline is None or civil(order.deadline) > civil(boundary):
                order.deadline = boundary
            suspended.append(oid)
    for row in rows:
        cid = row["contract_id"]
        account.contracts[cid] = row["new_contract"]
        account.adjustment_effective_at[cid] = event["effective_at"]
        account.margin_model.mark_changed(
            cid, signature(row["new_contract"]), event["effective_at"], event_id
        )
    metadata = {k: v for k, v in event.items() if k != "rows"}
    metadata["mappings"] = rows
    account.applied_adjustment_events[event_id] = metadata
    account._sequence += 1
    account.trace.append(
        {
            "event_seq": account._sequence,
            "at": at,
            "event": "contract_terms_migration",
            "event_id": event_id,
            "cash": account.cash,
            "fee_payable": account.fee_payable,
            "fee": D(0),
            "liquidity_cost": D(0),
            "cash_flow": D(0),
            "positions": {
                cid: {"long": p.long, "short": p.short} for cid, p in account.positions.items()
            },
            "suspended_orders": suspended,
            "margin": None,
            "margin_status": "requires_post_adjustment_reference_for_shorts",
            "valuation_status": "requires_post_adjustment_quotes",
            "source_ids": sorted({s for r in rows for s in r["source_ids"]}),
            "adapter_version": VERSION,
        }
    )
    return {
        **result,
        "status": "applied",
        "affected_contracts": sorted(affected),
        "suspended_orders": suspended,
        "cash_flow": "0",
        "quantity_migration": "unchanged_contract_count_not_unit_ratio",
    }
