"""E4 scheduling around the already-verified P5 historical-term migration.

This module neither creates positions nor predicts missing references. The
caller advances the account clock, calls before_orders(), admits visible
quotes only through quote_allowed(), processes existing orders, then calls
confirm_cancellations(). New disposal decisions belong to the controller and
must use the ordinary one-second activation rule.

Schedule checkpoints contain consumed-event state, not future source inputs.
The immutable evidence events must be supplied again on restoration.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from .adjustments import apply_adjustment, signature, AdjustmentMarginGuard
from .option_account import Contract, MissingInput
from decimal import Decimal
from .frames import civil

VERSION = "HD-E4-ADJUSTMENT-SCHEDULE-20261008-v1"


def decode_event(event):
    """Deserialize evidence to the original typed same-ID contract mapping."""
    if not event.get("event_id") or not event.get("effective_at"):
        raise MissingInput("Corporate-action event ID and effective boundary are required")
    out = deepcopy(event)
    if not out.get("rows") and not out.get("affected_contract_ids"):
        raise MissingInput("Product-level notice has no identifiable affected contracts")
    declared = set(out.get("affected_contract_ids", []))
    mapped = {r.get("contract_id") for r in out.get("rows", [])}
    if declared - mapped:
        out["affected_contract_ids"] = sorted(declared | mapped)
        out["rows"] = []
    for row in out.get("rows", []):
        for key in ("old_contract", "new_contract"):
            record = row.get(key)
            if isinstance(record, dict):
                row[key] = Contract(
                    str(record["contract_id"]),
                    str(record["product"]),
                    Decimal(str(record["multiplier"])),
                    Decimal(str(record["tick_size"])),
                    record["option_type"],
                    Decimal(str(record["strike"])),
                    str(record["expiry"]),
                )
    return out


def ingest_event(schedule, event):
    """Register a boundary once, or add newly published evidence to a quarantined event."""
    event = decode_event(event)
    previous = {x["event_id"]: x for x in schedule.events}
    eid = event["event_id"]
    if eid in previous and previous[eid] != event:
        old = previous[eid]
        if civil(old["effective_at"]) != civil(event["effective_at"]) or schedule.progress.get(
            eid, {}
        ).get("applied"):
            raise ValueError("Conflicting corporate-action mapping or effective date")
        if old.get("rows") and old["rows"] != event.get("rows") and old.get("known_at") is not None:
            raise ValueError("Conflicting published corporate-action evidence")
    previous[eid] = event
    schedule.events = tuple(previous.values())


class AdjustmentSchedule:
    """Deterministic known/effective gates with explicit order cancellation.

    Events use the existing apply_adjustment schema. All event times retain
    their original zone/precision; comparisons use Shanghai civil time. Unknown
    effective/version evidence blocks affected inputs rather than leaving old
    contract units executable. quote_allowed() is consequently mandatory.
    """

    def __init__(self, events=(), *, state=None):
        self.events = tuple(deepcopy(list(events)))
        ids = [e.get("event_id") for e in self.events]
        if any(not x for x in ids) or len(ids) != len(set(ids)):
            raise ValueError("adjustment evidence requires unique event IDs")
        self.progress = {}
        self.pending_cancellations = {}
        self.blocked_contracts = {}
        self.transitions = []
        self.last_at = None
        if state is not None:
            if state.get("version") != VERSION:
                raise ValueError("unsupported E4 schedule state")
            if set(state.get("event_ids", [])) != set(ids):
                raise ValueError("schedule evidence IDs changed across resume")
            for key in (
                "progress",
                "pending_cancellations",
                "blocked_contracts",
                "transitions",
                "last_at",
            ):
                setattr(self, key, deepcopy(state[key]))

    def state_dict(self):
        return deepcopy(
            {
                "version": VERSION,
                "event_ids": [e["event_id"] for e in self.events],
                "progress": self.progress,
                "pending_cancellations": self.pending_cancellations,
                "blocked_contracts": self.blocked_contracts,
                "transitions": self.transitions,
                "last_at": self.last_at,
            }
        )

    def event_times(self):
        """Knowledge and effect boundaries, including a later knowledge arrival."""
        times = [
            e[key]
            for e in self.events
            for key in ("known_at", "effective_at")
            if e.get(key) is not None
        ]
        return sorted(set(civil(t) for t in times))

    def _record(self, account, event_id, kind, **details):
        row = {
            "at": account._at(),
            "event_id": event_id,
            "kind": kind,
            "origin": "adjustment_order_maintenance",
            "version": VERSION,
            **details,
        }
        self.transitions.append(row)
        return row

    def _quarantine_unmapped(self, account, event, affected):
        """A real effective boundary cannot preserve old prices/short margin."""
        if not isinstance(account.margin_model, AdjustmentMarginGuard):
            account.margin_model = AdjustmentMarginGuard(account.margin_model)
        if not hasattr(account, "adjustment_unmapped_archives"):
            account.adjustment_unmapped_archives = []
        archive = {
            "event_id": event["event_id"],
            "at": account._at(),
            "status": "effective_terms_not_yet_usable",
        }
        for name in ("quotes", "anchors", "cost_anchors", "seen_ticks", "consumed"):
            original = getattr(account, name)
            belongs = lambda k: (k[0] if isinstance(k, tuple) else k) in affected
            archive[name] = {k: v for k, v in original.items() if belongs(k)}
            setattr(account, name, {k: v for k, v in original.items() if not belongs(k)})
        account.adjustment_unmapped_archives.append(archive)
        if not hasattr(account, "adjustment_unresolved_contracts"):
            account.adjustment_unresolved_contracts = {}
        for cid in affected:
            self.blocked_contracts[cid] = event["event_id"]
            account.adjustment_unresolved_contracts[cid] = {
                "event_id": event["event_id"],
                "effective_at": event["effective_at"],
                "reason": "effective_terms_not_yet_usable",
            }
            account.margin_model.mark_changed(
                cid, ("UNRESOLVED", event["event_id"]), event["effective_at"], event["event_id"]
            )

    def _request_old_cancellations(self, account, event, affected, *, only_suspended=False):
        requested = []
        if not hasattr(account, "adjustment_suspended_orders"):
            account.adjustment_suspended_orders = {}
        for order in sorted(account.orders.values(), key=lambda x: x.sequence):
            if order.status != "pending" or order.contract_id not in affected:
                continue
            if only_suspended and order.order_id not in account.adjustment_suspended_orders:
                continue
            boundary = event["effective_at"]
            if order.deadline is None or civil(order.deadline) > civil(boundary):
                order.deadline = boundary
            freeze = order.freeze
            account.adjustment_suspended_orders[order.order_id] = {
                "event_id": event["event_id"],
                "at": account._at(),
                "remaining": order.remaining,
                "freeze_retained": freeze,
                "disposition": "explicit_environment_cancel_requested",
            }
            # Explicit request precedes confirmation; neither suspending nor
            # requesting releases the still-unfilled order's frozen resources.
            account.request_cancel(order.order_id, authority=order.authority)
            self.pending_cancellations[order.order_id] = {
                "authority": order.authority,
                "event_id": event["event_id"],
                "remaining": order.remaining,
                "freeze_at_request": freeze,
            }
            requested.append(order.order_id)
            self._record(
                account,
                event["event_id"],
                "old_terms_cancel_requested",
                order_id=order.order_id,
                remaining=order.remaining,
                freeze_retained=freeze,
                automatic_exchange_cancel=False,
            )
        return requested

    def before_orders(self, account):
        """Call after advancing time and BEFORE market admission/order fills."""
        at = civil(account._at())
        if self.last_at is not None and at < civil(self.last_at):
            raise ValueError("adjustment schedule cannot run backwards")
        self.last_at = account._at()
        start = len(self.transitions)
        for event in sorted(
            self.events,
            key=lambda x: (
                civil(x["effective_at"]) if x.get("effective_at") else datetime.max,
                x["event_id"],
            ),
        ):
            eid = event["event_id"]
            progress = self.progress.setdefault(eid, {})
            known = event.get("known_at") is not None and civil(event["known_at"]) <= at
            effective = event.get("effective_at") is not None and civil(event["effective_at"]) <= at
            affected = {r.get("contract_id") for r in event.get("rows", [])}
            affected |= set(event.get("affected_contract_ids", []))
            affected &= set(account.contracts)
            if known and not progress.get("announced"):
                progress["announced"] = True
                self._record(
                    account,
                    eid,
                    "announcement_known",
                    effective_at=event.get("effective_at"),
                    known_at=event["known_at"],
                    known_at_basis=event.get("known_at_basis"),
                )
            if not effective or progress.get("applied") or not affected:
                continue
            # The inherited adapter writes effective_at into Order.deadline.
            # Match the live account's zone convention before this assignment;
            # financial comparisons must never mix aware and naive datetimes.
            effective_event = dict(event)
            effective_event["rows"] = [
                row for row in event.get("rows", []) if row.get("contract_id") in account.contracts
            ]
            if account._at().tzinfo is not None:
                from .frames import SHANGHAI

                effective_event["effective_at"] = (
                    civil(event["effective_at"])
                    .replace(tzinfo=SHANGHAI)
                    .astimezone(account._at().tzinfo)
                )
            else:
                effective_event["effective_at"] = civil(event["effective_at"])
            result = apply_adjustment(account, effective_event)
            if result["status"] in ("applied", "already_applied"):
                progress["applied"] = True
                for cid in affected:
                    if self.blocked_contracts.get(cid) == eid:
                        del self.blocked_contracts[cid]
                    getattr(account, "adjustment_unresolved_contracts", {}).pop(cid, None)
                self._record(account, eid, "terms_effective_applied", result=result)
            elif not progress.get("quarantined"):
                self._quarantine_unmapped(account, effective_event, affected)
                progress["quarantined"] = True
                self._record(
                    account,
                    eid,
                    "effective_terms_quarantined",
                    reason=result.get("reason"),
                    affected_contracts=sorted(affected),
                )
            if not progress.get("cancel_requests_sent"):
                self._request_old_cancellations(
                    account,
                    effective_event,
                    affected,
                    only_suspended=result["status"] == "already_applied",
                )
                progress["cancel_requests_sent"] = True
        return self.transitions[start:]

    def quote_allowed(self, contract_id):
        """False until effective-version evidence is usable for this contract."""
        return contract_id not in self.blocked_contracts

    def cancellation_confirmations(self):
        return {oid: item["authority"] for oid, item in self.pending_cancellations.items()}

    def confirm_cancellations(self, account):
        """After eligible older orders were processed, confirm explicit requests."""
        start = len(self.transitions)
        for oid, details in list(self.pending_cancellations.items()):
            order = account.orders[oid]
            before = order.freeze
            account.confirm_cancel(oid, authority=details["authority"])
            self._record(
                account,
                details["event_id"],
                "old_terms_cancel_confirmed",
                order_id=oid,
                status=order.status,
                remaining=order.remaining,
                released_freeze=before - order.freeze,
            )
            del self.pending_cancellations[oid]
        return self.transitions[start:]


def sync_adjusted_funding(account, current_timelines):
    """Refresh every affected short's *current phase* without old-value carry.

    current_timelines maps contract_id to a MarginTimeline explicitly built
    for the corresponding current Contract. Its own phase and known-at gates
    remain authoritative. Empty/missing/new-version-invalid input revokes any
    formerly admitted fact; it never inserts zero. Call on funding phase or
    information boundaries before funding checks.
    """
    guard = account.margin_model
    if not isinstance(guard, AdjustmentMarginGuard):
        return []
    results = []
    for cid, affected in sorted(guard.affected.items()):
        guard.current_facts.pop(cid, None)
        try:
            timeline = current_timelines.get(cid)
            if timeline is None:
                raise MissingInput("adjusted current-term timeline missing")
            contract = timeline.contracts.get(cid)
            if contract is None or signature(contract) != affected["signature"]:
                raise MissingInput("adjusted timeline terms mismatch")
            row = timeline.reference_at(cid, account._at())
            if row.get("effective_terms_from") is None:
                raise MissingInput("adjusted funding effective-term evidence missing")
            if (
                str(row["effective_terms_from"])[:10]
                < civil(affected["effective_at"]).date().isoformat()
            ):
                raise MissingInput("adjusted funding row belongs to old term interval")
            amount = timeline.additive_per_short(cid, account._at())
            guard.admit_reference(
                cid,
                amount=amount,
                known_at=row["known_at"],
                signature=affected["signature"],
                version=VERSION
                + ":"
                + row["margin_rule"]["version"]
                + ":"
                + row["trading_day"]
                + ":"
                + row["phase"],
            )
            results.append(
                {
                    "contract_id": cid,
                    "status": "ready",
                    "amount": amount,
                    "known_at": row["known_at"],
                    "phase": row["phase"],
                    "reference_date": row["reference_date"],
                }
            )
        except MissingInput as exc:
            results.append(
                {"contract_id": cid, "status": "missing", "amount": None, "reason": str(exc)}
            )
    return results
