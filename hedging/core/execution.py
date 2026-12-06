"""One historical decision, its isolated quote preview, and its live event adapter."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import timedelta
from decimal import Decimal
from functools import lru_cache

from .coverage import GuardedAccount
from .frames import civil, segment
from .option_account import Contract, Margin, MissingInput, Position, Quote, Rejected
from .rulebook import RuleBook
from .adjustment_support import AdjustmentSchedule, ingest_event, sync_adjusted_funding
from .adjustments import AdjustmentMarginGuard


def money(value):
    if value is None:
        raise MissingInput("Required money input is missing")
    amount = Decimal(str(value))
    if not amount.is_finite():
        raise MissingInput("Money must be finite")
    return amount


@lru_cache(maxsize=3)
def _fees(mode):
    return RuleBook(etf_fee_mode=mode)


@dataclass(frozen=True)
class OrderIntent:
    contract_id: str
    action: str
    quantity: int


@dataclass(frozen=True)
class PreviewResult:
    feasible: bool
    reason: str
    cash_after: float | None = None
    margin_after: float | None = None
    reserve_after: float | None = None
    available_cash_after: float | None = None
    cost_cny: float | None = None
    positions_after: dict | None = None


class SnapshotMargin:
    """Unregistered additive per-short margin pinned to this session's trading day."""

    def __init__(self, at, rates, version):
        self.at, self.rates, self.version = at, dict(rates), version

    def __call__(self, positions, registrations, at):
        if registrations:
            raise MissingInput("Use dated combination-margin model for registered positions")
        total = Decimal(0)
        for cid, pos in positions.items():
            if not pos.short:
                continue
            if cid not in self.rates or civil(at).date() != self.at.date():
                raise MissingInput("A dated short-margin reference is required for " + cid)
            total += self.rates[cid] * pos.short
        return Margin(total, self.version)


def restore_account(frame):
    """Rebuild a flat-order-book frozen frame. Exact gross locks/orders need a live account."""
    if not frame.intake:
        raise MissingInput("A matching financial and contract intake is required to execute")
    fi, at = frame.intake["finance"], civil(frame.asof)
    for key in ("pending_order_count", "registrations_count", "checked_risk_triggered"):
        if key not in fi:
            raise MissingInput(f"Frozen financial intake lacks {key}; bind a live account")
    if fi["pending_order_count"] or fi["registrations_count"] or money(fi["order_freeze"]) != 0:
        raise MissingInput("Outstanding orders/registrations need the full original account")
    records = {r["contract_id"]: r for r in frame.intake["candidates"] + frame.intake["holds"]}
    legs = frame.assembled["snapshot"]["legs"]
    contracts, rates = {}, {}
    mode = frame.metadata.get("etf_fee_mode", "research")
    book = _fees(mode)
    for l in legs:
        cid = l["contract_id"]
        if cid not in records:
            raise MissingInput("Missing effective terms and raw quote for " + cid)
        r = records[cid]
        contracts[cid] = Contract(
            cid,
            frame.product_id,
            money(r["multiplier"]),
            money(r["tick_size"]),
            r["option_type"],
            money(r["strike"]),
            r["expiry"],
        )
        if r.get("fee_amount") is not None:
            source_fee = book.trade_fee(contracts[cid], r["action"], 1, at)
            if money(r["fee_amount"]) != source_fee.amount or r["fee_version"] != source_fee.version:
                raise MissingInput(
                    "Archived execution fee disagrees with the packaged dated fee table: " + cid
                )
        if l["quantity"] < 0:
            reference = r.get("per_short_margin_release")
            if reference is None or money(reference) <= 0:
                raise MissingInput("Missing positive historical margin release for " + cid)
            rates[cid] = money(reference)
        if cid in frame.assembled.get("covered_short_rules", {}):
            rate = money(l["short_margin_cny"])
            if rate > 0:
                rates[cid] = rate
    margin = SnapshotMargin(
        at, rates, fi.get("margin_version") or "historical_disclosed_one_lot_margin"
    )
    account = GuardedAccount(money(fi["E0"]), frame.product_id, contracts, book.trade_fee, margin)
    account.cash = money(fi["cash"])
    account.fee_payable = money(fi["fee_payable"])
    account.total_fees = money(frame.metadata.get("cumulative_fees_at_start", 0))
    account.total_impact = money(frame.metadata.get("cumulative_impact_at_start", 0))
    account.risk_triggered = bool(fi["checked_risk_triggered"])
    account.covered_aux_rules = deepcopy(frame.assembled.get("covered_short_rules", {}))
    account.exit_latched = bool(frame.metadata.get("exit_latched", False))
    current_session = frame.intake.get("segment") or segment(at)
    account.advance(at, current_session, bool(current_session))
    for l in legs:
        cid = l["contract_id"]
        r = records[cid]
        qty = l["quantity"]
        if type(qty) is not int or abs(qty) != l["closeable"]:
            raise MissingInput("Restricted inventory needs the full original account")
        account.positions[cid] = Position(max(qty, 0), max(-qty, 0))
        q = r.get("quote") or {}
        if not q.get("tick_id") or not q.get("source_time"):
            continue
        stamp = civil(q["source_time"])
        quote = Quote(
            cid,
            q["tick_id"],
            stamp,
            segment(stamp),
            *(money(q[side]) if q.get(side) is not None else None for side in ("bid", "ask")),
            q.get("bid_depth"),
            q.get("ask_depth"),
        )
        account.update_quote(quote)
        for side in ("buy", "sell"):
            account.consumed[cid, side, quote.tick_id] = l[side + "_consumed"]
    if account._available() != money(fi["available_cash"]) or account._margin().amount != money(
        fi["margin"]
    ):
        raise MissingInput(
            "Rehydrated margin/available cash disagrees with archived financial evidence"
        )
    return account


def verify_account(frame, account):
    snap = frame.assembled["snapshot"]
    if civil(account.now) != civil(frame.asof) or account.product != frame.product_id:
        raise ValueError("Decision-time or product mismatch")
    for field, actual in (
        ("E0", account.initial_capital),
        ("cash", account.cash),
        ("fee_payable", account.fee_payable),
        ("freeze", account.order_freeze),
    ):
        if abs(money(snap[field]) - actual) > Decimal(".005"):
            raise ValueError(
                f"Frozen {field} disagrees with current portfolio. Rebuild the observation."
            )
    byid = {l["contract_id"]: l for l in snap["legs"]}
    for cid, p in account.positions.items():
        if p.long and p.short or (p.long - p.short) != byid.get(cid, {}).get("quantity", 0):
            raise ValueError("Frame inventory differs from live account: " + cid)
    for cid, l in byid.items():
        if l["quantity"] and cid not in account.positions:
            raise ValueError("Live account lacks a held contract")


class ReplayAdapter:
    """A live ledger for one path. The host supplies actual dated market/rule events."""

    def __init__(self, frame, account):
        if civil(account.now) != civil(frame.asof) or account.product != frame.product_id:
            raise ValueError("Live ledger and frame disagree on time or product")
        self.account = account
        self.frame = frame
        self.legs = {l["contract_id"]: l for l in frame.assembled["snapshot"]["legs"]}
        self.exit_at = civil(frame.metadata["exit_at"]) if frame.metadata.get("exit_at") else None
        self.score_at = civil(frame.metadata["score_at"]) if frame.metadata.get("score_at") else None
        self.exit_latched = bool(getattr(account, "exit_latched", False))
        self._next_id = 0
        self.market_book = dict(account.quotes)
        self.adjustments = AdjustmentSchedule()
        self.adjusted_timelines = {}
        # Keep observable candidate quotes even when their opening eligibility is
        # absent at handoff. Registration and order permission remain separate.
        for r in frame.intake.get("candidates", []) + frame.intake.get("holds", []):
            cid = r["contract_id"]
            q = r.get("quote") or {}
            if cid in self.market_book or not q.get("tick_id") or not q.get("source_time"):
                continue
            stamp = civil(q["source_time"])
            if stamp > account.now:
                raise Rejected("Intake contains a future market quote")
            self.market_book[cid] = Quote(
                cid,
                q["tick_id"],
                stamp,
                segment(stamp),
                *(money(q[s]) if q.get(s) is not None else None for s in ("bid", "ask")),
                q.get("bid_depth"),
                q.get("ask_depth"),
            )

    @classmethod
    def from_frame(cls, frame):
        return cls(frame, frame.account())

    def latch_exit(self):
        self.exit_latched = True
        self.account.exit_latched = True
        for order in self.account.orders.values():
            if order.status == "pending" and order.mode == "ordinary":
                self.account.request_cancel(order.order_id)

    def submit(self, order, *, close_only=False, allow_reduce=False, order_id=None):
        a = self.account
        if order.contract_id not in self.legs:
            raise Rejected("Contract outside this frame's candidate pool")
        if self.score_at is not None and a.now >= self.score_at:
            raise Rejected("Final scoring time reached")
        if self.exit_at is not None and a.now >= self.exit_at:
            self.latch_exit()
        if close_only:
            self.latch_exit()
        if self.exit_latched and not close_only:
            raise Rejected("Exit already latched; only closing orders are admitted")
        if close_only and order.action not in ("buy_close", "sell_close"):
            raise Rejected("An exit can only reduce existing inventory")
        if close_only and any(
            o.status == "pending" and o.mode == "ordinary" for o in a.orders.values()
        ):
            raise Rejected(
                "Await cancellation/settlement of existing ordinary orders before exit orders"
            )
        l = self.legs[order.contract_id]
        if order.action.endswith("open"):
            if l["role"] != "auxiliary":
                raise Rejected("Additional core exposure is outside this candidate pool")
            if not any(
                p["role"] == "core"
                and p["pool_id"] == l["pool_id"]
                and (a.positions[c].long or a.positions[c].short)
                for c, p in self.legs.items()
            ):
                raise Rejected("No surviving core in the compatible pool")
        if order.action == "buy_open" and a.positions[order.contract_id].short:
            raise Rejected("Use a separate close before opening the opposite side")
        if not close_only:
            side = order.action.split("_")[0]
            if l[side + "_fee_cny"] is None or l[side + "_depth"] is None:
                raise MissingInput("Action lacks a supported executable side")
        self._next_id += 1
        oid = order_id or f"portable:{a.now.isoformat()}:{self._next_id}"
        deadline = self.score_at if close_only else self.exit_at
        return a.submit(
            oid,
            order.contract_id,
            order.action,
            order.quantity,
            mode="disposal" if close_only else "ordinary",
            authority="full_exit" if close_only else None,
            allow_reduce=allow_reduce,
            deadline=deadline,
        )

    def advance(
        self,
        at,
        session,
        quotes=(),
        *,
        market_open=True,
        margin_model=None,
        margin_known_at=None,
        cancel_confirmations=None,
        process=True,
        contract_adjustments=(),
        adjusted_margin_records=None,
    ):
        """After time advances, install visible quotes/rules, then process pending fills."""
        at = civil(at)
        if self.score_at is not None and at > self.score_at:
            raise Rejected("Outside the fixed scoring horizon")
        if market_open and (not session or session != segment(at)):
            raise Rejected("Unverified or incorrect continuous trading segment")
        a = self.account
        if (
            at.date() != civil(a.now).date()
            and isinstance(a.margin_model, SnapshotMargin)
            and margin_model is None
            and not contract_adjustments
        ):
            raise MissingInput("Cross-day replay needs newly dated margin inputs or a live timeline")
        quotes = tuple(quotes)
        if any(civil(q.source_time) > at for q in quotes):
            raise Rejected("Future quote in event batch")
        if margin_model is not None and (margin_known_at is None or civil(margin_known_at) > at):
            raise MissingInput("Dated funding update lacks visible publication time")
        approved_days = self.frame.metadata.get("sessions")
        if market_open and approved_days is not None and at.date().isoformat() not in approved_days:
            raise Rejected("Trading date lies outside the registered episode calendar")
        if cancel_confirmations is None:
            # Simulated confirmation on the next event after the request. A tape
            # with explicit acknowledgements can pass {} to retain pending state.
            cancel_confirmations = {
                o.order_id: None
                for o in a.orders.values()
                if o.status == "pending" and o.cancel_requested and o.mode == "ordinary"
            }
        a.advance(at, session, market_open)
        if margin_model is not None:
            if isinstance(a.margin_model, AdjustmentMarginGuard):
                a.margin_model.base = margin_model
            else:
                a.margin_model = margin_model
        for event in contract_adjustments:
            ingest_event(self.adjustments, event)
        changes = self.adjustments.before_orders(a) if self.adjustments.events else []
        if changes:
            # The complete old epoch remains inside the original archive.
            for cid in set(self.market_book):
                boundary = getattr(a, "adjustment_effective_at", {}).get(cid)
                if not self.adjustments.quote_allowed(cid) or (
                    boundary is not None and civil(self.market_book[cid].source_time) < civil(boundary)
                ):
                    self.market_book.pop(cid, None)
        if adjusted_margin_records:
            from .margin_timeline import MarginTimeline

            for cid, rows in adjusted_margin_records.items():
                if cid not in a.contracts:
                    raise MissingInput("Unknown adjusted funding contract: " + cid)
                self.adjusted_timelines[cid] = MarginTimeline({cid: a.contracts[cid]}, rows)
        if isinstance(a.margin_model, AdjustmentMarginGuard):
            sync_adjusted_funding(a, self.adjusted_timelines)
        for q in quotes:
            boundary = getattr(a, "adjustment_effective_at", {}).get(q.contract_id)
            if not self.adjustments.quote_allowed(q.contract_id) or (
                boundary is not None and civil(q.source_time) < civil(boundary)
            ):
                continue
            observed = Quote(
                q.contract_id,
                q.tick_id,
                civil(q.source_time),
                q.session,
                q.bid,
                q.ask,
                q.bid_depth,
                q.ask_depth,
            )
            previous = self.market_book.get(q.contract_id)
            if previous and (
                observed.source_time < previous.source_time
                or (previous.tick_id == observed.tick_id and previous != observed)
            ):
                raise Rejected("Conflicting or out-of-order market quote")
            self.market_book[q.contract_id] = observed
            if q.contract_id in a.contracts:
                a.update_quote(observed)
        if self.exit_at is not None and at >= self.exit_at and not self.exit_latched:
            self.latch_exit()
        if process:
            if at == self.score_at:
                # The original 14:55 event consumes known inputs and cancels
                # residual intentions before scoring. No new fill at the cutoff.
                if self.adjustments.pending_cancellations:
                    self.adjustments.confirm_cancellations(a)
                for order in sorted(a.orders.values(), key=lambda item: item.sequence):
                    if order.status == "pending":
                        if not order.cancel_requested:
                            a.request_cancel(order.order_id, authority=order.authority)
                        a.confirm_cancel(order.order_id, authority=order.authority)
                return {}
            if self.adjustments.pending_cancellations:
                cancel_confirmations = {
                    k: v
                    for k, v in (cancel_confirmations or {}).items()
                    if k not in self.adjustments.pending_cancellations
                }
            fills = a.process_pending(cancel_confirmations=cancel_confirmations)
            if self.adjustments.pending_cancellations:
                self.adjustments.confirm_cancellations(a)
            return fills
        return {}

    def terminal_score(self):
        if self.score_at is None or self.account.now != self.score_at:
            raise Rejected("Terminal score requires the registered 14:55 scoring timestamp")
        return self.account.score()


def _frozen_preview(frame, orders, close_only):
    adapter = ReplayAdapter.from_frame(frame)
    a = adapter.account
    if frame._live is not None:
        # Freeze references strictly at the query time; the simulated one-second
        # activation of a preview may not reveal a later rule or funding observation.
        at = a.now
        original_fee = a.fee_model
        a.fee_model = lambda contract, action, lots, clock: original_fee(contract, action, lots, at)
        if a.registrations:
            raise MissingInput("Registered margin requires a combination-aware pinned model")
        rates = {}
        for leg in frame.assembled["snapshot"]["legs"]:
            cid = leg["contract_id"]
            if a.positions.get(cid, Position()).short or cid in frame.assembled.get(
                "covered_short_rules", {}
            ):
                rates[cid] = a.margin_model({cid: Position(short=1)}, {}, at).amount
        a.margin_model = SnapshotMargin(civil(at), rates, "frozen_live_reference")
    initial_fees, initial_impact = a.total_fees, a.total_impact
    spread = Decimal(0)
    for order in orders:
        accepted = adapter.submit(order, close_only=close_only)
        next_time = a.now + timedelta(seconds=1)
        if segment(next_time) != a.session:
            raise Rejected("Frozen quote preview would cross a market break")
        adapter.advance(next_time, a.session, process=False)
        filled = a.fill(accepted.order_id, allow_reduce=False)
        if filled != order.quantity:
            raise Rejected(
                "Requested size failed its activation-time audit: " + str(a.trace[-1].get("reason"))
            )
        q = a.quotes[order.contract_id]
        if q.bid is None or q.ask is None:
            raise MissingInput("Midpoint friction attribution requires bid and ask")
        spread += (q.ask - q.bid) / 2 * a.contracts[order.contract_id].multiplier * filled
    reserve = a.disposal_reserve()
    total_cost = spread + (a.total_fees - initial_fees) + (a.total_impact - initial_impact)
    return PreviewResult(
        True,
        "",
        float(a.cash),
        float(a._margin().amount),
        float(reserve["reserve"]) if reserve["known"] else None,
        float(a._available()),
        float(total_cost),
        {cid: p.long - p.short for cid, p in a.positions.items()},
    )


def preview(frame, intents, *, close_only=False):
    """Pure exact-quantity hypothetical execution, with no access to time t+1 prices."""
    try:
        return _frozen_preview(frame, intents, close_only)
    except (MissingInput, Rejected) as exc:
        return PreviewResult(False, str(exc))


def preview_signed(frame, orders, mode="ordinary"):
    if mode not in {"ordinary", "close_only", "full_exit"}:
        raise ValueError("Unknown order-review mode")
    quantity = {l["contract_id"]: l["quantity"] for l in frame.assembled["snapshot"]["legs"]}
    intents = []
    for cid, n in orders:
        if cid not in quantity or type(n) is not int or not n:
            result = PreviewResult(False, "Unknown or noninteger/zero signed order")
            break
        q = quantity[cid]
        if (q > 0 and n < -q) or (q < 0 and n > -q):
            result = PreviewResult(
                False, "Separate close and open instructions are required to cross zero"
            )
            break
        action = (
            ("buy_close" if q < 0 else "buy_open")
            if n > 0
            else ("sell_close" if q > 0 else "sell_open")
        )
        intents.append(OrderIntent(cid, action, abs(n)))
        quantity[cid] += n
    else:
        result = preview(frame, intents, close_only=mode != "ordinary")
        if mode == "full_exit" and result.feasible and any(result.positions_after.values()):
            result = PreviewResult(False, "The full-exit plan leaves inventory")
    return dict(asdict(result), passed=result.feasible, available_after=result.available_cash_after)
