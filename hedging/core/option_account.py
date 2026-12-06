"""Deterministic option-only cash ledger; synthetic/unit-case engine, not a replay.

All money is Decimal CNY. Historical fee and margin rules are mandatory injected
dependencies. No spot/futures positions, financing, option daily cash settlement,
automatic portfolio-margin recognition, or zero-fill missing-data defaults.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal, ROUND_HALF_UP, localcontext
from typing import Callable, Mapping

D = Decimal
ZERO = D(0)
ACTIONS = {"buy_open", "sell_open", "buy_close", "sell_close"}


class MissingInput(ValueError):
    """Required causal market/rule input is unavailable; never means zero."""


class Rejected(ValueError):
    """An order or account mutation is not admitted."""


@dataclass(frozen=True)
class Contract:
    contract_id: str
    product: str
    multiplier: Decimal
    tick_size: Decimal
    option_type: str = "C"
    strike: Decimal = ZERO
    expiry: str = ""

    def __post_init__(self):
        if not isinstance(self.multiplier, D) or not isinstance(self.tick_size, D):
            raise TypeError("multiplier/tick_size must be Decimal")
        if (
            not self.multiplier.is_finite()
            or not self.tick_size.is_finite()
            or self.multiplier <= 0
            or self.tick_size <= 0
        ):
            raise MissingInput("positive effective multiplier and tick size required")
        if self.option_type not in {"C", "P"}:
            raise ValueError("option_type must be C/P")


@dataclass
class Position:
    long: int = 0
    short: int = 0


@dataclass(frozen=True)
class Quote:
    contract_id: str
    tick_id: str
    source_time: datetime
    session: str
    bid: Decimal | None
    ask: Decimal | None
    bid_depth: int | None
    ask_depth: int | None

    def side_valid(self, side: str, need_depth: bool = True) -> bool:
        price = self.ask if side == "buy" else self.bid
        depth = self.ask_depth if side == "buy" else self.bid_depth
        finite_bid = isinstance(self.bid, D) and self.bid.is_finite() and self.bid > 0
        finite_ask = isinstance(self.ask, D) and self.ask.is_finite() and self.ask > 0
        crossed = finite_bid and finite_ask and self.bid > self.ask
        return (
            not crossed
            and isinstance(price, D)
            and price.is_finite()
            and price > 0
            and (not need_depth or isinstance(depth, int) and not isinstance(depth, bool) and depth > 0)
        )


@dataclass(frozen=True)
class Fee:
    amount: Decimal
    version: str
    components: Mapping[str, Decimal] = field(default_factory=dict)


@dataclass(frozen=True)
class Margin:
    amount: Decimal
    version: str


@dataclass(frozen=True)
class Registration:
    """Only externally confirmed eligible groups; no inferred offsets.

    An explicit unregister releases locks and may increase margin before any
    closing fill. This minimal engine unlocks an entire registration at a time.
    """

    registration_id: str
    long_locks: tuple[tuple[str, int], ...] = ()
    short_locks: tuple[tuple[str, int], ...] = ()
    rule_version: str = ""


@dataclass
class Order:
    order_id: str
    contract_id: str
    action: str
    requested: int
    accepted: int
    remaining: int
    submitted_at: datetime
    sequence: int
    mode: str = "ordinary"
    authority: str | None = None
    deadline: datetime | None = None
    freeze: Decimal = ZERO
    status: str = "pending"
    cancel_requested: bool = False


FeeModel = Callable[[Contract, str, int, datetime], Fee]
MarginModel = Callable[[Mapping[str, Position], Mapping[str, Registration], datetime], Margin]


def cumulative_impact(quantity: int, depth: int, tick_value: Decimal) -> Decimal:
    """G(x), rounded cumulatively to fen; differences are exactly split invariant."""
    if depth <= 0 or tick_value <= 0:
        raise MissingInput("positive depth and tick value required")
    e = D(max(quantity - depth, 0))
    with localcontext() as ctx:
        ctx.prec = 40
        return (D(2) / 3 * tick_value * e * (e / depth).sqrt()).quantize(
            D(".01"), rounding=ROUND_HALF_UP
        )


class OptionAccount:
    def __init__(
        self,
        initial_capital: Decimal,
        product: str,
        contracts: Mapping[str, Contract],
        fee_model: FeeModel,
        margin_model: MarginModel,
    ):
        if (
            not isinstance(initial_capital, D)
            or not initial_capital.is_finite()
            or initial_capital <= 0
        ):
            raise ValueError("positive Decimal initial capital required")
        if not callable(fee_model) or not callable(margin_model):
            raise MissingInput("fee and margin models are required")
        if any(c.product != product or k != c.contract_id for k, c in contracts.items()):
            raise Rejected("O profile allows only this product's option contracts")
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.fee_payable = ZERO
        self.external_fee_events: dict[str, Fee] = {}
        self.product = product
        self.contracts = dict(contracts)
        self.fee_model = fee_model
        self.margin_model = margin_model
        self.positions = {k: Position() for k in contracts}
        self.registrations: dict[str, Registration] = {}
        self.orders: dict[str, Order] = {}
        self.quotes: dict[str, Quote] = {}
        self.anchors: dict[tuple[str, str], Quote] = {}
        self.cost_anchors: dict[tuple[str, str], Quote] = {}
        self.consumed: dict[tuple[str, str, str], int] = {}
        self.seen_ticks: dict[tuple[str, str], Quote] = {}
        self.trace: list[dict] = []
        self.now: datetime | None = None
        self.session: str | None = None
        self.market_open = False
        self.risk_triggered = False
        self.total_fees = ZERO
        self.total_impact = ZERO
        self._sequence = 0

    def advance(self, at: datetime, session: str | None, market_open: bool = True):
        """Caller supplies the verified exchange calendar/session, not a clock guess."""
        if self.now is not None and at < self.now:
            raise Rejected("time cannot run backwards")
        if market_open and not session:
            raise MissingInput("open market requires an explicit trading session")
        self.now, self.session, self.market_open = at, session, market_open

    def _at(self):
        if self.now is None:
            raise MissingInput("advance clock first")
        return self.now

    def _margin(self, positions=None, registrations=None) -> Margin:
        result = self.margin_model(
            self.positions if positions is None else positions,
            self.registrations if registrations is None else registrations,
            self._at(),
        )
        if (
            not isinstance(result, Margin)
            or not isinstance(result.amount, D)
            or not result.amount.is_finite()
            or result.amount < 0
            or not result.version
        ):
            raise MissingInput("margin model must return nonnegative finite Decimal and version")
        return result

    def _fee(self, cid, action, quantity) -> Fee:
        result = self.fee_model(self.contracts[cid], action, quantity, self._at())
        if (
            not isinstance(result, Fee)
            or not isinstance(result.amount, D)
            or not result.amount.is_finite()
            or result.amount < 0
            or not result.version
        ):
            raise MissingInput("fee model must return nonnegative finite Decimal and version")
        if result.components and sum(result.components.values(), ZERO) != result.amount:
            raise MissingInput("fee components must sum to fee amount")
        return result

    def update_quote(self, quote: Quote):
        if quote.contract_id not in self.contracts or quote.source_time > self._at():
            raise Rejected("unknown contract or future quote")
        key = (quote.contract_id, quote.tick_id)
        if key in self.seen_ticks:
            if quote != self.seen_ticks[key]:
                raise Rejected("same raw tick ID with changed contents")
            return  # Duplicate/forward-fill cannot refresh the original book.
        previous = self.quotes.get(quote.contract_id)
        if previous and quote.source_time < previous.source_time:
            raise Rejected("out-of-order source quote cannot replace latest known quote")
        self.seen_ticks[key] = quote
        self.quotes[quote.contract_id] = (
            quote  # Keep invalid newest quote; never backtrack for execution.
        )
        for side in ("buy", "sell"):
            if quote.side_valid(side, need_depth=False):
                self.anchors[(quote.contract_id, side)] = quote
            if quote.side_valid(side):
                self.cost_anchors[(quote.contract_id, side)] = quote
                self.consumed[(quote.contract_id, side, quote.tick_id)] = 0

    def _quote(self, cid, side, need_depth=True) -> Quote:
        q = self.quotes.get(cid)
        if not self.market_open or not q or q.session != self.session:
            raise MissingInput(f"{cid}: no current-session quote")
        # Keep sub-microsecond timestamp precision at the unchanged 300 s gate.
        # Converting a pandas Timedelta to float seconds can drop its last ns.
        age = self._at() - q.source_time
        if not timedelta(0) <= age <= timedelta(seconds=300) or not q.side_valid(side, need_depth):
            raise MissingInput(f"{cid}: missing/invalid/stale {side} quote")
        return q

    def valuation(self) -> dict:
        value = self.cash - self.fee_payable
        reliable = True
        marks = []
        for cid, pos in self.positions.items():
            for side, quantity, sign in (("sell", pos.long, 1), ("buy", pos.short, -1)):
                if not quantity:
                    continue
                stale = False
                try:
                    q = self._quote(cid, side, need_depth=False)
                except MissingInput:
                    reliable = False
                    stale = True
                    q = self.anchors.get((cid, side))
                price = None if q is None else (q.bid if side == "sell" else q.ask)
                if price is None:
                    value = None
                elif value is not None:
                    value += sign * quantity * price * self.contracts[cid].multiplier
                marks.append(
                    {
                        "contract": cid,
                        "side": side,
                        "quantity": quantity,
                        "price": price,
                        "source_time": None if q is None else q.source_time,
                        "stale": stale,
                    }
                )
        if reliable and value is not None and value <= D(".9") * self.initial_capital:
            self.risk_triggered = True  # Missing marks never cancel an existing trigger.
        return {"nav": value, "reliable": reliable, "marks": marks}

    def _locks(self, cid, side) -> int:
        attr = "long_locks" if side == "long" else "short_locks"
        return sum(q for r in self.registrations.values() for c, q in getattr(r, attr) if c == cid)

    def _reserved(self, cid, action, except_order=None) -> int:
        return sum(
            o.remaining
            for o in self.orders.values()
            if o.order_id != except_order
            and o.status == "pending"
            and o.contract_id == cid
            and o.action == action
        )

    def closeable(self, cid, action, except_order=None) -> int:
        if action not in {"buy_close", "sell_close"}:
            raise ValueError("closeable requires closing action")
        attr = "short" if action == "buy_close" else "long"
        return (
            getattr(self.positions[cid], attr)
            - self._locks(cid, attr)
            - self._reserved(cid, action, except_order)
        )

    @property
    def order_freeze(self):
        return sum((o.freeze for o in self.orders.values() if o.status == "pending"), ZERO)

    def _available(self):
        return self.cash - self.fee_payable - self._margin().amount - self.order_freeze

    def _fundable(self, shadow, mode):
        """No new deficit; an existing margin/fee shortfall may shrink on disposal."""
        after = shadow._available()
        before = self._available()
        return shadow.cash >= 0 and (after >= 0 or mode == "disposal" and after >= before)

    def _settle_fee_payable(self):
        amount = min(self.cash, self.fee_payable)
        self.cash -= amount
        self.fee_payable -= amount
        return amount

    def post_external_fee(self, fee_event_id: str, fee: Fee, *, authority: str):
        """Trusted external rule event (e.g. daily order-message levy), idempotent.

        This is an environment adapter entry point, never an actor action. A fee
        due in excess of cash creates a disclosed payable, not borrowed cash.
        Calendar-day thresholds/account aggregation belong to the rule provider.
        """
        self._at()
        if authority != "external_rule_engine":
            raise Rejected("only the external rule adapter may post non-fill fees")
        if (
            not fee_event_id
            or not isinstance(fee, Fee)
            or not isinstance(fee.amount, D)
            or not fee.amount.is_finite()
            or fee.amount < 0
            or not fee.version
        ):
            raise MissingInput("fee event requires unique ID, valid amount and version")
        if fee.components and sum(fee.components.values(), ZERO) != fee.amount:
            raise MissingInput("fee components do not sum to amount")
        if fee_event_id in self.external_fee_events:
            if self.external_fee_events[fee_event_id] != fee:
                raise Rejected("duplicate fee event ID with changed contents")
            return
        self.external_fee_events[fee_event_id] = fee
        self.total_fees += fee.amount
        self.fee_payable += fee.amount
        paid = self._settle_fee_payable()
        self._record(
            "external_fee",
            fee_event_id=fee_event_id,
            fee=fee.amount,
            fee_paid_now=paid,
            fee_version=fee.version,
            fee_components=dict(fee.components),
        )

    def _execution(self, cid, action, quantity, consumed=None):
        side = "buy" if action.startswith("buy") else "sell"
        q = self._quote(cid, side)
        depth = q.ask_depth if side == "buy" else q.bid_depth
        price = q.ask if side == "buy" else q.bid
        key = (cid, side, q.tick_id)
        c = (self.consumed if consumed is None else consumed).get(key, 0)
        v = self.contracts[cid].multiplier * self.contracts[cid].tick_size
        impact = cumulative_impact(c + quantity, depth, v) - cumulative_impact(c, depth, v)
        fee = self._fee(cid, action, quantity)
        premium = price * self.contracts[cid].multiplier * quantity
        cash_delta = (-premium if side == "buy" else premium) - fee.amount - impact
        return {
            "quote": q,
            "key": key,
            "premium": premium,
            "fee": fee,
            "impact": impact,
            "cash_delta": cash_delta,
            "observed_depth_quantity": min(quantity, max(0, depth - c)),
            "assumed_excess_quantity": quantity - min(quantity, max(0, depth - c)),
        }

    def _positions_after(self, cid, action, quantity):
        result = deepcopy(self.positions)
        p = result[cid]
        if action == "buy_open":
            p.long += quantity
        elif action == "sell_open":
            p.short += quantity
        elif action == "buy_close":
            p.short -= quantity
        elif action == "sell_close":
            p.long -= quantity
        if p.long < 0 or p.short < 0:
            raise Rejected("cannot close more than gross holdings")
        return result

    def _candidate(self, cid, action, quantity):
        ex = self._execution(cid, action, quantity)
        positions = self._positions_after(cid, action, quantity)
        margin = self._margin(positions)
        cash = self.cash + ex["cash_delta"]
        return ex, positions, margin, cash

    def _freeze_for(self, cid, action, quantity) -> Decimal:
        base = self._margin().amount
        peak = ZERO
        # A partial fill cannot assume the eventual entire order's margin release.
        for n in range(1, quantity + 1):
            ex, _, margin, _ = self._candidate(cid, action, n)
            peak = max(peak, -ex["cash_delta"] + margin.amount - base)
        return peak

    def _record(self, kind, **detail):
        self._sequence += 1
        try:
            margin = self._margin().amount
        except MissingInput:
            margin = None
        val = self.valuation()
        reserve = self.disposal_reserve()
        self.trace.append(
            {
                "event_seq": self._sequence,
                "at": self._at(),
                "event": kind,
                "cash": self.cash,
                "margin": margin,
                "order_freeze": self.order_freeze,
                "fee_payable": self.fee_payable,
                "cash_equity": self.cash - self.fee_payable,
                "available": (
                    None
                    if margin is None
                    else self.cash - self.fee_payable - margin - self.order_freeze
                ),
                "nav": val["nav"],
                "nav_reliable": val["reliable"],
                "reserve": reserve["reserve"],
                "reserve_known": reserve["known"],
                "risk_triggered": self.risk_triggered,
                "positions": {
                    k: {"long": p.long, "short": p.short}
                    for k, p in self.positions.items()
                    if p.long or p.short
                },
                **detail,
            }
        )

    def _ordinary_check(self, shadow, pre_nav):
        if self.risk_triggered:
            raise Rejected("loss-trigger active: ordinary actions paused")
        if self.fee_payable > 0:
            raise Rejected("unpaid external fees: ordinary actions paused")
        if not pre_nav["reliable"] or pre_nav["nav"] is None or pre_nav["nav"] <= 0:
            raise Rejected("ordinary action requires reliable positive pre-action NAV")
        if shadow._margin().amount > D(".5") * pre_nav["nav"]:
            raise Rejected("ordinary post-action margin exceeds 50% pre-action NAV")
        reserve = shadow.disposal_reserve()
        if not reserve["known"]:
            raise MissingInput("ordinary action: disposal reserve unknown: " + reserve["reason"])
        if shadow._available() < reserve["reserve"]:
            raise Rejected("ordinary action consumes disposal reserve")

    def submit(
        self,
        order_id: str,
        cid: str,
        action: str,
        quantity: int,
        *,
        mode="ordinary",
        authority=None,
        deadline=None,
        allow_reduce=True,
    ) -> Order:
        if order_id in self.orders:
            raise Rejected("duplicate order ID")
        if (
            cid not in self.contracts
            or action not in ACTIONS
            or type(quantity) is not int
            or quantity < 1
        ):
            raise Rejected("invalid contract/action/integer quantity")
        if mode not in {"ordinary", "disposal"}:
            raise Rejected("unknown action mode")
        if mode == "disposal" and (action not in {"buy_close", "sell_close"} or not authority):
            raise Rejected("disposal exception needs external authority and actual closing action")
        if not self.market_open or (deadline is not None and self._at() >= deadline):
            raise Rejected("market closed or order deadline reached")
        if action.endswith("close") and quantity > self.closeable(cid, action):
            if not allow_reduce or self.closeable(cid, action) < 1:
                raise Rejected("closing inventory locked or already reserved")
            maximum = self.closeable(cid, action)
        else:
            maximum = quantity
        pre_nav = self.valuation()
        last_error = None
        for n in range(maximum, 0, -1):
            try:
                ex, positions, margin, cash = self._candidate(cid, action, n)
                freeze = self._freeze_for(cid, action, n)
                available = self._available()
                if available < freeze and not (mode == "disposal" and freeze == 0):
                    raise Rejected("insufficient uncommitted cash for order freeze")
                shadow = deepcopy(self)
                shadow.cash, shadow.positions = cash, positions
                # Existing orders retain their freezes; no anticipated sale funding.
                if not self._fundable(shadow, mode):
                    raise Rejected("self-financing limit")
                if mode == "ordinary":
                    self._ordinary_check(shadow, pre_nav)
                order = Order(
                    order_id,
                    cid,
                    action,
                    quantity,
                    n,
                    n,
                    self._at(),
                    self._sequence + 1,
                    mode,
                    authority,
                    deadline,
                    freeze,
                )
                self.orders[order_id] = order
                self._record(
                    "submit", order_id=order_id, requested=quantity, accepted=n, freeze_added=freeze
                )
                return deepcopy(order)
            except (Rejected, MissingInput) as exc:
                last_error = exc
                if not allow_reduce or isinstance(exc, MissingInput):
                    break
        self._record("reject_submit", order_id=order_id, requested=quantity, reason=str(last_error))
        raise last_error or Rejected("no executable quantity")

    def fill(self, order_id: str, quantity: int | None = None, *, allow_reduce=True) -> int:
        o = self.orders[order_id]
        if o.status != "pending":
            raise Rejected("order is not pending")
        if not self.market_open or self._at() < o.submitted_at + timedelta(seconds=1):
            self._record(
                "wait", order_id=order_id, reason="market closed or one-second activation not reached"
            )
            return 0
        if o.deadline is not None and self._at() >= o.deadline:
            self._record("wait", order_id=order_id, reason="deadline reached; no new fill")
            return 0
        maximum = o.remaining if quantity is None else quantity
        if type(maximum) is not int or maximum < 1 or maximum > o.remaining:
            raise Rejected("fill quantity must be positive and no greater than remaining")
        pre_nav = self.valuation()
        reason = ""
        for n in range(maximum, 0, -1):
            try:
                if o.action.endswith("close") and n > self.closeable(
                    o.contract_id, o.action, o.order_id
                ):
                    raise Rejected("closing inventory unavailable")
                ex, positions, margin, cash = self._candidate(o.contract_id, o.action, n)
                shadow = deepcopy(self)
                shadow.cash, shadow.positions = cash, positions
                so = shadow.orders[order_id]
                so.remaining -= n
                so.status = "filled" if so.remaining == 0 else "pending"
                shadow.consumed[ex["key"]] = shadow.consumed.get(ex["key"], 0) + n
                so.freeze = (
                    ZERO
                    if not so.remaining
                    else shadow._freeze_for(so.contract_id, so.action, so.remaining)
                )
                # Refresh other pending freezes where possible; stale quotes retain
                # their prior frozen amount rather than releasing unknown needs.
                for other in shadow.orders.values():
                    if other.order_id != order_id and other.status == "pending":
                        try:
                            other.freeze = max(
                                other.freeze,
                                shadow._freeze_for(other.contract_id, other.action, other.remaining),
                            )
                        except MissingInput:
                            pass
                if not self._fundable(shadow, o.mode):
                    raise Rejected("self-financing limit including all pending freezes")
                if o.mode == "ordinary":
                    self._ordinary_check(shadow, pre_nav)
                self.cash, self.positions, self.orders, self.consumed = (
                    shadow.cash,
                    shadow.positions,
                    shadow.orders,
                    shadow.consumed,
                )
                settled_payable = self._settle_fee_payable()
                self.total_fees += ex["fee"].amount
                self.total_impact += ex["impact"]
                self._record(
                    "fill",
                    order_id=order_id,
                    quantity=n,
                    action=o.action,
                    premium=ex["premium"],
                    fee=ex["fee"].amount,
                    fee_components=dict(ex["fee"].components),
                    fee_version=ex["fee"].version,
                    margin_version=margin.version,
                    liquidity_cost=ex["impact"],
                    quote_tick_id=ex["quote"].tick_id,
                    settled_external_fee_payable=settled_payable,
                    quote_source_time=ex["quote"].source_time,
                    assumed_excess_quantity=ex["assumed_excess_quantity"],
                )
                return n
            except (MissingInput, Rejected) as exc:
                reason = str(exc)
                if not allow_reduce or isinstance(exc, MissingInput):
                    break
        self._record("wait", order_id=order_id, reason=reason)
        return 0

    def request_cancel(self, order_id, *, authority=None):
        o = self.orders[order_id]
        if o.status != "pending":
            return
        if o.mode == "disposal" and authority != o.authority:
            raise Rejected("ordinary actor cannot cancel externally mandated disposal")
        o.cancel_requested = True
        self._record("cancel_request", order_id=order_id)

    def process_pending(self, *, cancel_confirmations: Mapping[str, str | None] | None = None) -> dict:
        """One deterministic event batch after caller has applied known quotes/rules.

        Eligible existing orders are visited in arrival sequence; unavailable
        quotes do not block unrelated orders. Determined fills precede requested
        cancellation confirmations. Strategy should read the account afterwards.
        """
        result = {}
        for o in sorted(self.orders.values(), key=lambda item: item.sequence):
            if o.status == "pending":
                result[o.order_id] = self.fill(o.order_id)
        for order_id, authority in (cancel_confirmations or {}).items():
            self.confirm_cancel(order_id, authority=authority)
        return result

    def confirm_cancel(self, order_id, *, authority=None):
        o = self.orders[order_id]
        if o.status != "pending":
            return
        if not o.cancel_requested:
            raise Rejected("cancel must be requested before confirmed")
        if o.mode == "disposal" and authority != o.authority:
            raise Rejected("disposal cancel authority mismatch")
        released = o.freeze
        o.freeze, o.status = ZERO, "cancelled"
        self._record(
            "cancel_confirm",
            order_id=order_id,
            released_freeze=released,
            cancelled_quantity=o.remaining,
        )

    def register(self, registration: Registration):
        if not registration.rule_version or registration.registration_id in self.registrations:
            raise Rejected("registration needs unique ID and explicit verified rule version")
        totals = {}
        for side, entries in (("long", registration.long_locks), ("short", registration.short_locks)):
            for cid, q in entries:
                if cid not in self.positions or type(q) is not int or q <= 0:
                    raise Rejected("invalid registration lock")
                totals[(cid, side)] = totals.get((cid, side), 0) + q
        for (cid, side), q in totals.items():
            action = "sell_close" if side == "long" else "buy_close"
            if q > self.closeable(cid, action):
                raise Rejected("registration inventory unavailable")
        shadow = deepcopy(self)
        shadow.registrations[registration.registration_id] = registration
        if shadow._available() < 0:
            raise Rejected("registration exceeds funding")
        self.registrations = shadow.registrations
        self._record(
            "register",
            registration_id=registration.registration_id,
            rule_version=registration.rule_version,
        )

    def unregister(self, registration_id):
        shadow = deepcopy(self)
        del shadow.registrations[registration_id]
        if shadow._available() < 0:
            raise Rejected("unlocking protection creates unfundable intermediate margin")
        self.registrations = shadow.registrations
        self._record("unregister", registration_id=registration_id)

    def revalue(self) -> dict:
        """Known rule/settlement update: recompute margin, never inject/debit NAV cash."""
        state = self.snapshot()
        self._record(
            "margin_revalue",
            margin_version=self._margin().version,
            cash_shortfall=max(ZERO, -state["available"]),
        )
        return state

    def disposal_reserve(self) -> dict:
        """Short-first legal shadow path; all intermediate unlock peaks retained.

        No prospective cancellation release lowers this budget. Already reserved
        closing inventory is represented by its existing closing intent, never a
        second order: its shadow fill transfers only the filled portion's freeze
        into actual shadow payment/margin. Remaining and unrelated orders retain
        their freezes. The result is a reference budget, not a funded exit promise.
        """
        shadow = deepcopy(self)
        events = []
        try:
            m0 = shadow._margin().amount
            o0 = shadow.order_freeze
            f0 = shadow.cash - shadow.fee_payable - m0 - o0
            peak = ZERO

            def checkpoint(kind, **detail):
                nonlocal peak
                available = (
                    shadow.cash - shadow.fee_payable - shadow._margin().amount - shadow.order_freeze
                )
                demand = f0 - available
                peak = max(peak, demand)
                events.append(
                    {
                        "event": kind,
                        "cash": shadow.cash,
                        "margin": shadow._margin().amount,
                        "order_freeze": shadow.order_freeze,
                        "cumulative_demand": demand,
                        **detail,
                    }
                )

            for action, attr in (("buy_close", "short"), ("sell_close", "long")):
                while any(getattr(p, attr) for p in shadow.positions.values()):
                    choices = []
                    failures = []
                    for cid in sorted(shadow.positions):
                        if getattr(shadow.positions[cid], attr) == 0:
                            continue
                        # Use already-unlocked holdings before releasing protected
                        # groups. If necessary, choose one entire registered resource
                        # sufficient to unlock the next unit, never all same-cid groups.
                        if getattr(shadow.positions[cid], attr) - shadow._locks(cid, attr) > 0:
                            unlock_choices = [None]
                        else:
                            unlock_choices = [
                                rid
                                for rid, reg in sorted(shadow.registrations.items())
                                if any(
                                    c == cid and q > 0
                                    for c, q in (reg.short_locks if attr == "short" else reg.long_locks)
                                )
                            ]
                        for unlock_id in unlock_choices:
                            candidate = deepcopy(shadow)
                            local_events = []
                            before = candidate._available()
                            local_peak = D("-Infinity")
                            try:
                                if unlock_id is not None:
                                    del candidate.registrations[unlock_id]
                                    local_peak = max(local_peak, before - candidate._available())
                                    local_events.append(
                                        (
                                            "shadow_unregister",
                                            unlock_id,
                                            deepcopy(candidate.registrations),
                                        )
                                    )
                                ex, positions, margin, cash = candidate._candidate(cid, action, 1)
                                candidate.cash, candidate.positions = cash, positions
                                candidate.consumed[ex["key"]] = candidate.consumed.get(ex["key"], 0) + 1
                                existing_intent = next(
                                    (
                                        o
                                        for o in sorted(
                                            candidate.orders.values(), key=lambda o: o.sequence
                                        )
                                        if o.status == "pending"
                                        and o.contract_id == cid
                                        and o.action == action
                                        and o.remaining > 0
                                    ),
                                    None,
                                )
                                if existing_intent is not None:
                                    existing_intent.remaining -= 1
                                    existing_intent.status = (
                                        "filled" if existing_intent.remaining == 0 else "pending"
                                    )
                                    existing_intent.freeze = (
                                        ZERO
                                        if existing_intent.remaining == 0
                                        else candidate._freeze_for(
                                            cid, action, existing_intent.remaining
                                        )
                                    )
                                # No cancellation forecast: unrelated pending orders
                                # retain prior freezes, increased if the fill requires.
                                for other in candidate.orders.values():
                                    if other is not existing_intent and other.status == "pending":
                                        try:
                                            other.freeze = max(
                                                other.freeze,
                                                candidate._freeze_for(
                                                    other.contract_id, other.action, other.remaining
                                                ),
                                            )
                                        except MissingInput:
                                            pass
                                local_peak = max(local_peak, before - candidate._available())
                                choices.append(
                                    (
                                        local_peak,
                                        cid,
                                        unlock_id or "",
                                        candidate,
                                        ex,
                                        local_events,
                                        None if existing_intent is None else existing_intent.order_id,
                                    )
                                )
                            except (MissingInput, Rejected) as exc:
                                failures.append(f"{cid}: {exc}")
                    if not choices:
                        raise MissingInput("; ".join(failures) or "no legal reference disposal unit")
                    _, cid, _, after, ex, preparations, existing_intent_id = min(
                        choices, key=lambda x: (x[0], x[1], x[2])
                    )
                    for kind, rid, state in preparations:
                        shadow.registrations = state
                        checkpoint(kind, registration_id=rid)
                    shadow = after
                    checkpoint(
                        "shadow_fill",
                        contract=cid,
                        action=action,
                        quantity=1,
                        fee=ex["fee"].amount,
                        liquidity_cost=ex["impact"],
                        existing_close_intent=existing_intent_id,
                    )
            requirement = max(ZERO, peak)
            return {
                "known": True,
                "requirement": requirement,
                "reserve": max(D(".05") * self.initial_capital, requirement),
                "funding_gap": max(ZERO, requirement - f0),
                "events": events,
            }
        except (MissingInput, Rejected) as exc:
            return {
                "known": False,
                "requirement": None,
                "reserve": None,
                "funding_gap": None,
                "reason": str(exc),
                "events": events,
            }

    def snapshot(self) -> dict:
        margin = self._margin()
        val = self.valuation()
        reserve = self.disposal_reserve()
        available = self.cash - self.fee_payable - margin.amount - self.order_freeze
        return {
            "initial_capital": self.initial_capital,
            "cash": self.cash,
            "cash_equity": self.cash - self.fee_payable,
            "fee_payable": self.fee_payable,
            "nav": val["nav"],
            "nav_reliable": val["reliable"],
            "marks": val["marks"],
            "margin": margin.amount,
            "margin_version": margin.version,
            "order_freeze": self.order_freeze,
            "available": available,
            "reserve": reserve["reserve"],
            "reserve_known": reserve["known"],
            "ordinary_surplus": None if not reserve["known"] else available - reserve["reserve"],
            "risk_triggered": self.risk_triggered,
            "fees_paid": self.total_fees - self.fee_payable,
            "fees_incurred": self.total_fees,
            "liquidity_cost_paid": self.total_impact,
            "positions": {
                cid: {
                    "long": p.long,
                    "short": p.short,
                    "long_locked": self._locks(cid, "long"),
                    "short_locked": self._locks(cid, "short"),
                    "long_closeable": self.closeable(cid, "sell_close"),
                    "short_closeable": self.closeable(cid, "buy_close"),
                }
                for cid, p in self.positions.items()
                if p.long or p.short
            },
        }

    def score(self) -> dict:
        """Read-only residual mark and unpaid exit-cost estimate, never a real fill."""
        shadow = deepcopy(self)
        value = self.cash - self.fee_payable
        estimated_fee = ZERO
        estimated_impact = ZERO
        stale = False
        try:
            for cid, pos in shadow.positions.items():
                for action, quantity, sign, side in (
                    ("sell_close", pos.long, 1, "sell"),
                    ("buy_close", pos.short, -1, "buy"),
                ):
                    if not quantity:
                        continue
                    try:
                        q = shadow._quote(cid, side)
                    except MissingInput:
                        stale = True
                        q = shadow.cost_anchors.get((cid, side))
                    if q is None or not q.side_valid(side):
                        raise MissingInput(f"{cid}: no valid residual price/depth anchor")
                    price = q.bid if side == "sell" else q.ask
                    depth = q.bid_depth if side == "sell" else q.ask_depth
                    key = (cid, side, q.tick_id)
                    consumed = shadow.consumed.get(key, 0)
                    contract = shadow.contracts[cid]
                    impact = cumulative_impact(
                        consumed + quantity, depth, contract.tick_size * contract.multiplier
                    ) - cumulative_impact(consumed, depth, contract.tick_size * contract.multiplier)
                    fee = shadow._fee(cid, action, quantity)
                    value += sign * price * contract.multiplier * quantity
                    estimated_fee += fee.amount
                    estimated_impact += impact
                    shadow.consumed[key] = consumed + quantity
            score = value - estimated_fee - estimated_impact
            return {
                "scorable": True,
                "score": score,
                "return": (score - self.initial_capital) / self.initial_capital,
                "stale": stale,
                "residual": any(p.long or p.short for p in self.positions.values()),
                "estimated_unpaid_fee": estimated_fee,
                "estimated_unpaid_impact": estimated_impact,
            }
        except MissingInput as exc:
            return {"scorable": False, "score": None, "reason": str(exc)}


def synthetic_fee(per_contract="1") -> FeeModel:
    """Explicit synthetic fixture. Not a historical exchange/commission schedule."""

    def fee(contract, action, quantity, at):
        amount = D(per_contract) * quantity
        return Fee(amount, "SYNTHETIC_ONLY", {"synthetic_fee": amount})

    return fee


def synthetic_margin(per_short="100") -> MarginModel:
    """Explicit synthetic fixture; registered groups receive no implicit discount."""

    def margin(positions, registrations, at):
        return Margin(D(per_short) * sum(p.short for p in positions.values()), "SYNTHETIC_ONLY")

    return margin
