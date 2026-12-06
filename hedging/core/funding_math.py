"""Pure funding calculations and dated adapters; prices are never inferred.

Historical source tables live in rules/. This module does not promote a formula
or an unbounded initial notice to evidence of a complete historical schedule.
Caller supplies admitted, dated facts; absent facts raise MissingInput.
"""

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, ROUND_HALF_UP
from typing import Mapping

from .option_account import Contract, Fee, Margin, MissingInput, Position, Registration

D = Decimal
ZERO = D(0)
FEN = D(".01")
ETF_PRODUCTS = {"510050", "510300", "510500", "588000", "588080", "159915", "159919", "159922"}
INDEX_PRODUCTS = {"IO", "MO", "HO"}


def money(value):
    return value.quantize(FEN, rounding=ROUND_HALF_UP)


def positive(value, name, allow_zero=False):
    if (
        not isinstance(value, D)
        or not value.is_finite()
        or value < 0
        or (value == 0 and not allow_zero)
    ):
        raise MissingInput(f"{name}: a finite admitted Decimal value is required")
    return value


def naked_margin(option_type, settlement, underlying, strike, multiplier, alpha, beta, *, put_cap):
    """One contract at Decimal precision; ETF put cap differs from index formula.

    alpha/beta are supplied from the applicable historical rule, NOT looked up
    from an undated product default. settlement/underlying refer to prev-day
    inputs for opening or published current-day inputs for maintenance.
    """
    p = positive(settlement, "option settlement", allow_zero=True)
    s = positive(underlying, "underlying reference")
    k = positive(strike, "strike")
    u = positive(multiplier, "contract multiplier")
    a = positive(alpha, "margin alpha")
    b = positive(beta, "margin beta")
    if a > 1 or b > 1:
        raise MissingInput("invalid fractional margin rate")
    if option_type == "C":
        quote_margin = p + max(a * s - max(k - s, ZERO), a * b * s)
    elif option_type == "P":
        quote_margin = p + max(a * s - max(s - k, ZERO), a * b * k)
        if put_cap:
            quote_margin = min(quote_margin, k)
    else:
        raise MissingInput("C/P option type required")
    # CFFEX sub-fen rounding is not established by the retained sources. Keep
    # exact Decimal result rather than silently inventing a broker convention.
    return quote_margin * u


def etf_margin(option_type, settlement, underlying, strike, multiplier):
    # 7% floor is 12% * (7/12); compute directly to avoid recurring-Decimal error.
    p = positive(settlement, "option settlement", allow_zero=True)
    s = positive(underlying, "underlying reference")
    k = positive(strike, "strike")
    u = positive(multiplier, "contract unit")
    if option_type == "C":
        v = p + max(D(".12") * s - max(k - s, ZERO), D(".07") * s)
    elif option_type == "P":
        v = min(p + max(D(".12") * s - max(s - k, ZERO), D(".07") * k), k)
    else:
        raise MissingInput("C/P option type required")
    return money(v * u)


@dataclass(frozen=True)
class FundingFact:
    contract_id: str
    trade_date: date
    reference_date: date
    known_at: datetime
    phase: str  # opening or maintenance; not an arbitrary live-price choice
    option_settlement: D
    underlying_reference: D
    source_ids: tuple[str, ...]
    reference_kind: str = "previous_settlement"
    underlying_reference_date: date | None = None
    listing_reference_source_ids: tuple[str, ...] = ()

    def check(self, at):
        if self.trade_date != at.date() or self.known_at > at:
            raise MissingInput("funding fact is not admitted for this date/time")
        if self.phase == "opening":
            if self.reference_kind == "listing_opening_reference":
                if (
                    self.reference_date != self.trade_date
                    or not self.listing_reference_source_ids
                    or self.underlying_reference_date is None
                    or self.underlying_reference_date >= self.trade_date
                ):
                    raise MissingInput(
                        "listing opening reference needs explicit official evidence and prior underlying close"
                    )
            elif self.reference_kind != "previous_settlement" or self.reference_date >= self.trade_date:
                raise MissingInput("opening requires prior-session reference; no future close")
            elif self.underlying_reference_date not in (None, self.reference_date):
                raise MissingInput("option and underlying prior-session reference dates differ")
        elif self.phase == "maintenance":
            if self.reference_date != self.trade_date or self.reference_kind != "current_settlement":
                raise MissingInput("maintenance reference must be the published current session")
            if self.underlying_reference_date not in (None, self.trade_date):
                raise MissingInput("maintenance requires current-session underlying close")
        else:
            raise MissingInput("unknown funding phase")
        if not self.source_ids:
            raise MissingInput("funding source required")


@dataclass(frozen=True)
class MarginRule:
    product: str
    start: datetime
    end: datetime  # explicit inclusive evidence boundary, not infinity
    formula: str  # etf_12_7 or index_alpha_beta
    version: str
    source_ids: tuple[str, ...]
    alpha: D | None = None
    beta: D | None = None


@dataclass(frozen=True)
class FeeRule:
    product: str
    action: str
    start: date
    end: date
    exchange_per_contract: D | None
    clearing_per_contract: D | None
    version: str
    source_ids: tuple[str, ...]


class HistoricalTradeFees:
    """Only complete dated components may be charged; unknown != zero.

    For CFFEX an explicit zero clearing component means the applicable exchange
    tariff is the complete ordinary trade fee, not a guessed missing input.
    Exercise and submission/cancellation fees are separate event calculators.
    """

    def __init__(self, rules):
        self.rules = tuple(rules)

    def __call__(self, contract, action, quantity, at):
        if type(quantity) is not int or quantity <= 0:
            raise ValueError("positive integer quantity required")
        candidates = [
            x
            for x in self.rules
            if x.product == contract.product and x.action == action and x.start <= at.date() <= x.end
        ]
        if len(candidates) != 1:
            raise MissingInput("missing or overlapping historical fee rule")
        r = candidates[0]
        if not r.source_ids:
            raise MissingInput("fee rule source required")
        exchange = positive(r.exchange_per_contract, "exchange fee", allow_zero=True) * quantity
        clearing = positive(r.clearing_per_contract, "clearing fee", allow_zero=True) * quantity
        if contract.product in ETF_PRODUCTS:
            commission = D(quantity)
        elif contract.product in INDEX_PRODUCTS:
            commission = D(5) * quantity
        else:
            raise MissingInput("product outside O scope")
        return Fee(
            exchange + clearing + commission,
            r.version,
            {
                "official_exchange": exchange,
                "official_clearing": clearing,
                "research_commission": commission,
            },
        )


@dataclass(frozen=True)
class AdmittedCombination:
    registration_id: str
    kind: str  # call_debit, put_debit, call_credit, put_credit, short_straddle, short_strangle
    call_or_first_id: str
    put_or_second_id: str
    quantity: int
    eligible_from: date
    eligible_through: date
    source_ids: tuple[str, ...]
    rule_version: str


class HistoricalMargins:
    """Gross shorts + explicitly admitted and registered ETF combinations.

    This is the calculation adapter, not an exchange eligibility adjudicator.
    No combination is created automatically; registration locks must match the
    supplied admitted group. Unlocking recomputes naked margin first.
    """

    def __init__(self, contracts: Mapping[str, Contract], rules, facts, combinations=()):
        self.contracts = dict(contracts)
        self.rules = tuple(rules)
        self.facts = dict(facts)
        self.combinations = {x.registration_id: x for x in combinations}

    def _one(self, cid, at):
        c = self.contracts[cid]
        candidates = [r for r in self.rules if r.product == c.product and r.start <= at <= r.end]
        if len(candidates) != 1:
            raise MissingInput("missing or overlapping margin rule")
        r = candidates[0]
        if not r.source_ids:
            raise MissingInput("margin rule source required")
        fact = self.facts.get(cid)
        if fact is None:
            raise MissingInput(f"missing official funding reference: {cid}")
        if fact.contract_id != cid:
            raise MissingInput("funding identity mismatch")
        fact.check(at)
        if r.formula == "etf_12_7" and c.product in ETF_PRODUCTS:
            m = etf_margin(
                c.option_type, fact.option_settlement, fact.underlying_reference, c.strike, c.multiplier
            )
        elif r.formula == "index_alpha_beta" and c.product in INDEX_PRODUCTS:
            m = naked_margin(
                c.option_type,
                fact.option_settlement,
                fact.underlying_reference,
                c.strike,
                c.multiplier,
                r.alpha,
                r.beta,
                put_cap=False,
            )
        else:
            raise MissingInput("unsupported product/formula combination")
        return m, r.version, fact

    def __call__(
        self, positions: Mapping[str, Position], registrations: Mapping[str, Registration], at
    ):
        used_long = {}
        used_short = {}
        total = ZERO
        versions = set()
        for rid, registration in registrations.items():
            group = self.combinations.get(rid)
            if (
                group is None
                or not group.source_ids
                or not group.eligible_from <= at.date() <= group.eligible_through
                or registration.rule_version != group.rule_version
            ):
                raise MissingInput("combination eligibility not admitted")
            a = self.contracts[group.call_or_first_id]
            b = self.contracts[group.put_or_second_id]
            n = group.quantity
            if type(n) is not int or n <= 0:
                raise MissingInput("positive integer combination quantity required")
            if (
                a.product != b.product
                or a.product not in ETF_PRODUCTS
                or a.expiry != b.expiry
                or not a.expiry
                or a.multiplier != b.multiplier
            ):
                raise MissingInput("combination must match product/expiry/unit")
            kind = group.kind
            if kind in {"short_straddle", "short_strangle"}:
                if a.option_type != "C" or b.option_type != "P":
                    raise MissingInput("Call/Put pair required")
                if kind == "short_straddle" and a.strike != b.strike:
                    raise MissingInput("equal strikes required")
                if kind == "short_strangle" and b.strike >= a.strike:
                    raise MissingInput("OTM strike ordering required")
                ll = {}
                sl = {a.contract_id: n, b.contract_id: n}
                ma, va, fa = self._one(a.contract_id, at)
                mb, vb, fb = self._one(b.contract_id, at)
                if (
                    fa.phase,
                    fa.reference_date,
                    fa.trade_date,
                    fa.reference_kind,
                    fa.underlying_reference_date,
                    fa.underlying_reference,
                ) != (
                    fb.phase,
                    fb.reference_date,
                    fb.trade_date,
                    fb.reference_kind,
                    fb.underlying_reference_date,
                    fb.underlying_reference,
                ):
                    raise MissingInput("combination legs must use consistent funding reference basis")
                if ma > mb:
                    extra = fb.option_settlement * b.multiplier
                elif mb > ma:
                    extra = fa.option_settlement * a.multiplier
                else:
                    extra = max(
                        fa.option_settlement * a.multiplier, fb.option_settlement * b.multiplier
                    )
                unit_margin = money(max(ma, mb) + extra)
                versions.update([va, vb])
            else:
                # First leg is the long leg, second leg the short leg.
                valid = {
                    "call_debit": ("C", a.strike < b.strike),
                    "call_credit": ("C", a.strike > b.strike),
                    "put_debit": ("P", a.strike > b.strike),
                    "put_credit": ("P", a.strike < b.strike),
                }
                if (
                    kind not in valid
                    or a.option_type != valid[kind][0]
                    or b.option_type != a.option_type
                    or not valid[kind][1]
                ):
                    raise MissingInput("invalid vertical spread")
                ll = {a.contract_id: n}
                sl = {b.contract_id: n}
                # Verify applicable single-leg rule even where group amount is zero.
                _, v, _ = self._one(b.contract_id, at)
                versions.add(v)
                unit_margin = (
                    ZERO if kind.endswith("debit") else money(abs(a.strike - b.strike) * a.multiplier)
                )
            if dict(registration.long_locks) != ll or dict(registration.short_locks) != sl:
                raise MissingInput("registration locks do not match admitted combination")
            for cid, q in ll.items():
                used_long[cid] = used_long.get(cid, 0) + q
            for cid, q in sl.items():
                used_short[cid] = used_short.get(cid, 0) + q
            total += n * unit_margin
            versions.add(group.rule_version)
        for cid, p in positions.items():
            if p.long < used_long.get(cid, 0) or p.short < used_short.get(cid, 0):
                raise MissingInput("combination resources exceed actual gross positions")
            naked = p.short - used_short.get(cid, 0)
            if naked:
                one, version, _ = self._one(cid, at)
                total += naked * one
                versions.add(version)
        if any(cid not in positions for cid in set(used_long) | set(used_short)):
            raise MissingInput("missing locked position")
        return Margin(total, "+".join(sorted(versions)) or "long_options_no_short_margin")


def cffex_submission_fee_2026(information_count, filled_order_count):
    """Daily progressive levy from 2026-06-01; per account/product/month.

    Information = submitted orders + cancellation messages. A partly filled
    order counts once in filled_order_count, not once per fill or contract.
    OTR <= 2 uses the left tariff column. Compute on final daily counts: partial
    intraday OTR changes can reduce the final levy, so do not repeatedly debit
    the full function value after every event.
    Source: rules/index_rules.json order_submission_fee_20260601.
    This arithmetic function does not itself certify a date/product/account.
    """
    if (
        type(information_count) is not int
        or type(filled_order_count) is not int
        or information_count < 0
        or filled_order_count < 0
        or filled_order_count > information_count
    ):
        raise ValueError("nonnegative integer event counts required; fills count distinct orders")
    low_otr = information_count <= 3 * max(filled_order_count, 1)
    rates = (D(0), D(".1"), D(".2")) if low_otr else (D(".1"), D(".2"), D(".4"))
    widths = (
        max(0, min(information_count, 8000) - 4000),
        max(0, min(information_count, 12000) - 8000),
        max(0, information_count - 12000),
    )
    return sum((q * rate for q, rate in zip(widths, rates)), ZERO)
