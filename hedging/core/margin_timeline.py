"""Fixed-data causal margin timeline for bounded option episode replay.

Extends the approved ETF opening-reference proxy to cross-day maintenance.
An unknown official publication time remains unknown. The explicit research
availability assumption is following-calendar-day 00:00 Shanghai time; no
current daily close/settlement is revealed at 15:00 or before.

This module reads no market-data files, scans no datasets and never changes
positions/cash. The default RuleBook reads the existing local rule metadata.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal as D
from typing import Iterable, Mapping
import re

import pandas as pd
from .option_account import Contract, Margin, MissingInput
from .funding_math import ETF_PRODUCTS, INDEX_PRODUCTS, etf_margin, naked_margin
from .rulebook import RuleBook

VERSION = "HD-EPISODE-MARGIN-TIMELINE-20261002-v1"
SHANGHAI = timezone(timedelta(hours=8))
MID_CUTOFF = "14:56:59.999999"
MAX_AGE = 300


def canonical_index_contract_id(value):
    """Map the two real CFFEX option code forms without merging products.

    Only IO/MO/HO + YYMM + C/P + positive integer strike is admitted. Delimiters
    are either both present or both absent; arbitrary punctuation is not stripped.
    Callers retain the original value separately as source_contract_id.
    """
    if not isinstance(value, str):
        raise MissingInput("index contract ID must be a string")
    match = re.fullmatch(
        r"(IO|MO|HO)([0-9]{2})(0[1-9]|1[0-2])(?:-([CP])-([1-9][0-9]*)|([CP])([1-9][0-9]*))", value
    )
    if match is None:
        raise MissingInput("invalid IO/MO/HO option contract ID: " + value)
    product, year, month, side_h, strike_h, side, strike = match.groups()
    return product + year + month + (side_h or side) + (strike_h or strike)


def civil(value):
    """Engine timestamps are naive Shanghai civil datetimes, not UTC."""
    if isinstance(value, str):
        value = pd.Timestamp(value)
    if not isinstance(value, datetime):
        raise MissingInput("datetime required")
    return value.astimezone(SHANGHAI).replace(tzinfo=None) if value.tzinfo else value


def daystr(value):
    return value.isoformat()[:10] if isinstance(value, (date, datetime)) else str(value)[:10]


def iso(value):
    return civil(value).isoformat() + "+08:00" if value is not None else None


def next_midnight(day):
    return datetime.combine(date.fromisoformat(day) + timedelta(days=1), datetime.min.time())


def decimal(value, *, zero=False):
    try:
        result = D(str(value))
    except Exception as exc:
        raise MissingInput("non-numeric reference") from exc
    if not result.is_finite() or result < 0 or (not zero and result == 0):
        raise MissingInput("invalid reference sign/finiteness")
    return result


def row_time(row):
    raw = row.get("source_time", row.get("timestamp"))
    return civil(raw) if raw is not None else None


def _latest_quote(rows, day):
    """Select latest known first, then judge it; never backtrack around bad data."""
    cutoff = datetime.fromisoformat(day + "T" + MID_CUTOFF)
    candidates = []
    for row in rows:
        t = row_time(row)
        if t is not None and t.date().isoformat() == day and t <= cutoff:
            candidates.append((t, row))
    if not candidates:
        return None, ["no_quote_before_reference_cutoff"]
    newest = max(t for t, _ in candidates)
    latest = [r for t, r in candidates if t == newest]
    row = latest[-1]
    reasons = []
    if newest < datetime.fromisoformat(day + "T13:00:00"):
        reasons.append("reference_quote_not_current_PM_segment")
    age = pd.Timestamp(cutoff) - pd.Timestamp(newest)
    if not pd.Timedelta(0) <= age <= pd.Timedelta(seconds=MAX_AGE):
        reasons.append("reference_quote_age_exceeds_300_seconds")
    keys = ("bid_price1", "ask_price1", "bid_size1", "ask_size1")
    if any(r.get("conflict") or r.get("same_timestamp_L1_conflict") for r in latest):
        reasons.append("latest_quote_conflict")
    if any(any(str(r.get(k)) != str(row.get(k)) for k in keys) for r in latest):
        reasons.append("latest_quote_conflict")
    try:
        bid = decimal(row.get("bid_price1"))
        ask = decimal(row.get("ask_price1"))
        if bid > ask:
            reasons.append("crossed_reference_quote")
    except MissingInput:
        reasons.append("missing_or_invalid_two_sided_reference_price")
    return {
        "row": row,
        "timestamp": newest,
        "cutoff": cutoff,
        "age_seconds": age.value / 1_000_000_000,
        "age_nanoseconds": age.value,
    }, list(dict.fromkeys(reasons))


def _term_at(terms, cid, day):
    candidates = [
        r for r in terms.get(cid, []) if daystr(r["effective_from"]) <= day <= daystr(r["effective_to"])
    ]
    if len(candidates) != 1:
        return None, ["missing_or_ambiguous_effective_terms"]
    term = candidates[0]
    reasons = []
    if term.get("reconstructed_fields_complete") is False or term.get("future_static_strike_used"):
        reasons.append("effective_terms_not_usable")
    if term.get("initial_listing_exchange_verified") is False:
        reasons.append("listing_terms_evidence_incomplete")
    return term, reasons


def _same_terms(left, right):
    return (
        left is not None
        and right is not None
        and all(
            str(left.get(k)) == str(right.get(k)) for k in ("strike", "multiplier", "effective_from")
        )
    )


def _availability(row, day, *, underlying=False):
    """Retain actual publication evidence separately from approved assumptions."""
    if row.get("source_published_at"):
        known = civil(row["source_published_at"])
        if known < datetime.fromisoformat(day + "T15:00:00"):
            raise MissingInput("daily_publication_time_precedes_close")
        return known, row["source_published_at"], "source_publication_timestamp"
    if underlying and row.get("research_available_from"):
        known = civil(row["research_available_from"])
        if known < next_midnight(day):
            raise MissingInput("underlying_daily_research_availability_precedes_approved_midnight")
        return (
            known,
            None,
            row.get("availability_basis", "approved_next_calendar_midnight_research_assumption"),
        )
    return (
        next_midnight(day),
        None,
        "approved_next_calendar_midnight_research_assumption_not_source_publication",
    )


class MarginTimeline:
    """Fixed-data adapter; missing references never release an existing short.

    Contracts and reference records are immutable inputs after construction.
    A bounded cache retains only the last successful query for each contract;
    holdings and their aggregate margin are always evaluated afresh.
    """

    def __init__(self, contracts, records, *, rulebook=None):
        self.contracts = dict(contracts)
        self.records = records
        self.rulebook = rulebook or RuleBook(etf_fee_mode="research")
        self._records = defaultdict(list)
        for r in records:
            self._records[r["contract_id"]].append(r)
        self._starts = {}
        self._last_query = {}
        for cid, rr in self._records.items():
            rr.sort(key=lambda r: (civil(r["active_from"]), r["phase"] != "maintenance"))
            self._starts[cid] = [civil(r["active_from"]) for r in rr]
        # Caller may schedule both phase boundaries and later information arrivals.
        # A late arrival does not reorder the logical phases used by reference_at.
        event_rows = defaultdict(list)
        for r in records:
            event_rows[r["active_from"]].append((r, "phase_boundary"))
            if (
                r["status"] == "ready"
                and r["known_at"]
                and civil(r["known_at"]) > civil(r["active_from"])
            ):
                event_rows[r["known_at"]].append((r, "reference_becomes_available"))
        self.events = [
            {
                "at": t,
                "contract_ids": sorted({r["contract_id"] for r, _ in rr}),
                "phases": sorted({r["phase"] for r, _ in rr}),
                "event_types": sorted({kind for _, kind in rr}),
            }
            for t, rr in sorted(event_rows.items())
        ]

    def reference_at(self, contract_id, at):
        at = civil(at)
        cached = self._last_query.get(contract_id)
        if cached is not None and cached[0] == at:
            return cached[1]
        # A new (even earlier) time must pass the normal phase/availability gate.
        # Failed queries leave no successful cache entry for this contract.
        self._last_query.pop(contract_id, None)
        starts = self._starts.get(contract_id, [])
        pos = bisect_right(starts, at) - 1
        if pos < 0:
            raise MissingInput(f"{contract_id}: margin timeline not active")
        # Logical trading phase outranks publication time. A delayed T maintenance
        # value cannot replace the T+1 opening rule simply because it arrived later.
        row = max(
            self._records[contract_id][: pos + 1],
            key=lambda r: (r["trading_day"], r["phase"] == "maintenance"),
        )
        if row["status"] != "ready":
            raise MissingInput(f"{contract_id}: funding reference missing: " + "|".join(row["reasons"]))
        if row["known_at"] is None or civil(row["known_at"]) > at:
            raise MissingInput(f"{contract_id}: funding reference not yet available")
        self._last_query[contract_id] = (at, row, None)
        return row

    def additive_per_short(self, contract_id, at):
        """Single-short gross amount for a caller's additive capacity calculation."""
        at = civil(at)
        cached = self._last_query.get(contract_id)
        if cached is not None and cached[0] == at and cached[2] is not None:
            return cached[2]
        row = self.reference_at(contract_id, at)
        c = self.contracts[contract_id]
        rule = row["margin_rule"]
        if rule["formula"] == "etf_12_7" and c.product in ETF_PRODUCTS:
            amount = etf_margin(
                c.option_type,
                D(row["reference_price"]),
                D(row["underlying_reference"]),
                c.strike,
                c.multiplier,
            )
        elif rule["formula"] == "index_alpha_beta" and c.product in INDEX_PRODUCTS:
            amount = naked_margin(
                c.option_type,
                D(row["reference_price"]),
                D(row["underlying_reference"]),
                c.strike,
                c.multiplier,
                D(rule["alpha"]),
                D(rule["beta"]),
                put_cap=False,
            )
        else:
            raise MissingInput("funding formula/product mismatch")
        self._last_query[contract_id] = (at, row, amount)
        return amount

    per_contract_amount = additive_per_short

    def __call__(self, positions, registrations, at):
        if registrations:
            raise MissingInput("automatic combination margin discounts are not admitted")
        # Missing data cannot manufacture releases, but an account with no shorts
        # has no short margin to preserve. Long valuation remains the ledger's task.
        shorts = [(cid, p.short) for cid, p in positions.items() if p.short]
        if not shorts:
            return Margin(D(0), VERSION + ":NO_SHORTS")
        amount = D(0)
        versions = []
        for cid, n in shorts:
            if type(n) is not int or n < 0:
                raise MissingInput("integer short position required")
            amount += self.additive_per_short(cid, at) * n
            row = self.reference_at(cid, at)
            versions.append(
                row["margin_rule"]["version"] + ":" + row["phase"] + ":" + row["reference_kind"]
            )
        return Margin(amount, VERSION + ":" + "+".join(sorted(set(versions))))


def build_margin_timeline(
    contracts: Mapping[str, Contract],
    session_dates: Iterable,
    previous_sessions: Mapping,
    terms: Iterable[dict],
    underlying_daily: Iterable[dict],
    ticks,
    official_daily: Iterable[dict] = (),
    listing_references: Iterable[dict] = (),
    adjustments: Iterable[dict] = (),
    *,
    rulebook=None,
    etf_research_enabled=False,
    etf_baseline_override_admitted=False,
):
    """Build all selected-contract facts; availability is enforced at query time.

    `session_dates` are the already verified actual trading sessions in the fixed
    episode. `previous_sessions[day]` must come from that exchange's real calendar.
    It may also be nested by product. No weekday arithmetic is used to invent it.
    `ticks` may be a flat iterable or a contract_id -> iterable mapping.
    Source rows are caller-supplied fixed data; this function performs no I/O.
    """
    book = rulebook or RuleBook(etf_fee_mode="research")
    sessions = sorted({daystr(x) for x in session_dates})
    terms_map = defaultdict(list)
    tick_map = defaultdict(list)
    daily_map = defaultdict(list)
    official_map = defaultdict(list)
    listing_map = defaultdict(list)
    for r in terms:
        if r["contract_id"] in contracts:
            terms_map[r["contract_id"]].append(r)
    flat_ticks = (r for rr in ticks.values() for r in rr) if isinstance(ticks, Mapping) else ticks
    for r in flat_ticks:
        if r.get("contract_id") in contracts:
            tick_map[r["contract_id"]].append(r)
    for r in underlying_daily:
        daily_map[(r["product_id"], daystr(r["trade_date"]))].append(r)
    for r in official_daily:
        source = dict(r)
        raw_id = source["contract_id"]
        if source.get("product_id") in INDEX_PRODUCTS or str(raw_id)[:2] in INDEX_PRODUCTS:
            cid = canonical_index_contract_id(raw_id)
            if source.get("product_id", cid[:2]) != cid[:2]:
                raise MissingInput("official_settlement_product_mismatch")
            if source.get("source_contract_id") is not None:
                if canonical_index_contract_id(source["source_contract_id"]) != cid:
                    raise MissingInput("official source/canonical contract ID mismatch")
            else:
                source["source_contract_id"] = raw_id
            source["contract_id"] = cid
        # Preserve duplicate canonical contract/day records: ambiguity remains an
        # explicit missing reference, even if the two source IDs are aliases.
        official_map[(source["contract_id"], daystr(source["trade_date"]))].append(source)
    for r in listing_references:
        listing_map[(r["contract_id"], daystr(r.get("reference_date", r.get("trade_date"))))].append(r)
    adjustment_rows = list(adjustments)
    records = []
    for cid, c in contracts.items():
        if c.product not in ETF_PRODUCTS | INDEX_PRODUCTS:
            raise MissingInput("product outside option-only contract")
        for day in sessions:
            prev_map = previous_sessions.get(c.product, previous_sessions)
            prev = prev_map.get(day) if isinstance(prev_map, Mapping) else None
            prev = daystr(prev) if prev is not None else None
            for phase in ("opening", "maintenance"):
                reference_day = prev if phase == "opening" else day
                active = (
                    datetime.fromisoformat(day + "T09:30:00")
                    if phase == "opening"
                    else next_midnight(day)
                )
                reasons = []
                kind = None
                price = None
                source_ids = []
                quote_info = None
                known = None
                option_pub = None
                option_availability_basis = None
                source_contract_id = None
                ud = None
                underlying = None
                underlying_known = None
                underlying_pub = None
                rule = None
                listing = None
                term, errs = _term_at(terms_map, cid, day)
                reasons.extend(errs)
                if term:
                    try:
                        if (
                            decimal(term["strike"]) != c.strike
                            or decimal(term["multiplier"]) != c.multiplier
                            or term["option_type"] != c.option_type
                            or term["product_id"] != c.product
                        ):
                            reasons.append(
                                "contract_terms_changed_fixed_contract_requires_explicit_roll"
                            )
                    except MissingInput:
                        reasons.append("invalid_effective_terms")
                if phase == "opening" and (prev is None or prev >= day):
                    reasons.append("previous_actual_session_unavailable")
                events = [
                    r
                    for r in adjustment_rows
                    if r.get("product_id") == c.product
                    and phase == "opening"
                    and prev is not None
                    and prev < daystr(r["effective_date"]) <= day
                ]
                if events:
                    reasons.append("adjusted_previous_underlying_reference_not_available")
                if reference_day:
                    ur = daily_map.get((c.product, reference_day), [])
                    if len(ur) != 1:
                        reasons.append("missing_or_ambiguous_underlying_daily_close")
                    else:
                        ud = ur[0]
                        try:
                            underlying = decimal(ud.get("close"))
                            underlying_known, underlying_pub, _ = _availability(
                                ud, reference_day, underlying=True
                            )
                        except MissingInput as exc:
                            reasons.append(str(exc))
                else:
                    reasons.append("underlying_reference_date_unknown")
                # New listings use their own official opening reference; they never
                # acquire a fabricated prior-session settlement from this table.
                lr = listing_map.get((cid, day), []) if phase == "opening" else []
                if len(lr) > 1:
                    reasons.append("ambiguous_listing_reference")
                elif len(lr) == 1:
                    listing = lr[0]
                    kind = "official_listing_opening_reference"
                    try:
                        price = decimal(listing["listing_opening_reference"], zero=True)
                        if (
                            decimal(listing["strike"]) != c.strike
                            or decimal(listing["multiplier"]) != c.multiplier
                        ):
                            reasons.append("listing_reference_terms_mismatch")
                    except MissingInput as exc:
                        reasons.append(str(exc))
                    observations = [
                        row_time(r)
                        for r in tick_map[cid]
                        if row_time(r) is not None and row_time(r).date().isoformat() == day
                    ]
                    known = min(observations) if observations else None
                    if known is None:
                        reasons.append("listing_reference_has_no_observed_contract_tick")
                    option_availability_basis = (
                        "first_observed_contract_tick_research_assumption_not_source_publication"
                    )
                    source_ids = [
                        listing.get("source_id") or "official_listing_reference_missing_source_id"
                    ]
                    if not listing.get("source_id"):
                        reasons.append("listing_reference_source_missing")
                elif reference_day:
                    official = official_map.get((cid, reference_day), [])
                    if len(official) > 1:
                        reasons.append("ambiguous_official_settlement")
                    elif len(official) == 1:
                        source = official[0]
                        kind = (
                            "official_current_settlement_used_as_previous"
                            if phase == "opening"
                            else "official_current_settlement"
                        )
                        source_contract_id = source.get("source_contract_id", source["contract_id"])
                        try:
                            if source.get("product_id", c.product) != c.product:
                                raise MissingInput("official_settlement_product_mismatch")
                            price = decimal(source.get("settlement"), zero=True)
                            known, option_pub, option_availability_basis = _availability(
                                source, reference_day
                            )
                        except MissingInput as exc:
                            reasons.append(str(exc))
                        source_ids = [
                            source.get("source_id")
                            or source.get("source_archive")
                            or source.get("source_file")
                            or "caller_supplied_official_daily"
                        ]
                    elif c.product in INDEX_PRODUCTS:
                        reasons.append("official_index_option_settlement_missing")
                    elif not etf_research_enabled:
                        reasons.append("ETF_proxy_requires_explicit_research_opt_in")
                    else:
                        kind = (
                            "previous_session_L1_mid_proxy"
                            if phase == "opening"
                            else "current_session_L1_mid_maintenance_proxy"
                        )
                        quote_info, errors = _latest_quote(tick_map[cid], reference_day)
                        reasons.extend(errors)
                        if quote_info and not errors:
                            q = quote_info["row"]
                            price = (decimal(q["bid_price1"]) + decimal(q["ask_price1"])) / D(2)
                            source_ids = [
                                q.get("tick_id") or f"{q.get('source_id')}:{q.get('source_row')}"
                            ]
                        known = next_midnight(reference_day)
                        option_availability_basis = (
                            "approved_next_calendar_midnight_research_assumption_not_source_publication"
                        )
                    if phase == "opening":
                        prior_term, errors = _term_at(terms_map, cid, reference_day)
                        reasons.extend(errors)
                        if not _same_terms(term, prior_term):
                            reasons.append("adjacent_contract_terms_not_identical")
                try:
                    mr = book.margin_parameters(c.product, day, phase)
                    if mr.get("baseline_only") and not etf_baseline_override_admitted:
                        raise MissingInput("ETF_baseline_formula_requires_explicit_research_admission")
                    rule = {
                        "formula": mr["formula"],
                        "version": mr["version"],
                        "rule_date": day,
                        "phase": phase,
                        "alpha": str(mr["alpha"]) if mr.get("alpha") is not None else None,
                        "beta": str(mr["beta"]) if mr.get("beta") is not None else None,
                        "source_ids": list(mr["source_ids"]),
                        "ETF_baseline_research_admitted": bool(mr.get("baseline_only")),
                    }
                except MissingInput as exc:
                    reasons.append(str(exc))
                if known is not None and underlying_known is not None:
                    known = max(known, underlying_known)
                elif known is None or underlying_known is None:
                    reasons.append("reference_known_at_unavailable")
                if phase == "maintenance" and known is not None and not reasons:
                    # Verified publication evidence can make a true daily update
                    # available after that close; otherwise the approved default
                    # is next midnight. Both option and underlying must be known.
                    # Advance for verified same-day knowledge if appropriate, but
                    # never move the phase boundary later for delayed publication.
                    # A later known_at leaves this scheduled phase explicitly unknown.
                    active = min(active, known)
                # At midnight an unavailable maintenance update becomes explicitly
                # missing instead of silently extending yesterday's opening facts.
                reasons = list(dict.fromkeys(reasons))
                records.append(
                    {
                        "version": VERSION,
                        "contract_id": cid,
                        "product_id": c.product,
                        "trading_day": day,
                        "phase": phase,
                        "reference_date": day if listing is not None else reference_day,
                        "previous_actual_session": prev,
                        "active_from": iso(active),
                        "known_at": iso(known),
                        "source_published_at": option_pub,
                        "availability_basis": option_availability_basis,
                        "reference_kind": kind,
                        "reference_price": str(price) if price is not None else None,
                        "underlying_reference": str(underlying) if underlying is not None else None,
                        "underlying_reference_date": reference_day,
                        "underlying_known_at": iso(underlying_known),
                        "underlying_source_published_at": underlying_pub,
                        "underlying_source_id": (
                            (ud.get("source_file") or ud.get("source")) if ud else None
                        ),
                        "margin_rule": rule,
                        "source_ids": source_ids,
                        "source_contract_id": source_contract_id,
                        "quote_cutoff": iso(quote_info["cutoff"]) if quote_info else None,
                        "quote_timestamp": iso(quote_info["timestamp"]) if quote_info else None,
                        "quote_age_seconds": quote_info["age_seconds"] if quote_info else None,
                        "quote_age_nanoseconds": quote_info["age_nanoseconds"] if quote_info else None,
                        "effective_terms_from": term.get("effective_from") if term else None,
                        "effective_terms_source_ids": term.get("source_ids", []) if term else [],
                        "adjustment_event_ids": sorted({r.get("event_id", "unknown") for r in events}),
                        "adjustment_coverage": "known_training_option_adjustments_not_complete_dividend_calendar",
                        "status": "ready" if not reasons else "missing",
                        "reasons": reasons,
                        "source_official_fields_overwritten": False,
                        "raw_settlement": None,
                        "raw_prev_settlement": None,
                    }
                )
    return MarginTimeline(contracts, records, rulebook=book)
