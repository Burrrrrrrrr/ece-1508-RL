"""Resolve dated sources, with opt-in and labelled ETF research fee assumptions.

The default remains strict. Research modes do not extend certified exchange-fee
intervals or promote an assumed clearing fee to a historical official fact.
"""

import json
from pathlib import Path
from datetime import date
from decimal import Decimal as D
from .option_account import Fee, MissingInput
from .funding_math import (
    ETF_PRODUCTS,
    INDEX_PRODUCTS,
    FeeRule,
    MarginRule,
    HistoricalTradeFees,
    HistoricalMargins,
)

HERE = Path(__file__).resolve().parent


class RuleBook:
    ETF_FEE_MODES = frozenset({"strict", "research", "research_sell_open_clearing_stress"})
    ETF_FEE_ASSUMPTION = "HD_ETF_CLEARING_ASSUMPTION_20261002_V1"

    def __init__(self, directory=HERE / "rules", *, etf_fee_mode="strict"):
        if etf_fee_mode not in self.ETF_FEE_MODES:
            raise ValueError("unknown ETF fee mode")
        self.etf_fee_mode = etf_fee_mode
        self.etf = json.loads((directory / "etf_rules.json").read_text(encoding="utf-8"))
        self.index = json.loads((directory / "index_rules.json").read_text(encoding="utf-8"))

    def fee_components(self, product, action, day):
        if action not in {"buy_open", "sell_open", "buy_close", "sell_close"}:
            raise MissingInput("only actual-fill fees supported here")
        if isinstance(day, date):
            day = day.isoformat()
        if product in INDEX_PRODUCTS:
            rows = [
                x
                for x in self.index["fees"]
                if x.get("event") == "actual_fill"
                and product in x["product_ids"]
                and x["effective_from"] <= day < x["effective_to"]
            ]
            if len(rows) != 1:
                raise MissingInput("no unique certified index trade-fee interval")
            x = rows[0]
            return {
                "exchange": D(x["official_cny_per_contract"]),
                "clearing": D(0),
                "commission": D(5),
                "version": x["id"],
                "source_ids": tuple(x["source_ids"]),
                "ready": True,
                "gap": None,
                "clearing_note": "15 CNY is complete official ordinary exchange trade tariff; no extra clearing component in retained schedule",
            }
        if product not in ETF_PRODUCTS:
            raise MissingInput("unknown option product")
        rows = [
            x
            for x in self.etf["fees"]
            if x.get("component") == "exchange_handling"
            and product in x["product_ids"]
            and x.get("effective_from")
            and x.get("effective_to")
            and x["effective_from"] <= day <= x["effective_to"]
        ]
        if len(rows) != 1:
            raise MissingInput("no unique ETF exchange-handling interval")
        x = rows[0]
        # Current clearing table observations do not establish historical dates.
        components = {
            "exchange": D(str(x["side_offset_rates"][action])),
            "clearing": None,
            "commission": D(1),
            "version": x["rule_id"],
            "source_ids": tuple(x["source_ids"]),
            "ready": False,
            "gap": "ETF_CLEARING_EFFECTIVE_HISTORY",
            "fee_mode": self.etf_fee_mode,
            "historically_complete": False,
            "research_admitted": False,
            "assumed_components": ("commission",),
            "assumption_ids": (),
            "component_source_ids": {
                "exchange": tuple(x["source_ids"]),
                "clearing": (),
                "commission": ("USER_CONFIRMED_ETF_RESEARCH_COMMISSION_1_CNY",),
            },
        }
        if self.etf_fee_mode == "strict":
            return components
        stress = self.etf_fee_mode == "research_sell_open_clearing_stress"
        clearing = D(".3") if action != "sell_open" or stress else D(0)
        assumption = self.ETF_FEE_ASSUMPTION + ("_SELL_OPEN_STRESS" if stress else "_BASE")
        snapshot = "sse_clearing_snapshot" if product.startswith(("5",)) else "szse_clearing_snapshot"
        components.update(
            clearing=clearing,
            ready=True,
            research_admitted=True,
            assumed_components=("clearing", "commission"),
            assumption_ids=(assumption,),
            version=x["rule_id"] + "+" + assumption,
            source_ids=tuple(x["source_ids"]) + (snapshot, assumption),
            clearing_note="Research-only historical extension of observed 0.3 CNY clearing tariff and sell-open waiver; full dated history remains unverified",
        )
        components["component_source_ids"]["clearing"] = (snapshot, assumption)
        return components

    def trade_fee(self, contract, action, quantity, at):
        components = self.fee_components(contract.product, action, at.date())
        if not components["ready"]:
            raise MissingInput("complete historical fee unavailable: " + components["gap"])
        if contract.product in ETF_PRODUCTS and self.etf_fee_mode != "strict":
            if type(quantity) is not int or quantity <= 0:
                raise ValueError("positive integer quantity required")
            amounts = {
                "official_exchange": components["exchange"] * quantity,
                "research_clearing_assumed": components["clearing"] * quantity,
                "research_commission": components["commission"] * quantity,
            }
            return Fee(sum(amounts.values(), D(0)), components["version"], amounts)
        rule = FeeRule(
            contract.product,
            action,
            at.date(),
            at.date(),
            components["exchange"],
            components["clearing"],
            components["version"],
            components["source_ids"],
        )
        return HistoricalTradeFees([rule])(contract, action, quantity, at)

    def margin_parameters(self, product, day, phase):
        """phase is a real trading open/daytime or published settlement event.

        No made-up 15:00 rule timestamp: a dated adjustment begins at the actual
        settlement event. It must not be visible in that morning's opening rule.
        """
        if isinstance(day, date):
            day = day.isoformat()
        if phase not in {"opening", "maintenance"}:
            raise MissingInput("opening/maintenance phase required")
        if product in INDEX_PRODUCTS:
            rank = {"open": 0, "settlement": 1}
            query = (day, 0 if phase == "opening" else 1)
            rows = [
                x
                for x in self.index["margins"]
                if product in x["product_ids"]
                and (x["effective_from"], rank[x["effective_from_phase"]])
                <= query
                < (x["effective_to"], rank[x["effective_to_phase"]])
            ]
            if len(rows) != 1:
                raise MissingInput("no unique certified index margin interval")
            x = rows[0]
            return {
                **x,
                "formula": "index_alpha_beta",
                "alpha": D(x["alpha"]),
                "beta": D(x["beta"]),
                "version": x["id"],
                "baseline_only": False,
            }
        if product in ETF_PRODUCTS:
            field = "option_previous_settlement" if phase == "opening" else "option_settlement"
            rows = [
                x
                for x in self.etf["margins"]
                if product in x["product_ids"]
                and x["inputs"]["P"] == field
                and x["effective_from"] <= day <= x["effective_to"]
            ]
            if len(rows) != 1:
                raise MissingInput("no unique ETF baseline formula interval")
            x = rows[0]
            return {**x, "formula": "etf_12_7", "version": x["rule_id"], "baseline_only": True}
        raise MissingInput("unknown option product")

    def margin_model(self, contracts, facts, combinations=(), *, dated_etf_override_admitted=False):
        book = self

        class Model:
            def __call__(self, positions, registrations, at):
                rules = {}
                for cid, p in positions.items():
                    if not p.short:
                        continue
                    c = contracts[cid]
                    f = facts.get(cid)
                    if f is None:
                        raise MissingInput("missing funding observation: " + cid)
                    f.check(at)
                    x = book.margin_parameters(c.product, at.date(), f.phase)
                    if x["baseline_only"] and not dated_etf_override_admitted:
                        raise MissingInput(
                            "ETF baseline known; applicable-date temporary override admission still required"
                        )
                    key = c.product
                    rule = MarginRule(
                        c.product,
                        at,
                        at,
                        x["formula"],
                        x["version"],
                        tuple(x["source_ids"]),
                        x.get("alpha"),
                        x.get("beta"),
                    )
                    if key in rules and rules[key] != rule:
                        raise MissingInput("mixed opening/maintenance phases for one product")
                    rules[key] = rule
                return HistoricalMargins(contracts, rules.values(), facts, combinations)(
                    positions, registrations, at
                )

        return Model()
