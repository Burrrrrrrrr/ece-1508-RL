"""Bind the original C6/J state contract to the actual account being replayed."""

from copy import deepcopy
from dataclasses import replace
from decimal import Decimal
import json
import math
from pathlib import Path
from types import SimpleNamespace

from ..core import MissingInput, civil
from ..core.option_account import cumulative_impact
from . import projection
from .common_view import build_common_observation, project_common_state
from .continuous import coefficients
from .fallback_market import minimal_market
from .optimizer_context import ACTIONS, add_optimizer_observation, quote_signature
from .panels import HistoricalPanels
from .planning import control_config, snapshot_from_row
from .state_blocks import ns, plain


def read_product_scales(path, product):
    registry = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    row = registry["products"].get(str(product))
    if not row or row.get("status") != "ready_engineering" or not row.get("runtime_config"):
        raise MissingInput("No admitted F1 scale configuration for this product")
    return control_config(row["runtime_config"])


def _minutes(at, exit_at, sessions):
    if exit_at is None or not sessions:
        return None
    total = 0.0
    for day in set(str(x)[:10] for x in sessions):
        for start, end in (("09:30", "11:30"), ("13:00", "15:00")):
            lo, hi = max(at, civil(day + "T" + start)), min(civil(exit_at), civil(day + "T" + end))
            total += max(0.0, (hi - lo).total_seconds()) / 60
    return total


class HistoricalObservation:
    """Create one per request at successful initial handoff, before ordinary trades.

    panels may be a J194 feature_panels directory, a provider with get_snapshot,
    or None for live M0 and properly masked uncomputed higher-order features.
    The retained original engine uses civil Chinese market nanoseconds.
    """

    def __init__(self, opening, *, product_scales, profile="M3", panels=None, sessions=()):
        self.request_id = opening.request_id
        self.product = opening.product_id
        self.profile = profile
        self.sessions = tuple(sessions or opening.metadata.get("sessions", ()))
        self.exit_at = opening.metadata.get("exit_at")
        self.product_config = (
            read_product_scales(product_scales, self.product)
            if isinstance(product_scales, (str, Path))
            else control_config(product_scales)
        )
        self.config = self.product_config
        self.market = HistoricalPanels(panels) if isinstance(panels, (str, Path)) else panels
        self.freeze_core = True
        self.first = opening.asof
        self.core = [
            dict(
                contract_id=leg["contract_id"],
                initial_long=max(0, leg["quantity"]),
                initial_short=max(0, -leg["quantity"]),
                known_at_ns=ns(opening.asof),
            )
            for leg in opening.assembled["snapshot"]["legs"]
            if leg["role"] == "core"
        ]
        if not self.core:
            raise MissingInput("Initial handoff needs the actual core inventory")
        self.scale_origin, self.cost_scale_origin = {}, {}
        self.last_signature = None
        self.last_asof = None

    def _row_for_plan(self, row):
        snapshot = snapshot_from_row(row, freeze_core=self.freeze_core)
        maps = coefficients(snapshot)
        return dict(row, bounds_lots=dict(low=maps["lo"].tolist(), high=maps["hi"].tolist()))

    def _lock(self, frame, account):
        if self.scale_origin:
            return
        legs = frame.assembled["snapshot"]["legs"]
        gross = tuple(
            math.fsum(abs(leg["quantity"] * leg["unit_risk"][i]) for leg in legs) for i in range(3)
        )
        # Lock only before the first ordinary intervention. Opening inventory is
        # the accepted handoff; later ordinary fills cannot recalibrate scales.
        clean_start = all(
            not (
                event.get("event") == "fill"
                and civil(event["at"]) > civil(self.first)
                and account.orders.get(event.get("order_id")) is not None
                and account.orders[event["order_id"]].mode == "ordinary"
            )
            for event in account.trace
            if event.get("at") is not None
        )
        self.scale_origin = {"status": "explicit_product_fallback"}
        self.cost_scale_origin = {"status": "explicit_product_fallback"}
        if not clean_start:
            return
        if all(math.isfinite(v) and v > 0 for v in gross):
            self.config = replace(self.config, risk_scales=gross)
            self.scale_origin["status"] = "account_gross_locked"
        friction = Decimal(0)
        holds = {r["contract_id"]: r for r in frame.intake.get("holds", ())}
        for core in self.core:
            cid = core["contract_id"]
            pos = account.positions.get(cid)
            if pos is None or pos.long and pos.short:
                return
            signed = pos.long - pos.short
            if signed == 0:
                continue
            row = holds.get(cid, {})
            quote = row.get("quote") or {}
            if (
                not quote.get("mid_ready")
                or not quote.get("side_ready")
                or row.get("fee_error")
                or not row.get("fee_version")
            ):
                return
            if (
                not quote.get("tick_id")
                or quote.get("age_seconds") is None
                or not 0 <= float(quote["age_seconds"]) <= 300
            ):
                return
            stamp = quote.get("source_time")
            if (
                not stamp
                or civil(stamp) > civil(frame.asof)
                or int(row.get("signed_current_qty", 0)) != signed
            ):
                return
            depth = quote.get("ask_depth" if signed < 0 else "bid_depth")
            consumed = row.get("consumed_lots")
            if type(depth) is not int or depth <= 0 or type(consumed) is not int or consumed < 0:
                return
            if any(v is None for v in (quote.get("ask"), quote.get("bid"), row.get("fee_amount"))):
                return
            mult, tick = account.contracts[cid].multiplier, account.contracts[cid].tick_size
            spread = (Decimal(str(quote["ask"])) - Decimal(str(quote["bid"]))) * mult / 2
            n = abs(signed)
            friction += (spread + Decimal(str(row["fee_amount"]))) * n
            friction += cumulative_impact(consumed + n, depth, tick * mult) - cumulative_impact(
                consumed, depth, tick * mult
            )
        if friction > 0:
            self.config = replace(self.config, cost_scale=float(friction / account.initial_capital))
            self.cost_scale_origin["status"] = "account_close_friction_locked"

    def __call__(self, frame):
        if self.request_id != frame.request_id or self.product != frame.product_id:
            raise ValueError("A live observer belongs to one request")
        at = civil(frame.asof)
        if self.last_asof is not None and at <= self.last_asof:
            raise ValueError("Decision times for one observer must strictly increase")
        account = frame.account()
        self._lock(frame, account)
        intake = frame.intake
        records = {r["contract_id"]: r for r in intake.get("candidates", ())}
        records.update({r["contract_id"]: r for r in intake.get("holds", ())})
        meta = {}
        for cid, contract in account.contracts.items():
            r = records.get(cid, {})
            risk = r.get("risk") or {}
            known = bool(
                r.get("terms_version_id")
                and r.get("pool_id")
                and r.get("terms_active_from")
                and r["terms_active_from"][:10] <= at.date().isoformat()
            )
            index = self.product in ("IO", "HO", "MO")
            entry = dict(
                contract_id=cid,
                product_id=self.product,
                option_type=contract.option_type,
                K=str(contract.strike),
                multiplier=str(contract.multiplier),
                tick_size=str(contract.tick_size),
                expiry_date=contract.expiry,
                terms_version_id=r.get("terms_version_id"),
                pool_id=r.get("pool_id"),
                effective_from_ns=ns(r.get("terms_active_from")),
                numeric_terms_visible_from_ns=ns(risk.get("known_terms_at")),
                compatibility_valid=known,
                price_unit="index_points" if index else "cny_per_underlying_unit",
                settlement_kind="cash" if index else "physical",
            )
            meta[cid] = entry
        core_ids = [r["contract_id"] for r in self.core]
        ids = (
            set(core_ids)
            | set(records)
            | {cid for cid, p in account.positions.items() if p.long or p.short}
        )
        ids.update(o.contract_id for o in account.orders.values() if o.status == "pending")
        row = dict(contract_ids=core_ids, direction=intake["direction"])
        market = (
            self.market.get_snapshot(self.product, ns(at), sorted(ids), metadata=meta)
            if self.market
            else None
        )
        if not market or not market["snapshots"]:
            market = minimal_market(account, at, row, meta, records, sorted(ids))
        facts = plain(
            {
                name: getattr(account, name)
                for name in (
                    "initial_capital",
                    "cash",
                    "fee_payable",
                    "product",
                    "contracts",
                    "positions",
                    "registrations",
                    "orders",
                    "now",
                    "session",
                    "market_open",
                    "risk_triggered",
                    "total_fees",
                    "total_impact",
                    "_sequence",
                )
            }
        )
        facts["asof_ns"] = ns(at)
        for order in facts["orders"].values():
            order["submitted_at_ns"] = ns(order["submitted_at"])
            order["deadline_ns"] = ns(order.get("deadline"))
        finance = account.snapshot()
        summary = dict(
            asof_ns=ns(at),
            nav=finance["nav"],
            available_cash=finance["available"],
            margin=finance["margin"],
            reserve=finance["reserve"],
            order_freeze=account.order_freeze,
            initial_direction=row["direction"],
            authority=intake.get("original_request_authority"),
            mode="risk_reduction" if account.risk_triggered else "ordinary",
            remaining_management_minutes=_minutes(at, self.exit_at, self.sessions),
        )
        candidates = [
            dict(
                contract_id=r["contract_id"],
                permission_status=(
                    "pass" if meta[r["contract_id"]]["compatibility_valid"] else "unknown"
                ),
            )
            for r in intake.get("candidates", ())
            if r["contract_id"] in meta
        ]
        common = build_common_observation(
            dict(
                decision_ns=ns(at),
                product_id=self.product,
                account_facts=facts,
                account_summary=summary,
                metadata=meta,
                core_reference=self.core,
                candidates=candidates,
                decision_segment_id=account.session,
                market_open=account.market_open,
                audit=dict(request_id=self.request_id, initial_capital=str(account.initial_capital)),
            ),
            market,
        )
        for leg in common["audit"]["raw_state"]["legs"]:
            cid = leg["contract_id"]
            actions = leg["action_context"].setdefault("actions", {})
            for action in ACTIONS:
                status = actions.setdefault(action, {}).setdefault("status", {})
                known = (leg.get("metadata") or {}).get("compatibility_valid")
                status.update(
                    identity="pass" if known else "unknown",
                    inventory=(
                        "pass"
                        if action.endswith("open") or account.closeable(cid, action) > 0
                        else "fail"
                    ),
                    funding="not_evaluated",
                    path="not_evaluated",
                )
        common.update(project_common_state(common["audit"]["raw_state"]))
        base = projection._common(common["common_inputs"])
        projection._identity_bindings(base, common["audit"])
        current = dict(
            common=base,
            micro=projection._micro(common["micro_modules"], base, self.profile),
            operation_context=projection._context(
                common["structural_context"], {l["leg_index"] for l in base["legs"]}
            ),
        )
        envelope = dict(
            actor_state=current,
            critic_state=deepcopy(current),
            common_observation=common,
            audit={"projection": {"audit": {"leg_ids": common["audit"]["leg_ids"]}}},
        )
        engine = SimpleNamespace(account=account, last_management_signature=self.last_signature)
        out = add_optimizer_observation(envelope, self, engine, row, frame.assembled, aux_enabled=True)
        self.last_signature = quote_signature(account)
        self.last_asof = at
        return {key: out[key] for key in ("actor_state", "critic_state")}
