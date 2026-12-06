"""Causal current M0 fallback when the full C6 panel has no published slot."""

from copy import deepcopy
from .state_blocks import ns as stamp, number
from ..features import encoding as micro_encoding
import pandas as pd


def _action_context(account, cid, meta, quote, quality, at, core_ids, core_alive):
    current = bool(
        quote is not None
        and quote.session == account.session
        and account.market_open
        and 0 <= (at - quote.source_time).total_seconds() <= 300
        and quality
    )
    statuses = {}
    for action in ("buy_open", "buy_close", "sell_open", "sell_close"):
        if action == "sell_open":
            permission = "fail"
        elif action == "buy_open":
            permission = (
                "pass" if cid not in core_ids and core_alive and meta["compatibility_valid"] else "fail"
            )
        else:
            permission = "pass"
        if action in ("buy_close", "sell_close"):
            close = account.closeable(cid, action) if cid in account.contracts else 0
            inventory = "pass" if close > 0 else "fail"
        else:
            inventory = "pass"
        side = "buy" if action.startswith("buy") else "sell"
        qstatus = (
            "unknown" if quote is None else "pass" if current and quote.side_valid(side) else "fail"
        )
        statuses[action] = dict(
            status=dict(
                permission=permission,
                identity="pass" if meta["compatibility_valid"] else "unknown",
                quote=qstatus,
                inventory=inventory,
                funding="not_evaluated",
                path="not_evaluated",
            )
        )
    return dict(
        asof_ns=stamp(at),
        published_ns=stamp(at),
        selection_cutoff_ns=stamp(at),
        actions=statuses,
        quantity_specific_audit_not_run=True,
    )


def minimal_market(account, at, row, metadata, source_legs, ids):
    slot = stamp(at)
    raw, quotes = [], {}
    for cid in ids:
        q = account.quotes.get(cid)
        quality = q is not None and q.source_time <= at
        quotes[cid] = (q, quality)
        bid = number(None if q is None else q.bid)
        ask = number(None if q is None else q.ask)
        two_sided = bool(
            q is not None and quality and q.side_valid("buy", False) and q.side_valid("sell", False)
        )
        mid = None if not two_sided else (bid + ask) / 2
        tick = number(metadata[cid].get("tick_size"))
        raw.append(
            dict(
                contract_id=cid,
                asof_ns=slot,
                source_time_ns=stamp(q.source_time) if q and quality else None,
                selection_cutoff_ns=slot,
                segment_id=account.session,
                age_seconds=None if q is None else (at - q.source_time).total_seconds(),
                bid_price1=bid,
                ask_price1=ask,
                bid_price_valid=bool(q and quality and q.side_valid("sell", False)),
                ask_price_valid=bool(q and quality and q.side_valid("buy", False)),
                bid_size1=None if q is None else q.bid_depth,
                ask_size1=None if q is None else q.ask_depth,
                bid_size1_conflict=not quality,
                ask_size1_conflict=not quality,
                relative_spread=(ask - bid) / mid if mid else None,
                relative_spread_valid_300=two_sided,
                spread_ticks=(ask - bid) / tick if two_sided and tick and tick > 0 else None,
                spread_ticks_valid_300=bool(two_sided and tick and tick > 0),
            )
        )
    frame = pd.DataFrame(raw)
    for key in ("asof_ns", "source_time_ns", "selection_cutoff_ns"):
        frame[key] = pd.array([r[key] for r in raw], dtype="Int64")
    tensor, _, _ = micro_encoding.encode_contract_frame(frame, "M0")
    names = list(micro_encoding.column_names("M3"))
    contracts = {}
    core_ids = set(getattr(account, "j_core_ids", row["contract_ids"])) | set(
        getattr(account, "j_core_lineage_ids", ())
    )
    core_alive = any(
        cid in account.positions and (account.positions[cid].long or account.positions[cid].short)
        for cid in core_ids
    )
    for i, cid in enumerate(ids):
        original = source_legs.get(cid, {}).get("risk", {})
        risk = {
            key: deepcopy(original.get(key))
            for key in ("formal_mid_iv", "formal_delta_f", "formal_gamma_f", "formal_vega_raw", "tau")
        }
        risk.update(
            F_formal=original.get("F"),
            formal_complete=bool(original.get("ready")),
            asof_ns=slot,
            published_ns=slot,
            source_time_ns=None if not original.get("source_time") else stamp(original["source_time"]),
        )
        q, quality = quotes[cid]
        contracts[cid] = dict(
            asof_ns=slot,
            published_ns=slot,
            pool_id=metadata[cid].get("pool_id"),
            terms_version_id=metadata[cid].get("terms_version_id"),
            iv_risk=risk,
            micro=dict(
                asof_ns=slot,
                published_ns=slot,
                names=names,
                values=tensor[i].tolist() + [0.0] * 34,
                source_time_ns=stamp(q.source_time) if q and quality else None,
                selection_cutoff_ns=slot,
                source_kind="live_asof_M0_original_C6_encoding_higher_groups_uncomputed",
            ),
            action_context=_action_context(
                account, cid, metadata[cid], q, quality, at, core_ids, core_alive
            ),
        )
    return dict(
        snapshots=[
            dict(
                product_id=account.product,
                asof_ns=slot,
                published_ns=slot,
                segment_id=account.session,
                closed_segment_observation=not account.market_open,
                contracts=contracts,
                pools={},
            )
        ],
        metadata=metadata,
        coverage=dict(
            status="current_minimal",
            selected_slot_ns=slot,
            source_mode="current_minimal_no_saved_panel",
            no_higher_profile_features_computed=True,
            raw_market_dates_expanded=False,
        ),
    )
