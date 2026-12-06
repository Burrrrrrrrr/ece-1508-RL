"""Event-time driver with separate actor observations and execution-market records."""

from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

from .execution import OrderIntent, money, preview
from .frames import _rows, civil, segment
from .option_account import MissingInput, Quote, Rejected


@dataclass(frozen=True)
class DecisionAction:
    intents: tuple = ()
    close_only: bool = False


def preview_live(adapter, intents, *, close_only=False):
    """A fresh as-of projection, including pending freezes, inventory and market state."""
    return preview(adapter.frame.with_account(adapter.account), intents, close_only=close_only)


def read_events(path):
    """Stream one request's normalized JSONL market-clock tape in source order."""
    return _rows(Path(path))


def _quote(row):
    if isinstance(row, Quote):
        return row
    at = civil(row["source_time"])
    return Quote(
        row["contract_id"],
        row["tick_id"],
        at,
        row.get("session") or segment(at),
        *(money(row[k]) if row.get(k) is not None else None for k in ("bid", "ask")),
        row.get("bid_depth"),
        row.get("ask_depth")
    )


def _exit_orders(adapter, log):
    a = adapter.account
    if not a.market_open or any(
        o.status == "pending" and o.mode == "ordinary" for o in a.orders.values()
    ):
        return
    # A deterministic supervisor retry after the actor has chosen a complete exit.
    for action in ("buy_close", "sell_close"):
        for cid in sorted(a.positions):
            qty = a.closeable(cid, action)
            if action == "sell_close":
                c = a.contracts[cid]
                pool = adapter.legs.get(cid, {}).get("pool_id")
                if any(
                    p.short
                    and a.contracts[k].option_type == c.option_type
                    and a.contracts[k].expiry == c.expiry
                    and (pool is None or adapter.legs.get(k, {}).get("pool_id") == pool)
                    for k, p in a.positions.items()
                ):
                    continue
            if qty > 0:
                try:
                    o = adapter.submit(
                        OrderIntent(cid, action, qty), close_only=True, allow_reduce=True
                    )
                    log.append(
                        {
                            "at": a.now,
                            "event": "supervisor_submit",
                            "order_id": o.order_id,
                            "lots": o.accepted,
                        }
                    )
                except (MissingInput, Rejected) as exc:
                    log.append(
                        {"at": a.now, "event": "blocked_close", "contract_id": cid, "reason": str(exc)}
                    )


def _dispatch(adapter, sequences, log):
    """One live leg per sequence; unrelated outstanding sequences remain visible."""
    a = adapter.account
    for seq in tuple(sequences):
        if seq["active"] is not None:
            previous = a.orders[seq["active"]]
            if previous.status == "pending":
                continue
            if previous.remaining:
                log.append(
                    {
                        "at": a.now,
                        "event": "sequence_stopped",
                        "order_id": previous.order_id,
                        "reason": "Unfilled quantity on cancelled predecessor",
                        "unsubmitted": len(seq["rest"]),
                    }
                )
                sequences.remove(seq)
                continue
        if adapter.exit_latched and not seq["exit"]:
            log.append(
                {
                    "at": a.now,
                    "event": "sequence_stopped",
                    "reason": "Exit superseded ordinary remainder",
                    "unsubmitted": len(seq["rest"]),
                }
            )
            sequences.remove(seq)
            continue
        if not seq["rest"]:
            sequences.remove(seq)
            continue
        intent = seq["rest"].pop(0)
        try:
            order = adapter.submit(intent, close_only=seq["exit"])
            seq["active"] = order.order_id
            log.append(
                {
                    "at": a.now,
                    "event": "policy_submit",
                    "order_id": order.order_id,
                    "contract_id": intent.contract_id,
                    "lots": order.accepted,
                }
            )
        except (Rejected, MissingInput) as exc:
            log.append(
                {
                    "at": a.now,
                    "event": "sequence_stopped",
                    "contract_id": intent.contract_id,
                    "reason": str(exc),
                    "unsubmitted": len(seq["rest"]),
                }
            )
            sequences.remove(seq)


def _activate_before(adapter, at, sequences, log):
    """Process a pending order that becomes eligible between observed market updates."""
    a = adapter.account
    while a.market_open:
        times = [
            o.submitted_at + timedelta(seconds=1) for o in a.orders.values() if o.status == "pending"
        ]
        due = [t for t in times if a.now < t < at and segment(t) == a.session]
        if not due:
            break
        fills = adapter.advance(min(due), a.session)
        log.append({"at": a.now, "event": "activation", "fills": fills})
        if any(fills.values()):
            _risk_review(adapter, log[-1])
        _dispatch(adapter, sequences, log)


def _risk_review(adapter, batch):
    a = adapter.account
    val = a.valuation()
    batch["nav"], batch["mark_reliable"] = val["nav"], val["reliable"]
    reasons = ["10_percent_loss"] if a.risk_triggered else []
    try:
        available = a._available()
    except MissingInput as exc:
        available = None
        batch["missing_margin"] = str(exc)
    reserve = a.disposal_reserve()
    if available is not None:
        if available < 0:
            reasons.append("cash_or_margin_shortfall")
        if reserve["known"] and available < reserve["reserve"]:
            reasons.append("disposal_reserve_shortfall")
    if not reserve["known"]:
        batch["missing_reserve"] = reserve.get("reason")
    batch["risk_reasons"] = reasons
    if reasons:
        adapter.latch_exit()


def replay_events(adapter, events, *, frame_builder=None, policy=None):
    """A single approved path. Same-time events must be supplied as one batch.

    quote.source_time is the raw timestamp; the enclosing event.at is availability.
    The calendar supplies real session/market_open, one-minute risk and five-minute
    decision ticks (including handoff), plus the mandatory exit and scoring ticks.
    frame_builder(adapter,event) constructs live risk/scenarios, then policy(frame)
    returns DecisionAction. The policy never sees future events or the outcome.
    """
    if (frame_builder is None) != (policy is None):
        raise ValueError("Supply both frame_builder and policy, or neither for controlled HOLD")
    start_cash = adapter.account.cash
    trace_start = len(adapter.account.trace)
    log, sequences, previous, score = [], [], None, None
    for e in events:
        at = civil(e["at"])
        if previous is not None and at <= previous:
            raise ValueError("Supply a strictly ordered stream of complete timestamp batches")
        if at < adapter.account.now:
            raise ValueError("Replay cannot rewind its account")
        if e.get("request_id") and e["request_id"] != adapter.frame.request_id:
            raise ValueError("Market event belongs to another request")
        if adapter.exit_at is not None and adapter.account.now < adapter.exit_at < at:
            raise MissingInput("Tape skipped the mandatory 14:50 event")
        if adapter.score_at is not None and at > adapter.score_at:
            raise MissingInput("Tape skipped terminal scoring")
        _activate_before(adapter, at, sequences, log)
        session = e["session"]
        # A caller may inject a true MarginTimeline with availability-checked dated
        # records. No new policy action can directly install a funding reference.
        model = e.get("margin_model")
        known = e.get("margin_known_at")
        if "margin_records" in e:
            from .margin_timeline import MarginTimeline

            if model is not None:
                raise ValueError("Choose one funding adapter")
            model = MarginTimeline(adapter.account.contracts, e["margin_records"])
        fills = adapter.advance(
            at,
            session,
            tuple(_quote(q) for q in e.get("quotes", [])),
            market_open=e["market_open"],
            margin_model=model,
            margin_known_at=known,
            cancel_confirmations=e.get("cancel_confirmations"),
            contract_adjustments=e.get("contract_adjustments", ()),
            adjusted_margin_records=e.get("adjusted_margin_records"),
        )
        batch = {"at": at, "event": "market", "fills": fills}
        log.append(batch)
        if (
            e.get("risk_check")
            or any(fills.values())
            or model is not None
            or e.get("contract_adjustments")
        ):
            _risk_review(adapter, batch)
        if adapter.score_at == at:
            score = adapter.terminal_score()
            break
        if e["market_open"]:
            _dispatch(adapter, sequences, log)
        if e.get("decision") and not adapter.exit_latched and policy is not None:
            if not e["market_open"]:
                raise ValueError("A policy decision cannot run during a closed session")
            try:
                frame = frame_builder(adapter, e)
                if frame.request_id != adapter.frame.request_id:
                    raise ValueError("Rebuilt decision belongs to a different request")
                frame = frame.with_account(adapter.account)
                adapter.frame = frame
                adapter.legs = {l["contract_id"]: l for l in frame.assembled["snapshot"]["legs"]}
                action = policy(frame)
                if not isinstance(action, DecisionAction):
                    raise TypeError("policy must return DecisionAction")
                if action.close_only:
                    adapter.latch_exit()
                if action.intents:
                    sequences.append(
                        {"active": None, "exit": action.close_only, "rest": list(action.intents)}
                    )
                    _dispatch(adapter, sequences, log)
                batch["decision"] = "close_only" if action.close_only else "continue"
            except MissingInput as exc:
                batch["decision"], batch["reason"] = "input_unavailable", str(exc)
        if adapter.exit_latched and not any(seq["exit"] for seq in sequences):
            _exit_orders(adapter, log)
        previous = at
    return {
        "score": score,
        "complete": score is not None,
        "events": log,
        "ledger": adapter.account.trace[trace_start:],
        "start_cash": start_cash,
        "initial_capital": adapter.account.initial_capital,
        "end_cash": adapter.account.cash,
        "end_fee_payable": adapter.account.fee_payable,
        "external_cash": Decimal(0),
        "adjustments": adapter.adjustments.transitions,
    }


def audit_episode(result):
    """Reconcile each posted fill's premium, sign, fee and impact to the cash ledger."""
    cash = money(result["start_cash"])
    orders = {}
    fills = 0
    last = None
    for row in result["ledger"]:
        at = civil(row["at"])
        if last is not None and at < last:
            raise AssertionError("Ledger event time reversed")
        last = at
        if row["event"] == "submit":
            orders[row["order_id"]] = at
        if row["event"] == "fill":
            if (
                row["order_id"] in orders
                and at < orders[row["order_id"]] + timedelta(seconds=1)
                or civil(row["quote_source_time"]) > at
            ):
                raise AssertionError("Fill used a future quote or preceded activation")
            q = row["quantity"]
            if type(q) is not int or q <= 0:
                raise AssertionError("Nonpositive/noninteger fill")
            sign = -1 if row["action"].startswith("buy") else 1
            cash += sign * money(row["premium"]) - money(row["fee"]) - money(row["liquidity_cost"])
            cash -= money(row.get("settled_external_fee_payable", 0))
            fills += 1
        if row["event"] == "external_fee":
            cash -= money(row["fee_paid_now"])
        if (
            cash != money(row["cash"])
            or cash < 0
            or ("order_freeze" in row and money(row["order_freeze"]) < 0)
            or any(p["long"] < 0 or p["short"] < 0 for p in row["positions"].values())
        ):
            raise AssertionError("Cash, freeze or position reconciliation failed")
    if cash != money(result["end_cash"]) or money(result["external_cash"]) != 0:
        raise AssertionError("Terminal cash differs from self-financed ledger")
    score = result.get("score") or {}
    if (
        score.get("scorable")
        and not score.get("residual")
        and cash != money(score["score"]) + money(result["end_fee_payable"])
    ):
        raise AssertionError("Flat terminal cash, fee payable and score disagree")
    return {
        "passed": True,
        "fills": fills,
        "cash_reconciled": str(cash),
        "complete": result["complete"],
    }
