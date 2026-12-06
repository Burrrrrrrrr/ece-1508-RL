"""Historical account observations, live portfolio projection and episode collection."""

import math
import numpy as np

from ..core.frames import civil
from ..core.execution import ReplayAdapter
from ..core.option_account import MissingInput
from ..core.replay import DecisionAction, audit_episode, replay_events
from .learning import TrainingEpisode
from .menu import _risk


def observation_vector(frame, packet=None):
    """Use E0-scaled account facts and visible order book; optionally append registered C6.

    packet contains request_id, asof, profile, column_names and a contracts mapping
    from ID to rows in hedging.features.encoding.column_names(profile) order.
    Aggregate separately within current core calls, core puts, and the permitted
    auxiliary universe. Missing cells retain their own C6 validity flags.
    """
    a = frame.assembled
    s = a["snapshot"]
    e = float(s["E0"])
    legs = {l["contract_id"]: l for l in s["legs"]}
    pos = {k: l["quantity"] for k, l in legs.items()}
    r, _ = _risk(pos, legs)
    vals = [
        float(s[k]) / e if s.get(k) is not None else None
        for k in ("cash", "nav", "fee_payable", "freeze")
    ]
    vals += [
        float(a[k]) / e if a.get(k) is not None else None
        for k in ("baseline_margin_cny", "baseline_available_cash_cny", "current_dynamic_reserve_cny")
    ]
    vals += [float(v) for v in r]
    actual_time = civil(frame.asof)
    end = frame.metadata.get("exit_at")
    vals.append((civil(end) - actual_time).total_seconds() / 86400 if end else None)
    vals.extend(
        [
            math.sin(2 * math.pi * (actual_time.hour + actual_time.minute / 60) / 24),
            math.cos(2 * math.pi * (actual_time.hour + actual_time.minute / 60) / 24),
        ]
    )
    meta = {v["contract_id"]: v.get("type") for v in a.get("repricing_inputs", [])}
    for row in frame.intake.get("holds", []) + frame.intake.get("candidates", []):
        meta.setdefault(row["contract_id"], row.get("option_type"))
    groups = (
        [k for k, l in legs.items() if l["role"] == "core" and meta.get(k) == "C"],
        [k for k, l in legs.items() if l["role"] == "core" and meta.get(k) == "P"],
        [k for k, l in legs.items() if l["role"] == "auxiliary"],
    )
    for ids in groups:
        vals += [
            np.arcsinh(sum(max(pos[k], 0) for k in ids)),
            np.arcsinh(sum(max(-pos[k], 0) for k in ids)),
        ]
        costs = [
            2 * l["halfspread_cny"] / l["mid_cny"]
            for k in ids
            for l in [legs[k]]
            if l.get("mid_cny") and l.get("halfspread_cny") is not None
        ]
        vals.append(float(np.mean(costs)) if costs else None)
    raw = np.array(vals, float)
    good = np.isfinite(raw)
    data = np.r_[np.where(good, raw, 0.0), good]
    if packet is None:
        return data
    if packet["request_id"] != frame.request_id or civil(packet["asof"]) != actual_time:
        raise ValueError("C6 rows belong to a different request or observation instant")
    from ..features.encoding import column_names

    names = column_names(packet["profile"])
    if tuple(packet["column_names"]) != tuple(names):
        raise ValueError("Columns do not match the registered C6 profile")
    extra = []
    for ids in groups:
        values = [np.asarray(packet["contracts"][k], float) for k in ids if k in packet["contracts"]]
        if any(v.shape != (len(names),) or not np.isfinite(v).all() for v in values):
            raise ValueError("Invalid C6 contract row")
        extra.extend(np.mean(values, axis=0) if values else np.zeros(len(names)))
        extra.append(len(values) / max(1, len(ids)))
    return np.r_[data, extra]


def rebase_frame(template, adapter):
    """Use the shared J/H live projection of an exact as-of market template."""
    from ..core.observation import rebase_frame as shared_rebase

    return shared_rebase(adapter, {"at": template.asof, "market_frame": template})


def historical_episode(
    initial,
    events,
    market_frame_at,
    controller,
    learner,
    *,
    deterministic=False,
    epsilon=0.1,
    packet_at=None
):
    """Causal on-policy episode. market_frame_at(request_id, ISO timestamp) supplies dated inputs.

    Return TrainingEpisode plus the shared execution/terminal trace. A missing
    terminal score blocks learning; zero-decision accounts keep their actual R.
    """
    adapter = ReplayAdapter.from_frame(initial)
    if adapter.exit_at is None or adapter.score_at is None:
        raise MissingInput("Historical episode needs its original exit and scoring anchors")
    ex = set(initial.metadata.get("initial_core_lineage_ids", ()))
    ex.update(l["contract_id"] for l in initial.assembled["snapshot"]["legs"] if l["role"] == "core")
    sampled = []

    def build(ad, event):
        market_frame = market_frame_at(initial.request_id, event["at"])
        ex.update(market_frame.metadata.get("initial_core_lineage_ids", ()))
        return rebase_frame(market_frame, ad)

    def choose(frame):
        if frame.intake.get("finance", {}).get("checked_risk_triggered"):
            return DecisionAction((), True)
        optional = packet_at(frame.request_id, frame.asof) if packet_at is not None else None
        obs = observation_vector(frame, optional)
        c, state, action = controller.decide(
            frame,
            obs,
            learner,
            deterministic=deterministic,
            initial_core_lineage_ids=ex,
            epsilon=epsilon,
        )
        sampled.append((state, action))
        return DecisionAction(c.orders, c.persistent)

    result = replay_events(adapter, events, frame_builder=build, policy=choose)
    s = result.get("score") or {}
    if not result["complete"] or not s.get("scorable"):
        raise MissingInput("Cannot train from an unscored or incomplete historical episode")
    result["audit"] = audit_episode(result)
    return TrainingEpisode(tuple(sampled), float(s["return"])), result
