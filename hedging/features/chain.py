"""C5 cross-sections. Pure, same-asof computation; no account or fitted state.

Membership is supplied by the causal terms adapter, independently of quote
quality. All original target rows survive, including targets not yet visible.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

FEATURES = ("chain_quote_coverage", "local_spread_rank", "peer_depth_median")
VERSION = "hd_micro_c5_v1_20261006"
NS = 1_000_000_000


def _bool(frame, key):
    return frame[key].fillna(False).to_numpy(dtype=bool)


def _numeric(frame, key):
    return pd.to_numeric(frame[key], errors="coerce").to_numpy(dtype=float)


def _nanos(frame, key):
    values = pd.to_numeric(frame[key], errors="coerce").astype("Int64")
    return values.to_numpy(dtype=np.int64, na_value=np.iinfo(np.int64).min), values.notna().to_numpy()


def temporal_mask(frame, age_limit_seconds):
    """Honor current-session asof selection, including C1's close+1s rows."""
    at, at_valid = _nanos(frame, "asof_ns")
    source, source_valid = _nanos(frame, "source_time_ns")
    cutoff, cutoff_valid = _nanos(frame, "selection_cutoff_ns")
    age = _numeric(frame, "age_seconds")
    parsed = pd.to_datetime(frame["segment_id"].str.slice(0, 10), errors="coerce")
    midnight = parsed.to_numpy(dtype="datetime64[ns]").astype("int64")
    pm = frame["segment_id"].str.endswith("-PM").to_numpy()
    am = frame["segment_id"].str.endswith("-AM").to_numpy()
    start = midnight + np.where(pm, 13 * 3600, 9 * 3600 + 30 * 60) * NS
    end = midnight + np.where(pm, 15 * 3600, 11 * 3600 + 30 * 60) * NS
    actual_age_ns = at - np.where(source_valid, source, at)
    return (
        at_valid
        & source_valid
        & cutoff_valid
        & np.isfinite(age)
        & (age >= 0)
        & (age <= age_limit_seconds)
        & (actual_age_ns >= 0)
        & (actual_age_ns <= age_limit_seconds * NS)
        & (source <= np.minimum(at, cutoff))
        & (cutoff <= end)
        & (source >= start)
        & (source <= end)
        & (at >= start)
        & (at <= end + NS)
        & (am | pm)
    )


def compute_panel(frame, age_limit_seconds=300, radius=0.05):
    """Return original rows plus three candidates, masks, counts and evidence.

    Required validity flags are C1's age-specific flags. Membership and numeric
    terms are separate dependencies; missing F/IV/Greeks never gate this engine.
    quantity_scale_key identifies a declared comparable display-unit regime,
    not certification that vendor units are exchange lots.
    """
    if age_limit_seconds not in (60, 120, 300):
        raise ValueError("C5 ages are pre-registered: 60, 120, 300")
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("positive finite radius required")
    required = [
        "product_id",
        "trade_date",
        "contract_id",
        "asof_ns",
        "pool_id",
        "option_type",
        "expiry_date",
        "K",
        "is_observed_member",
        "is_known_member",
        "relative_spread",
        "depth",
        "quantity_scale_key",
        "age_seconds",
        "source_time_ns",
        "selection_cutoff_ns",
        "segment_id",
        f"relative_spread_valid_{age_limit_seconds}",
        f"depth_valid_{age_limit_seconds}",
    ]
    absent = sorted(set(required) - set(frame.columns))
    if absent:
        raise ValueError("missing input columns: " + ",".join(absent))
    out = frame.copy(deep=True)
    n = len(out)
    if out.duplicated(["product_id", "trade_date", "asof_ns", "contract_id"]).any():
        raise ValueError("duplicate actual contract at same observation time")
    observed = _bool(out, "is_observed_member")
    known = _bool(out, "is_known_member")
    if (known & ~observed).any():
        raise ValueError("known members must be a subset of observation members")
    kval = _numeric(out, "K")
    pool_ok = out["pool_id"].notna().to_numpy() & out["pool_id"].astype(str).ne("").to_numpy()
    pool_ok &= out["expiry_date"].notna().to_numpy() & out["option_type"].isin(["C", "P"]).to_numpy()
    pool_ok &= np.isfinite(kval) & (kval > 0)
    if "compatibility_valid" in out:
        pool_ok &= _bool(out, "compatibility_valid")
    member = observed & pool_ok
    time_ok = temporal_mask(out, age_limit_seconds)
    spread = _numeric(out, "relative_spread")
    depth = _numeric(out, "depth")
    sp_ok = (
        _bool(out, f"relative_spread_valid_{age_limit_seconds}")
        & time_ok
        & np.isfinite(spread)
        & (spread >= 0)
    )
    dp_ok = _bool(out, f"depth_valid_{age_limit_seconds}") & time_ok & np.isfinite(depth) & (depth > 0)
    qkey = out["quantity_scale_key"].fillna("").astype(str).to_numpy()
    source, _ = _nanos(out, "source_time_ns")
    ages = _numeric(out, "age_seconds")

    floats = {
        k: np.full(n, np.nan)
        for k in FEATURES
        + (
            "chain_known_quote_coverage",
            "pool_quote_max_age_seconds",
            "pool_quote_time_span_seconds",
            "local_known_spread_rank",
            "local_known_peer_depth_median",
        )
    }
    nanos = {
        k: np.full(n, None, dtype=object)
        for k in ("pool_quote_source_min_ns", "pool_quote_source_max_ns")
    }
    counts = {
        k: np.zeros(n, dtype=np.int32)
        for k in (
            "pool_member_count",
            "pool_quote_count",
            "pool_known_member_count",
            "pool_known_quote_count",
            "pool_proxy_member_count",
            "local_neighborhood_count",
            "spread_peer_count",
            "depth_peer_count",
            "conflict_K_count",
            "local_known_spread_peer_count",
            "local_known_depth_peer_count",
        )
    }
    valid = {k: np.zeros(n, dtype=bool) for k in FEATURES}
    reason = {
        k: np.where(~pool_ok, "incompatible_or_missing_terms", "target_not_member_asof").astype(object)
        for k in FEATURES
    }
    strings = {
        k: np.full(n, "[]", dtype=object)
        for k in ("local_neighbor_ids_json", "spread_peer_ids_json", "depth_peer_ids_json")
    }
    cid = out["contract_id"].astype(str).to_numpy()
    keys = ["product_id", "trade_date", "asof_ns", "pool_id", "expiry_date", "option_type"]
    for _, positions in out.groupby(keys, sort=False, dropna=False).indices.items():
        idx = np.asarray(positions, dtype=int)
        local_member = member[idx]
        members = idx[local_member]
        if not len(members):
            continue
        quoted = members[sp_ok[members]]
        known_members = members[known[members]]
        known_quoted = known_members[sp_ok[known_members]]
        # Group support is only exposed for a target visible at this instant.
        counts["pool_member_count"][members] = len(members)
        counts["pool_quote_count"][members] = len(quoted)
        counts["pool_known_member_count"][members] = len(known_members)
        counts["pool_known_quote_count"][members] = len(known_quoted)
        counts["pool_proxy_member_count"][members] = len(members) - len(known_members)
        floats["chain_quote_coverage"][members] = len(quoted) / len(members)
        valid["chain_quote_coverage"][members] = True
        reason["chain_quote_coverage"][members] = "ok_observed_subset"
        if len(known_members):
            floats["chain_known_quote_coverage"][members] = len(known_quoted) / len(known_members)
        if len(quoted):
            mn, mx = int(np.min(source[quoted])), int(np.max(source[quoted]))
            nanos["pool_quote_source_min_ns"][members] = mn
            nanos["pool_quote_source_max_ns"][members] = mx
            floats["pool_quote_time_span_seconds"][members] = (mx - mn) / NS
            floats["pool_quote_max_age_seconds"][members] = np.max(ages[quoted])
        ks = kval[members]
        # Repeated strike identities are excluded from peer contributions, not
        # from membership/coverage. Never choose the best quote ex post.
        _, inv, freq = np.unique(ks, return_inverse=True, return_counts=True)
        duplicate_k = freq[inv] > 1
        distance = np.abs(np.log(ks[None, :] / ks[:, None]))
        neighbors = (distance <= radius) & ~np.eye(len(members), dtype=bool)
        for j, target in enumerate(members):
            local = neighbors[j]
            counts["local_neighborhood_count"][target] = int(local.sum())
            counts["conflict_K_count"][target] = len(np.unique(ks[local & duplicate_k]))
            strings["local_neighbor_ids_json"][target] = json.dumps(
                sorted(cid[members[local]].tolist()), separators=(",", ":")
            )
            usable = local & ~duplicate_k
            sp = members[usable & sp_ok[members]]
            same_units = (qkey[members] == qkey[target]) & (qkey[target] != "")
            dp = members[usable & dp_ok[members] & same_units]
            counts["spread_peer_count"][target] = len(sp)
            counts["depth_peer_count"][target] = len(dp)
            strings["spread_peer_ids_json"][target] = json.dumps(
                sorted(cid[sp].tolist()), separators=(",", ":")
            )
            strings["depth_peer_ids_json"][target] = json.dumps(
                sorted(cid[dp].tolist()), separators=(",", ":")
            )
            if not sp_ok[target]:
                reason["local_spread_rank"][target] = "target_relative_spread_unavailable"
            elif len(sp) < 3:
                reason["local_spread_rank"][target] = "fewer_than_three_distinct_valid_peer_strikes"
            else:
                delta = spread[sp] - spread[target]
                floats["local_spread_rank"][target] = float(
                    ((delta < -1e-12).sum() + 0.5 * (np.abs(delta) <= 1e-12).sum()) / len(sp)
                )
                valid["local_spread_rank"][target] = True
                reason["local_spread_rank"][target] = "ok"
            if not qkey[target]:
                reason["peer_depth_median"][target] = "target_quantity_scale_unavailable"
            elif len(dp) < 3:
                reason["peer_depth_median"][target] = "fewer_than_three_distinct_valid_peer_strikes"
            else:
                floats["peer_depth_median"][target] = float(np.median(depth[dp]))
                valid["peer_depth_median"][target] = True
                reason["peer_depth_median"][target] = "ok"
            # Pure known-member diagnostic, separate from three main candidates.
            ksp, kdp = sp[known[sp]], dp[known[dp]]
            counts["local_known_spread_peer_count"][target] = len(ksp)
            counts["local_known_depth_peer_count"][target] = len(kdp)
            if known[target] and sp_ok[target] and len(ksp) >= 3:
                delta = spread[ksp] - spread[target]
                floats["local_known_spread_rank"][target] = float(
                    ((delta < -1e-12).sum() + 0.5 * (np.abs(delta) <= 1e-12).sum()) / len(ksp)
                )
            if known[target] and len(kdp) >= 3:
                floats["local_known_peer_depth_median"][target] = float(np.median(depth[kdp]))
    additions = {
        **floats,
        **counts,
        **strings,
        **{k: pd.array(v, dtype="Int64") for k, v in nanos.items()},
    }
    additions.update({f + "_valid": v for f, v in valid.items()})
    additions.update({f + "_reason": v for f, v in reason.items()})
    additions.update(
        c5_age_limit_seconds=age_limit_seconds,
        c5_local_radius=radius,
        c5_policy_version=VERSION,
        c5_target_member=member,
        c5_target_spread_valid=sp_ok,
        c5_target_depth_valid=dp_ok,
    )
    # Avoid pandas fragmentation; retaining source columns enables reconstruction.
    added = pd.DataFrame(additions, index=out.index)
    return pd.concat([out.drop(columns=out.columns.intersection(added.columns)), added], axis=1)
