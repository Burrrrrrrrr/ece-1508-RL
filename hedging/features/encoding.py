"""C6 fixed, stateless micro encodings; model copies never replace raw facts.

The caller joins exact request identities. C3 columns have the ``c3_`` prefix,
the selected 60-second OFI edge policy retains ``ofi_60_`` names, and the C5
age300/radius010 comparison supplies the local C5 fields. No fitting occurs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

VERSION = "HD-C6-MICRO-v1"
NS = 1_000_000_000
PROFILES = ("M0", "M1", "M2", "M3")
PROFILE_WIDTHS = {"M0": 12, "M1": 24, "M2": 38, "M3": 46}


@dataclass(frozen=True)
class FieldRule:
    name: str
    source: str
    profile: str
    role: str
    unit: str
    transform: str
    scale: float
    domain: str
    mask_rule: str
    dependencies: tuple[str, ...]


def rule(name, source, profile, role, unit, transform, scale, domain, mask_rule, *deps):
    return FieldRule(
        name,
        source,
        profile,
        role,
        unit,
        transform,
        scale,
        domain,
        mask_rule,
        tuple(dict.fromkeys((source,) + deps)),
    )


CURRENT_TIME = ("asof_ns", "source_time_ns", "selection_cutoff_ns", "segment_id", "age_seconds")
C3_TIME = (
    "c3_history_target_ns",
    "c3_history_segment_id",
    "c3_current_source_time_ns",
    "c3_history_source_time_ns",
    "c3_current_source_key",
    "c3_history_source_key",
)
OFI_TIME = (
    "ofi_input_count_known",
    "ofi_60_window_left_ns",
    "ofi_60_window_right_ns",
    "ofi_60_eligible_edges",
    "ofi_60_first_source_time_ns",
    "ofi_60_last_source_time_ns",
)
C5_MEMBER = (
    "c5_target_member",
    "pool_members_enumerable",
    "compatibility_valid",
    "is_observed_member",
    "pool_id",
    "option_type",
    "expiry_date",
    "K",
    "c5_age_limit_seconds",
    "c5_local_radius",
)

RULES = (
    rule(
        "relative_spread",
        "relative_spread",
        "M0",
        "economic",
        "fraction",
        "log1p",
        0.01,
        "nonnegative",
        "source_mask_and_current300",
        "relative_spread_valid_300",
        *CURRENT_TIME,
    ),
    rule(
        "spread_ticks",
        "spread_ticks",
        "M0",
        "economic",
        "tick",
        "log1p",
        1.0,
        "nonnegative",
        "source_mask_and_current300",
        "spread_ticks_valid_300",
        *CURRENT_TIME,
    ),
    rule(
        "bid_size1",
        "bid_size1",
        "M0",
        "economic",
        "vendor_display_unit",
        "log1p",
        1.0,
        "positive",
        "raw_quantity_no_conflict_and_current300_independent_of_price",
        "bid_size1_conflict",
        *CURRENT_TIME,
    ),
    rule(
        "ask_size1",
        "ask_size1",
        "M0",
        "economic",
        "vendor_display_unit",
        "log1p",
        1.0,
        "positive",
        "raw_quantity_no_conflict_and_current300_independent_of_price",
        "ask_size1_conflict",
        *CURRENT_TIME,
    ),
    rule(
        "age_seconds",
        "age_seconds",
        "M0",
        "economic",
        "second",
        "log1p",
        60.0,
        "nonnegative",
        "trusted_same_segment_source_no_age_cap",
        *CURRENT_TIME,
    ),
    rule(
        "volume_increment_5m",
        "c3_volume_increment",
        "M1",
        "economic",
        "vendor_counter_unit",
        "log1p",
        1.0,
        "nonnegative",
        "c3_volume_valid",
        "c3_volume_valid",
        "c3_window_minutes",
    ),
    rule(
        "delta_spread_ticks_5m",
        "c3_delta_spread_ticks",
        "M1",
        "economic",
        "tick",
        "asinh",
        1.0,
        "finite",
        "source_independent_mask",
        "c3_delta_spread_ticks_valid",
        "c3_window_minutes",
    ),
    rule(
        "delta_depth_5m",
        "c3_delta_depth",
        "M1",
        "economic",
        "vendor_display_unit",
        "asinh",
        1.0,
        "finite",
        "source_independent_mask",
        "c3_delta_depth_valid",
        "c3_window_minutes",
    ),
    rule(
        "delta_imbalance_5m",
        "c3_delta_imbalance",
        "M1",
        "economic",
        "fraction_change",
        "linear",
        2.0,
        "minus2_to_2",
        "source_independent_mask",
        "c3_delta_imbalance_valid",
        "c3_window_minutes",
    ),
    rule(
        "cross_session_5m",
        "c3_cross_session",
        "M1",
        "support",
        "boolean",
        "linear",
        1.0,
        "boolean",
        "historical_target_and_sessions_known",
        "c3_history_target_ns",
        "c3_history_segment_id",
        "c3_window_minutes",
        "asof_ns",
        "segment_id",
    ),
    rule(
        "actual_interval_seconds_5m",
        "c3_actual_interval_seconds",
        "M1",
        "support",
        "second",
        "log1p",
        300.0,
        "positive",
        "trusted_distinct_forward_source_endpoints",
        *C3_TIME,
        "c3_window_minutes",
        "asof_ns",
        "segment_id",
    ),
    rule(
        "net_ofi_5m",
        "ofi_60_net_ofi",
        "M2",
        "economic",
        "vendor_display_unit",
        "asinh",
        1.0,
        "finite",
        "original_proxy_usable_and_observed_window",
        "ofi_60_proxy_usable",
        "ofi_60_full_window_elapsed",
        "ofi_60_support_fraction",
        "ofi_60_support_seconds",
        "ofi_60_tail_age_seconds",
        *OFI_TIME,
        "asof_ns",
        "segment_id",
    ),
    rule(
        "spread_excess_ratio",
        "spread_excess_ratio",
        "M2",
        "economic",
        "fraction",
        "log1p",
        1.0,
        "nonnegative",
        "independent_c4_mask_and_current60",
        "spread_excess_ratio_valid",
        *CURRENT_TIME,
    ),
    rule(
        "depth_shortfall_ratio",
        "depth_shortfall_ratio",
        "M2",
        "economic",
        "fraction",
        "linear",
        1.0,
        "zero_to_1",
        "independent_c4_mask_and_current60",
        "depth_shortfall_ratio_valid",
        *CURRENT_TIME,
    ),
    rule(
        "spread_pullback_ticks",
        "spread_pullback_ticks",
        "M2",
        "economic",
        "tick",
        "log1p",
        1.0,
        "nonnegative",
        "independent_c4_mask_and_current60",
        "spread_pullback_ticks_valid",
        *CURRENT_TIME,
    ),
    rule(
        "depth_rebound_units",
        "depth_rebound_units",
        "M2",
        "economic",
        "vendor_display_unit",
        "log1p",
        1.0,
        "nonnegative",
        "independent_c4_mask_and_current60",
        "depth_rebound_units_valid",
        *CURRENT_TIME,
    ),
    rule(
        "ofi_support_fraction_5m",
        "ofi_60_support_fraction",
        "M2",
        "support",
        "fraction",
        "linear",
        1.0,
        "zero_to_1",
        "window_input_known_independent_of_proxy_usable",
        "ofi_60_support_seconds",
        *OFI_TIME,
        "asof_ns",
        "segment_id",
    ),
    rule(
        "ofi_tail_age_seconds_5m",
        "ofi_60_tail_age_seconds",
        "M2",
        "support",
        "second",
        "log1p",
        60.0,
        "nonnegative",
        "known_last_eligible_edge_no_age_cap",
        *OFI_TIME,
        "asof_ns",
        "segment_id",
    ),
    rule(
        "local_spread_rank",
        "local_spread_rank",
        "M3",
        "economic",
        "fraction",
        "linear",
        1.0,
        "zero_to_1",
        "c5_rank_mask_current300_member",
        "local_spread_rank_valid",
        *C5_MEMBER,
        *CURRENT_TIME,
    ),
    rule(
        "peer_depth_median",
        "peer_depth_median",
        "M3",
        "economic",
        "vendor_display_unit",
        "log1p",
        1.0,
        "positive",
        "c5_depth_mask_member_known_quantity_scale",
        "peer_depth_median_valid",
        "quantity_scale_key",
        *C5_MEMBER,
    ),
    rule(
        "spread_peer_count",
        "spread_peer_count",
        "M3",
        "support",
        "distinct_peer_strikes",
        "log1p",
        1.0,
        "nonnegative_integer",
        "enumerable_member_neighborhood_not_rank_mask",
        *C5_MEMBER,
    ),
    rule(
        "depth_peer_count",
        "depth_peer_count",
        "M3",
        "support",
        "distinct_peer_strikes",
        "log1p",
        1.0,
        "nonnegative_integer",
        "enumerable_member_neighborhood_and_quantity_scale",
        "quantity_scale_key",
        *C5_MEMBER,
    ),
)


def _profile(profile):
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; expected {PROFILES}")
    return PROFILES.index(profile)


def field_rules(profile="M3"):
    level = _profile(profile)
    selected = []
    for r in RULES:
        if PROFILES.index(r.profile) > level:
            continue
        extra = ()
        if r.profile == "M1" and r.role == "economic":
            extra = C3_TIME + ("c3_actual_interval_seconds", "asof_ns", "segment_id")
            if r.name == "volume_increment_5m":
                extra += ("c3_current_input_count_known",)
        if r.profile == "M3":
            extra += ("asof_ns", "segment_id")
        selected.append(replace(r, dependencies=tuple(dict.fromkeys(r.dependencies + extra))))
    return tuple(selected)


def source_columns(profile="M3"):
    """All caller columns consumed by this profile; absent inputs remain masked."""
    deps = [d for r in field_rules(profile) for d in r.dependencies]
    deps += ["bid_price_valid", "ask_price_valid", "bid_price1", "ask_price1"]
    if _profile(profile) >= 1:
        deps += list(C3_TIME) + ["c3_current_input_count_known"]
    return tuple(dict.fromkeys(deps))


def schema(profile="M3"):
    rules = field_rules(profile)
    fields = []
    for r in rules:
        entry = asdict(r)
        entry.update(
            value_column=r.name, mask_column=r.name + "_valid", statistical_unit="contract_asof"
        )
        fields.append(entry)
    return {
        "version": VERSION,
        "profile": profile,
        "width": PROFILE_WIDTHS[profile],
        "fields": fields,
        "columns": column_names(profile),
        "tensor_columns": column_names(profile),
        "side_price_bits": ["bid_price_valid", "ask_price_valid"],
        "fitted": False,
        "clipping": False,
        "placeholder": 0.0,
        "dtype": "float32",
        "nan_and_invalid_retained_in_raw_diagnostics": True,
        "c5_main": {"age_seconds": 300, "radius": 0.10},
        "not_included": ["account", "identity", "clock", "action_permission", "row_present"],
    }


def column_names(profile="M3"):
    names = []
    for i, r in enumerate(field_rules(profile)):
        names += [r.name, r.name + "_valid"]
        if i == 4:
            names += ["bid_price_valid", "ask_price_valid"]
    return tuple(names)


def _series(frame, name):
    return frame[name] if name in frame else pd.Series(pd.NA, index=frame.index)


def _number(frame, name):
    return pd.to_numeric(_series(frame, name), errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )


def _bool(frame, name):
    # Do not interpret strings such as "False" as True.
    return _series(frame, name).eq(True).fillna(False).to_numpy(dtype=bool)


def _text(frame, name):
    return _series(frame, name).fillna("").astype(str).to_numpy()


def _ns(frame, name):
    s = _series(frame, name)
    if pd.api.types.is_float_dtype(s.dtype) and s.notna().any():
        raise ValueError(
            f"{name}: nonmissing nanoseconds must remain integer; float precision is unsafe"
        )
    valid = s.notna().to_numpy(dtype=bool)
    if isinstance(s.dtype, pd.ArrowDtype) and pa.types.is_integer(s.dtype.pyarrow_dtype):
        # pandas 3 nullable Arrow -> pandas Int64 conversion can pass through
        # float64 for a sliced/null array, silently rounding 128 ns. Stay in
        # Arrow integer buffers through null filling and numpy conversion.
        arrow = s.array.__arrow_array__()
        filled = pc.fill_null(arrow, 0)
        if filled.type != pa.int64():
            filled = pc.cast(filled, pa.int64(), safe=True)
        values = filled.to_numpy(zero_copy_only=False)
        return values, valid
    if pd.api.types.is_integer_dtype(s.dtype):
        return s.to_numpy(dtype=np.int64, na_value=0), valid
    # Missing object columns and explicit Python integers are handled without
    # pd.to_numeric, astype('Int64'), or any intermediate floating array.
    values = np.zeros(len(s), dtype=np.int64)
    for i, value in enumerate(s.to_numpy(dtype=object)):
        if not valid[i]:
            continue
        if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
            exact = int(value)
        elif isinstance(value, str) and value.strip().lstrip("+-").isdigit():
            exact = int(value)
        else:
            raise ValueError(f"{name}: expected exact integer nanoseconds, got {type(value).__name__}")
        if not np.iinfo(np.int64).min <= exact <= np.iinfo(np.int64).max:
            raise ValueError(f"{name}: nanoseconds exceed signed int64")
        values[i] = exact
    return values, valid


def _bounds(segment):
    s = pd.Series(segment, dtype="string")
    dates = pd.to_datetime(s.str.slice(0, 10), format="%Y-%m-%d", errors="coerce")
    base = dates.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    am = s.str.endswith("-AM").fillna(False).to_numpy(dtype=bool)
    pm = s.str.endswith("-PM").fillna(False).to_numpy(dtype=bool)
    good = dates.notna().to_numpy() & (am | pm)
    base = np.where(good, base, 0)
    start = base + np.where(pm, 13 * 3600, 9 * 3600 + 30 * 60) * NS
    end = base + np.where(pm, 15 * 3600, 11 * 3600 + 30 * 60) * NS
    return start, end, good


def _context(frame, profile):
    at, at_ok = _ns(frame, "asof_ns")
    src, src_ok = _ns(frame, "source_time_ns")
    cut, cut_ok = _ns(frame, "selection_cutoff_ns")
    seg = _text(frame, "segment_id")
    start, end, seg_ok = _bounds(seg)
    query_ok = at_ok & seg_ok & (at >= start) & (at <= end + NS)
    age = _number(frame, "age_seconds")
    actual_age = (at - np.where(src_ok, src, at)) / NS
    time = (
        query_ok
        & src_ok
        & cut_ok
        & (src >= start)
        & (src <= end)
        & (src <= cut)
        & (cut <= np.minimum(at, end))
        & (actual_age >= 0)
        & np.isfinite(age)
        & (age >= 0)
        & np.isclose(age, actual_age, rtol=0, atol=1e-9)
    )
    cur300 = time & (actual_age <= 300)
    cur60 = time & (actual_age <= 60)
    price_bits = {}
    for side in ("bid", "ask"):
        price = _number(frame, side + "_price1")
        price_bits[side] = (
            _bool(frame, side + "_price_valid") & cur300 & np.isfinite(price) & (price > 0)
        )
    context = {
        "time": time,
        "current300": cur300,
        "current60": cur60,
        "query_ok": query_ok,
        "price_bits": price_bits,
    }
    if _profile(profile) >= 1:
        windows = _number(frame, "c3_window_minutes")
        if np.any(np.isfinite(windows) & (windows != 5)):
            raise ValueError("C6 consumes only the already registered five-minute C3 window")
        window_ok = windows == 5
        ht, ht_ok = _ns(frame, "c3_history_target_ns")
        hs = _text(frame, "c3_history_segment_id")
        hstart, hend, hseg_ok = _bounds(hs)
        hist_known = query_ok & window_ok & ht_ok & hseg_ok & (ht >= hstart) & (ht <= hend) & (ht <= at)
        cross = _number(frame, "c3_cross_session")
        cross_known = hist_known & (cross == (hs != seg).astype(float))
        cs, cs_ok = _ns(frame, "c3_current_source_time_ns")
        ps, ps_ok = _ns(frame, "c3_history_source_time_ns")
        ck = _text(frame, "c3_current_source_key")
        pk = _text(frame, "c3_history_source_key")
        interval = _number(frame, "c3_actual_interval_seconds")
        expected_interval = (cs - ps) / NS
        interval_known = (
            hist_known
            & cs_ok
            & ps_ok
            & (ck != "")
            & (pk != "")
            & (ck != pk)
            & (cs >= start)
            & (cs <= np.minimum(at, end))
            & (ps >= hstart)
            & (ps <= ht)
            & (cs > ps)
            & np.isfinite(interval)
            & np.isclose(interval, expected_interval, rtol=0, atol=1e-9)
        )
        endpoint_fresh = interval_known & ((at - cs) <= 60 * NS) & ((ht - ps) <= 60 * NS)
        context.update(
            window_ok=window_ok,
            cross_known=cross_known,
            interval_known=interval_known,
            endpoint_fresh=endpoint_fresh,
        )
    if _profile(profile) >= 2:
        left, left_ok = _ns(frame, "ofi_60_window_left_ns")
        right, right_ok = _ns(frame, "ofi_60_window_right_ns")
        edges = _number(frame, "ofi_60_eligible_edges")
        known_window = (
            query_ok
            & _bool(frame, "ofi_input_count_known")
            & left_ok
            & right_ok
            & (right >= start)
            & (right <= np.minimum(at, end))
            & (right - left == 300 * NS)
            & np.isfinite(edges)
            & (edges >= 0)
            & (edges == np.floor(edges))
        )
        fraction = _number(frame, "ofi_60_support_fraction")
        seconds = _number(frame, "ofi_60_support_seconds")
        support_known = (
            known_window
            & np.isfinite(seconds)
            & (seconds >= 0)
            & (seconds <= 300)
            & np.isclose(fraction, seconds / 300, rtol=0, atol=1e-12)
        )
        first, first_ok = _ns(frame, "ofi_60_first_source_time_ns")
        last, last_ok = _ns(frame, "ofi_60_last_source_time_ns")
        tail = _number(frame, "ofi_60_tail_age_seconds")
        tail_known = (
            known_window
            & (edges > 0)
            & first_ok
            & last_ok
            & (first >= np.maximum(left, start))
            & (last > first)
            & (last <= right)
            & np.isfinite(tail)
            & (tail >= 0)
            & np.isclose(tail, (right - last) / NS, rtol=0, atol=1e-9)
        )
        formal_ofi = (
            _bool(frame, "ofi_60_proxy_usable")
            & known_window
            & support_known
            & tail_known
            & _bool(frame, "ofi_60_full_window_elapsed")
            & (right - start >= 300 * NS)
            & (fraction >= 0.8)
            & (tail <= 60)
        )
        context.update(
            ofi_support_known=support_known, ofi_tail_known=tail_known, formal_ofi=formal_ofi
        )
    if _profile(profile) >= 3:
        radius = _number(frame, "c5_local_radius")
        age_limit = _number(frame, "c5_age_limit_seconds")
        if np.any(np.isfinite(radius) & ~np.isclose(radius, 0.10, rtol=0, atol=1e-15)):
            raise ValueError(
                "C6 M3 requires the existing C5 age300/radius010 comparison as its new main input"
            )
        if np.any(np.isfinite(age_limit) & (age_limit != 300)):
            raise ValueError("C6 M3 requires the C5 age300 comparison")
        kval = _number(frame, "K")
        member = (
            query_ok
            & _bool(frame, "c5_target_member")
            & _bool(frame, "pool_members_enumerable")
            & _bool(frame, "compatibility_valid")
            & _bool(frame, "is_observed_member")
            & (_text(frame, "pool_id") != "")
            & (_text(frame, "expiry_date") != "")
            & np.isin(_text(frame, "option_type"), ["C", "P"])
            & np.isfinite(kval)
            & (kval > 0)
            & np.isclose(radius, 0.10, rtol=0, atol=1e-15)
            & (age_limit == 300)
        )
        units = _text(frame, "quantity_scale_key") != ""
        context.update(member=member, units=units)
    return context


def _mask(frame, r, c):
    name = r.name
    if r.profile == "M0":
        if name == "age_seconds":
            return c["time"]
        if name in ("bid_size1", "ask_size1"):
            no_conflict = (
                _series(frame, name + "_conflict").eq(False).fillna(False).to_numpy(dtype=bool)
            )
            return no_conflict & c["current300"]
        return _bool(frame, name + "_valid_300") & c["current300"]
    if r.profile == "M1":
        if name == "cross_session_5m":
            return c["cross_known"]
        if name == "actual_interval_seconds_5m":
            return c["interval_known"]
        key = "c3_volume_valid" if name == "volume_increment_5m" else r.source + "_valid"
        known = _bool(frame, "c3_current_input_count_known") if name == "volume_increment_5m" else True
        return _bool(frame, key) & c["window_ok"] & c["endpoint_fresh"] & known
    if r.profile == "M2":
        if name == "net_ofi_5m":
            return c["formal_ofi"]
        if name == "ofi_support_fraction_5m":
            return c["ofi_support_known"]
        if name == "ofi_tail_age_seconds_5m":
            return c["ofi_tail_known"]
        return _bool(frame, name + "_valid") & c["current60"]
    if name == "local_spread_rank":
        return _bool(frame, name + "_valid") & c["member"] & c["current300"]
    if name == "peer_depth_median":
        return _bool(frame, name + "_valid") & c["member"] & c["units"]
    return c["member"] & (c["units"] if name == "depth_peer_count" else True)


def _domain(x, domain):
    good = np.isfinite(x)
    if domain == "positive":
        good &= x > 0
    elif domain == "nonnegative":
        good &= x >= 0
    elif domain == "nonnegative_integer":
        good &= (x >= 0) & (x == np.floor(x))
    elif domain == "zero_to_1":
        good &= (x >= 0) & (x <= 1)
    elif domain == "minus2_to_2":
        good &= (x >= -2) & (x <= 2)
    elif domain == "boolean":
        good &= (x == 0) | (x == 1)
    elif domain != "finite":
        raise ValueError(f"unknown domain {domain}")
    return good


def fixed_transform(values, transform, scale=1.0):
    """Finite numeric input only; no fitted state or clipping, overflow-safe log."""
    x = np.asarray(values, dtype=np.float64)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("transform scale must be finite and positive")
    if not np.isfinite(x).all():
        raise ValueError("transform receives only valid finite values")
    if transform == "log1p":
        if np.any(x < 0):
            raise ValueError("log1p scale quantities must be nonnegative")
        large = x > np.finfo(np.float64).max * min(scale, 1.0)
        out = np.empty_like(x)
        out[~large] = np.log1p(x[~large] / scale)
        out[large] = np.log(x[large]) - np.log(scale) + np.log1p(scale / x[large])
        return out
    if transform == "asinh":
        # Current registered asinh scale is 1; guard other scales explicitly.
        scaled = x / scale
        if not np.isfinite(scaled).all():
            raise ValueError("asinh scaled input overflow")
        return np.arcsinh(scaled)
    if transform == "linear":
        out = x / scale
        if not np.isfinite(out).all():
            raise ValueError("linear scaled input overflow")
        return out
    raise ValueError(f"unknown transform {transform}")


def _pack(frame, rules, requested_masks, price_bits=None):
    n, p = len(frame), len(rules)
    raw = np.column_stack([_number(frame, r.source) for r in rules]) if p else np.empty((n, 0))
    requested = np.column_stack(requested_masks) if p else np.empty((n, 0), dtype=bool)
    valid = requested.copy()
    transformed = np.full((n, p), np.nan, dtype=np.float64)
    columns, pieces = [], []
    domain_rejections = {}
    for i, r in enumerate(rules):
        valid[:, i] &= _domain(raw[:, i], r.domain)
        domain_rejections[r.name] = int(np.sum(requested[:, i] & ~valid[:, i]))
        transformed[valid[:, i], i] = fixed_transform(raw[valid[:, i], i], r.transform, r.scale)
        encoded = np.zeros(n, dtype=np.float32)
        encoded[valid[:, i]] = transformed[valid[:, i], i].astype(np.float32)
        if not np.isfinite(encoded).all():
            raise ValueError(f"{r.name}: transformed float32 is not finite; no clipping permitted")
        columns += [r.name, r.name + "_valid"]
        pieces += [encoded, valid[:, i].astype(np.float32)]
        if price_bits is not None and i == 4:
            columns += ["bid_price_valid", "ask_price_valid"]
            pieces += [price_bits["bid"].astype(np.float32), price_bits["ask"].astype(np.float32)]
    tensor = np.column_stack(pieces) if pieces else np.empty((n, 0), dtype=np.float32)
    diagnostics = {
        "version": VERSION,
        "row_count": n,
        "field_names": tuple(r.name for r in rules),
        "raw_values": raw,
        "requested_valid_masks": requested,
        "valid_masks": valid,
        "transformed_values": transformed,
        "domain_rejections": domain_rejections,
        "valid_counts": {r.name: int(valid[:, i].sum()) for i, r in enumerate(rules)},
        "input_columns_missing": tuple(
            sorted(set(d for r in rules for d in r.dependencies) - set(frame.columns))
        ),
        "fitted": False,
        "clipping": False,
    }
    return tensor, tuple(columns), diagnostics


def encode_contract_frame(joined_dataframe, profile="M3"):
    """Encode exact-asof joined rows without mutations, sorting, dropping or fits.

    Missing source columns fail closed per field and are listed in diagnostics.
    Existing positive mask values cannot bypass numeric domains or current source
    timing. Identity joins and complete upstream causality remain caller duties.
    """
    rules = field_rules(profile)
    context = _context(joined_dataframe, profile)
    result = _pack(
        joined_dataframe,
        rules,
        [_mask(joined_dataframe, r, context) for r in rules],
        context["price_bits"],
    )
    if result[0].shape[1] != PROFILE_WIDTHS[profile]:
        raise AssertionError("registered profile width mismatch")
    result[2].update(
        profile=profile,
        price_valid_bits=context["price_bits"],
        side_price_valid=np.column_stack([context["price_bits"]["bid"], context["price_bits"]["ask"]]),
        input_columns_missing=tuple(
            sorted(set(source_columns(profile)) - set(joined_dataframe.columns))
        ),
    )
    return result


POOL_RULES = tuple(
    rule(
        prefix + name,
        prefix + name,
        "M3",
        role,
        unit,
        transform,
        1.0,
        domain,
        "explicit_causal_pool_aggregation_mask",
        prefix + name + "_valid",
    )
    for prefix in ("call_", "put_")
    for name, role, unit, transform, domain in (
        ("chain_quote_coverage", "economic", "fraction", "linear", "zero_to_1"),
        ("pool_member_count", "support", "observed_members", "log1p", "nonnegative_integer"),
    )
)


def pool_schema():
    names = tuple(c for r in POOL_RULES for c in (r.name, r.name + "_valid"))
    return {
        "version": VERSION,
        "width": 8,
        "statistical_unit": "economic_pool_asof",
        "fields": [asdict(r) for r in POOL_RULES],
        "columns": names,
        "tensor_columns": names,
        "row_present_separate": True,
        "fitted": False,
    }


def encode_pool_frame(wide_frame):
    """C/P coverage and independently enumerable counts: eight model positions.

    The caller creates only causal pool identities and supplies explicit masks.
    A known zero member count is allowed, but coverage then has no denominator.
    This function never invents missing pool/side rows or repeats pool weight.
    """
    masks = []
    for r in POOL_RULES:
        mask = _bool(wide_frame, r.name + "_valid")
        if r.name.endswith("chain_quote_coverage"):
            count_name = r.name.replace("chain_quote_coverage", "pool_member_count")
            count = _number(wide_frame, count_name)
            mask = (
                mask
                & _bool(wide_frame, count_name + "_valid")
                & np.isfinite(count)
                & (count > 0)
                & (count == np.floor(count))
            )
        masks.append(mask)
    return _pack(wide_frame, POOL_RULES, masks)
