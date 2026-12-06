"""HD-IV-A5-v1 production numerics. No missing-rate or missing-risk fallback.

All prices and Greeks are per quoted unit. Vega is per 1.00 absolute volatility;
contract multipliers and signed quantities enter only in aggregate_risk.
The stable Black implementation uses log-normal tails and OTM parity reduction.
"""

from __future__ import annotations
import math
import sys
from decimal import Decimal, localcontext
from collections import defaultdict

from scipy.optimize import brentq
from scipy.special import log_ndtr, ndtr

IMPLEMENTATION_VERSION = "HD-Black-logtail-OTM-Brent-v1"
EPS = sys.float_info.epsilon


def _number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _side(side):
    s = str(side).lower()
    if s not in ("call", "put"):
        raise ValueError("side must be call or put")
    return s


def _otm_normalized(x, s):
    """Undiscounted OTM price divided by sqrt(F*K), x=abs(log(F/K))."""
    if s <= 0:
        return 0.0
    if x == 0:
        return math.erf(s / math.sqrt(8.0))
    a = -x / s + s / 2
    b = -x / s - s / 2
    la = -x / 2 + float(log_ndtr(a))
    lb = x / 2 + float(log_ndtr(b))
    # exp(la)-exp(lb) avoids catastrophic direct subtraction in the tails.
    if la == -math.inf:
        return 0.0
    gap = lb - la
    if gap >= 0:
        # For an underflowed tail both logarithms can round identically.
        if la < math.log(sys.float_info.min):
            return 0.0
        raise ArithmeticError("stable Black tail difference lost sign")
    return math.exp(la) * (-math.expm1(gap))


def black_price(F, K, D, tau, sigma, side="call"):
    side = _side(side)
    if not all(_number(v) for v in (F, K, D, tau, sigma)):
        raise ValueError("pricing inputs must be finite")
    if min(F, K, D) <= 0 or tau < 0 or sigma < 0:
        raise ValueError("positive F/K/D and nonnegative tau/sigma required")
    intrinsic = max(F - K, 0.0) if side == "call" else max(K - F, 0.0)
    if tau == 0 or sigma == 0:
        return D * intrinsic
    x = abs(math.log(F) - math.log(K))
    otm = math.sqrt(F) * math.sqrt(K) * _otm_normalized(x, sigma * math.sqrt(tau))
    return D * math.fsum((intrinsic, otm))


def greeks(F, K, D, tau, sigma, side="call"):
    """Analytic PV sensitivities in F coordinates; missing inputs remain null."""
    out = {"status": "invalid_greek_inputs", "delta_f": None, "gamma_f": None, "vega_raw": None}
    try:
        side = _side(side)
        if not all(_number(v) and v > 0 for v in (F, K, D, tau, sigma)):
            return out
        s = sigma * math.sqrt(tau)
        d1 = (math.log(F) - math.log(K)) / s + s / 2
        pdf = math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi)
        delta = D * (float(ndtr(d1)) if side == "call" else -float(ndtr(-d1)))
        gamma = D * pdf / (F * s)
        vega = D * F * pdf * math.sqrt(tau)
        if not all(math.isfinite(v) for v in (delta, gamma, vega)):
            return {**out, "status": "nonfinite_greeks"}
        return {"status": "ok", "delta_f": delta, "gamma_f": gamma, "vega_raw": vega}
    except (ValueError, ArithmeticError, OverflowError):
        return out


def solve_iv(
    price,
    F,
    K,
    D,
    tau,
    tick,
    side="call",
    *,
    max_iterations=100,
    max_s_guard=24.0,
    xtol_s=1e-12,
    rtol_s=1e-10,
):
    """Return independent status for ONE price; never clamp or invent D.

    Normal success is status=ok. At/near bounds sigma remains null; this is
    not an economically meaningful zero-IV fill. Testing may inject tighter
    max_iterations/max_s_guard, while the production defaults are frozen.
    """
    out = {
        "status": "missing_input",
        "sigma": None,
        "s": None,
        "repriced": None,
        "price_residual": None,
        "time_value_residual": None,
        "iterations": 0,
        "lower": None,
        "upper": None,
        "floating_floor": None,
        "price_tolerance": None,
        "time_value_ticks": None,
        "upper_gap_ticks": None,
        "boundary_float_ambiguous": False,
    }
    names = dict(price=price, F=F, K=K, D=D, tau=tau, tick=tick)
    missing = [k for k, v in names.items() if v is None]
    if missing:
        return {**out, "missing_fields": missing}
    if not all(_number(v) for v in names.values()):
        return {**out, "status": "nonfinite_input"}
    if min(F, K, D, tick) <= 0 or tau < 0:
        return {**out, "status": "invalid_input"}
    if tau == 0:
        return {**out, "status": "expired"}
    try:
        side = _side(side)
    except ValueError:
        return {**out, "status": "invalid_side"}
    L = D * (max(F - K, 0) if side == "call" else max(K - F, 0))
    U = D * (F if side == "call" else K)
    if not all(math.isfinite(v) for v in (L, U)):
        return {**out, "status": "model_scale_overflow"}
    floor = 64 * EPS * max(abs(price), abs(L), abs(U), tick)
    out.update(
        lower=L,
        upper=U,
        floating_floor=floor,
        price_tolerance=max(0.001 * tick, floor),
        time_value_ticks=(price - L) / tick,
        upper_gap_ticks=(U - price) / tick,
        boundary_float_ambiguous=min(abs(price - L), abs(U - price)) <= floor,
    )
    if price < L:
        return {**out, "status": "below_model_lower_bound"}
    if price > U:
        return {**out, "status": "above_model_upper_bound"}
    if price == L:
        return {**out, "status": "lower_boundary_degenerate"}
    if price == U:
        return {**out, "status": "upper_boundary_no_finite_root"}
    if out["boundary_float_ambiguous"]:
        return {**out, "status": "floating_boundary_ambiguous"}
    # Compute time value against mathematical intrinsic using EXACT stored
    # floating inputs, not cancellation of two already rounded PV prices.
    with localcontext() as ctx:
        ctx.prec = 80
        f, k, d, p = (Decimal.from_float(float(v)) for v in (F, K, D, price))
        intr = max(f - k, Decimal(0)) if side == "call" else max(k - f, Decimal(0))
        target = float((p / d - intr) / (f * k).sqrt())
    if target <= 0 or not math.isfinite(target):
        return {**out, "status": "floating_boundary_ambiguous"}
    x = abs(math.log(F) - math.log(K))

    def objective(s):
        return _otm_normalized(x, s) - target

    upper_s = min(0.5, max_s_guard)
    try:
        while objective(upper_s) < 0 and upper_s < max_s_guard:
            upper_s = min(max_s_guard, 2 * upper_s)
        if objective(upper_s) < 0:
            return {**out, "status": "search_guard_reached", "bracket_upper_s": upper_s}
        root, res = brentq(
            objective,
            0,
            upper_s,
            xtol=xtol_s,
            rtol=rtol_s,
            maxiter=max_iterations,
            full_output=True,
            disp=False,
        )
        out["iterations"] = res.iterations
        if not res.converged:
            return {**out, "status": "solver_iteration_limit"}
        sigma = root / math.sqrt(tau)
        pnew = black_price(F, K, D, tau, sigma, side)
        residual = pnew - price
        tv_residual = objective(root) * D * math.sqrt(F) * math.sqrt(K)
        out.update(
            s=root,
            sigma=sigma,
            repriced=pnew,
            price_residual=residual,
            time_value_residual=tv_residual,
            bracket_upper_s=upper_s,
        )
        if not all(math.isfinite(v) for v in (root, sigma, pnew, residual, tv_residual)):
            return {**out, "status": "nonfinite_solution", "sigma": None, "s": None}
        if max(abs(residual), abs(tv_residual)) > out["price_tolerance"]:
            return {**out, "status": "repricing_failed", "sigma": None, "s": None}
        return {**out, "status": "ok"}
    except (ValueError, ArithmeticError, OverflowError) as exc:
        return {**out, "status": "solver_error", "error": str(exc)}


def solve_quote(bid, ask, F, K, D, tau, tick, side="call"):
    """bid/mid/ask independently solved with identical pricing inputs.

    Quote availability/age belongs to the caller. A missing side does not
    create a midpoint and does not discard the opposite valid-side result.
    """
    mid = (bid + ask) / 2 if all(_number(v) for v in (bid, ask)) and 0 < bid <= ask else None
    results = {
        name: solve_iv(p, F, K, D, tau, tick, side)
        for name, p in (("bid", bid), ("mid", mid), ("ask", ask))
    }
    mid_result = results["mid"]
    g = greeks(F, K, D, tau, mid_result["sigma"], side)
    diag = {
        "conditional_on_F_D": True,
        "mid_minus_half_tick": None,
        "mid_plus_half_tick": None,
        "one_tick_over_vega": None,
        "bid_ask_iv_range": None,
    }
    if mid is not None and _number(tick) and tick > 0:
        diag["mid_minus_half_tick"] = solve_iv(mid - tick / 2, F, K, D, tau, tick, side)
        diag["mid_plus_half_tick"] = solve_iv(mid + tick / 2, F, K, D, tau, tick, side)
    if g["vega_raw"] is not None and g["vega_raw"] > 0:
        diag["one_tick_over_vega"] = tick / g["vega_raw"]
    if results["bid"]["status"] == results["ask"]["status"] == "ok":
        diag["bid_ask_iv_range"] = [results["bid"]["sigma"], results["ask"]["sigma"]]
    return {
        "prices": {"bid": bid, "mid": mid, "ask": ask},
        "iv": results,
        "greeks": g,
        "diagnostics": diag,
    }


def aggregate_risk(legs, E0):
    """Aggregate signed q*M risk by product and compatible pool.

    Leg keys: contract_id, product_id, pool_id, quantity, multiplier, F,
    delta_f, gamma_f, vega_raw; optional missing_reasons mapping.
    A canonical ID means same actual contract and term version. Incompatible
    repeated inputs are rejected instead of silently netted.
    """
    if not _number(E0) or E0 <= 0:
        raise ValueError("E0 must be finite and positive")
    by_id = defaultdict(list)
    for leg in legs:
        if not _number(leg.get("quantity")):
            raise ValueError("finite signed quantity required")
        by_id[str(leg["contract_id"])].append(dict(leg))
    net_legs, zero_ids = [], []
    for cid, items in by_id.items():
        q = math.fsum(x["quantity"] for x in items)
        identity_keys = ("product_id", "pool_id", "multiplier")
        if any(any(x.get(k) != items[0].get(k) for k in identity_keys) for x in items[1:]):
            raise ValueError("incompatible canonical contract identity: " + cid)
        if q == 0:
            zero_ids.append(cid)
            continue
        if any(
            any(x.get(k) != items[0].get(k) for k in ("F", "delta_f", "gamma_f", "vega_raw"))
            for x in items[1:]
        ):
            raise ValueError("inconsistent snapshot for canonical contract: " + cid)
        row = {**items[0], "quantity": q}
        if not _number(row.get("multiplier")) or row["multiplier"] <= 0:
            raise ValueError("positive historical multiplier required")
        net_legs.append(row)

    def summarize(rows):
        result = {}
        for label, key, power, scale in (
            ("delta", "delta_f", 1, 0.01),
            ("gamma", "gamma_f", 2, 0.5 * 0.01**2),
            ("vega", "vega_raw", 0, 0.01),
        ):
            contributions = []
            missing = []
            for r in rows:
                g = r.get(key)
                f = r.get("F")
                if not _number(g) or (power and (not _number(f) or f <= 0)):
                    missing.append(
                        {
                            "contract_id": r["contract_id"],
                            "quantity": r["quantity"],
                            "reason": r.get("missing_reasons", {}).get(
                                key, "missing_or_invalid_greek_input"
                            ),
                        }
                    )
                else:
                    contributions.append(
                        r["quantity"] * r["multiplier"] * (f**power if power else 1) * g * scale
                    )
            partial = math.fsum(contributions)
            complete = None if missing else partial
            result[label] = {
                "complete_cny": complete,
                "known_partial_cny": partial,
                "complete_over_E0": None if complete is None else complete / E0,
                "known_partial_over_E0": partial / E0,
                "missing": missing,
                "gross_abs_contributions_cny": math.fsum(abs(v) for v in contributions),
                "structural_zero": len(rows) == 0,
            }
        return result

    products = sorted(set(str(r["product_id"]) for r in net_legs))
    pools = sorted(set((str(r["product_id"]), str(r["pool_id"])) for r in net_legs))
    return {
        "E0": E0,
        "net_legs": net_legs,
        "structural_net_zero_contract_ids": zero_ids,
        "product_totals": {
            p: summarize([r for r in net_legs if str(r["product_id"]) == p]) for p in products
        },
        "pool_totals": {
            p
            + "|"
            + pool: summarize(
                [r for r in net_legs if (str(r["product_id"]), str(r["pool_id"])) == (p, pool)]
            )
            for p, pool in pools
        },
        "empty_account_summary": summarize([]) if not net_legs else None,
    }
