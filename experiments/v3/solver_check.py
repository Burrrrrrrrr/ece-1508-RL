"""Out-of-loop Clarabel audit of the J planning objective and boxes."""

import itertools
import json
import numpy as np
import solver


FIELDS = (
    "groups",
    "spot",
    "gamma",
    "delta",
    "vega",
    "capital",
    "half",
    "margin",
    "mult",
    "fee",
    "tick",
    "depth",
)


def _export(s, q, u, count=16):
    # Store device output too, so a CPU-only reference can verify a GPU run.
    size = min(count, q.shape[0])
    sub = {k: s[k][:size] for k in FIELDS}
    q, u = q[:size], u[:size]
    p = solver.coefficients(sub, q, u)
    y = solver.continuous(p)
    z = solver.integer(p, y, q)
    value = solver.objective(p, y[:, None, :])[:, 0]
    return {
        k: a.detach().cpu().double().numpy()
        for k, a in dict(sub, q=q, u=u, y=y, z=z, value=value).items()
    }


def save(path, s, q, u):
    np.savez_compressed(path, **_export(s, q, u))


def _row(r, cp):
    # Independently form the cash/friction and shock coefficients from physical units.
    g = max(float(r["groups"]), 1.0)
    q, S, cap, mult = r["q"], r["spot"], r["capital"], r["mult"]
    lo = np.zeros(6)
    hi = np.full(6, g)
    for j in (0, 1):
        if q[j] > 0:
            cover = max(np.ceil(q[j] / 2), -q[j + 2])
            lo[j], hi[j] = cover, q[j]
            lo[j + 2] = -cover
        elif q[j] < 0:
            lo[j], hi[j] = q[j], -1.0
        else:
            hi[j], hi[j + 2], hi[j + 4] = 0.0, q[j + 2], q[j + 4]
    assert (lo <= q).all() and (q <= hi).all(), "invalid incoming inventory"
    z = r["u"].clip(-1, 1)
    intervention, weight, margin_weight = (z[3:] + 1) * [5, 2, 2]
    A = np.stack((r["delta"], r["gamma"] * S / 200, r["vega"] / S))
    Z = np.stack(
        [
            (r["delta"] * ds + 0.5 * r["gamma"] * ds**2 + r["vega"] * dv) / (0.03 * S)
            for ds, dv in itertools.product([-0.03 * S, 0.03 * S], [-0.04, 0.04])
        ]
    )
    rho = 1e-5 + 0.08 * intervention * (2 * np.sum(A * A) / 3 + weight * np.sum(Z * Z) / 2)
    depth = np.maximum(1.0, r["depth"])
    a = mult * r["half"] + r["fee"]
    h = (2 / 3) * r["tick"] * mult / np.sqrt(depth)
    y = cp.Variable(6)
    v = g * y
    tr = cp.abs(v - q)
    cost = a @ tr + h @ cp.power(cp.pos(tr - depth), 1.5)
    collateral = r["margin"] @ cp.pos(-v)
    mismatch = cp.sum_squares(A @ y - 2 * z[:3]) / 3
    downside = cp.sum_squares(cp.pos(-Z @ y)) / 4
    val = (
        intervention * (mismatch + weight * downside + margin_weight * collateral / (0.5 * cap))
        + cost / (0.001 * cap)
        + 0.5 * rho * cp.sum_squares(y - q / g)
    )
    ref = cp.Problem(cp.Minimize(val), [y >= lo / g, y <= hi / g])
    ref.solve(solver=cp.CLARABEL, tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9, max_iter=250)
    first_status = str(ref.status)
    if ref.status == "optimal_inaccurate":
        ref.solve(
            solver=cp.CLARABEL,
            tol_gap_abs=1e-8,
            tol_gap_rel=1e-8,
            tol_feas=1e-9,
            max_iter=300,
            warm_start=False,
        )
    if ref.status not in ("optimal", "optimal_inaccurate"):
        raise ArithmeticError(ref.status)

    def evaluate(x):
        t = np.abs(x - q)
        f = t @ a + np.maximum(t - depth, 0) ** 1.5 @ h
        m = np.maximum(-x, 0) @ r["margin"]
        risk = np.mean(((x / g) @ A.T - 2 * z[:3]) ** 2, axis=-1)
        stress = np.mean(np.minimum((x / g) @ Z.T, 0) ** 2, axis=-1)
        return (
            intervention * (risk + weight * stress + margin_weight * m / (0.5 * cap))
            + f / (0.001 * cap)
            + 0.5 * rho * np.sum(((x - q) / g) ** 2, axis=-1)
        )

    exact = np.clip(g * y.value, lo, hi)
    approx = g * r["y"]
    lots = r["z"]
    inc = np.array(list(itertools.product([0.0, 1.0], repeat=6)))
    neighbours = np.where(inc, np.ceil(exact), np.floor(exact))
    options = np.vstack((q, neighbours))
    best = options[evaluate(options).argmin()]
    # The two neighbourhoods can differ slightly at a lot boundary.
    vref = evaluate(exact)
    err = abs(evaluate(approx) - vref) / (1 + abs(vref))
    violation = max(
        0.0,
        np.max(lo - approx),
        np.max(approx - hi),
        np.max(lo - lots),
        np.max(lots - hi),
        np.max(abs(lots - lots.round())),
    )
    signed_gap = (evaluate(lots) - evaluate(best)) / (1 + abs(evaluate(best)))
    return dict(
        status=str(ref.status),
        first_status=first_status,
        relative_gap=float(err),
        reference_repricing_error=float(abs(ref.value - vref) / (1 + abs(vref))),
        device_repricing_error=float(abs(evaluate(approx) - r["value"]) / (1 + abs(vref))),
        lot_violation=float(violation),
        integer_match=bool(np.array_equal(lots, best)),
        signed_integer_gap=float(signed_gap),
        traded=bool(np.any(lots != q)),
        groups=int(g),
        integer_vs_hold=float(evaluate(lots) - evaluate(q)),
    )


def verify(data):
    import cvxpy as cp

    rows = [_row({k: data[k][i] for k in data}, cp) for i in range(len(data["q"]))]
    report = dict(
        cases=len(rows),
        cvxpy=cp.__version__,
        iterations=solver.NITER,
        initial_warnings=sum(t["first_status"] != "optimal" for t in rows),
        final_warnings=sum(t["status"] != "optimal" for t in rows),
        max_relative_gap=max(t["relative_gap"] for t in rows),
        max_lot_violation=max(t["lot_violation"] for t in rows),
        integer_matches=sum(t["integer_match"] for t in rows),
        max_integer_regret=max(0.0, max(t["signed_integer_gap"] for t in rows)),
        non_hold=sum(t["traded"] for t in rows),
        rows=rows,
    )
    report["passed"] = all(
        t["relative_gap"] <= 1e-5
        and t["lot_violation"] <= 1e-7
        and t["reference_repricing_error"] <= 1e-6
        and t["device_repricing_error"] <= 1e-8
        and t["signed_integer_gap"] <= 1e-5
        and t["integer_vs_hold"] <= 1e-8
        for t in rows
    )
    return report


def check(s, q, u):
    return verify(_export(s, q, u))


if __name__ == "__main__":
    import sys

    with np.load(sys.argv[1]) as saved:
        print(json.dumps(verify(dict(saved)), indent=2, allow_nan=False))
