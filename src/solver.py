"""Batched J planner for the six listed options in the synthetic market.

Minimize in normalized target holdings y = lots / opening groups:
  .5 ||A y - b||² + .5 ||(Z y)_-||² + .5 rho ||y-y0||²
  + sum[a |y-y0| + h (|y-y0|-D)_+^(3/2) + m (-y)_+].

Only same-expiry wing shorts covered by a matching long core are permitted.
Each box retains core cover and prohibits calendar shorts. The simulator's
funding review is separate and mandatory. The V3 simulation retains the
squared downside stress and normalized turnover stabilizer. The margin term
ignores offsets for covered positions.
"""

from typing import NamedTuple
import torch


class Problem(NamedTuple):
    groups: torch.Tensor
    y0: torch.Tensor
    lo: torch.Tensor
    hi: torch.Tensor
    A: torch.Tensor
    b: torch.Tensor
    Z: torch.Tensor
    rho: torch.Tensor
    a: torch.Tensor
    h: torch.Tensor
    D: torch.Tensor
    m: torch.Tensor
    L: torch.Tensor


NITER = 28
COST_FRACTION = 0.001  # one unit of friction = 10 bp of initial equity
RIDGE = 0.08  # fraction of a smooth curvature bound


def coefficients(s, q, u):
    """Use only the current spot, quotes, Greeks and funding terms."""
    g = s["groups"][:, None].to(q).clamp_min(1)
    y0 = q / g
    # A fixed cover split is a conservative inner box of wing >= -long_core.
    # The same bound on both legs makes all floor/ceil combinations legal.
    core = q[:, :2]
    long = core.clamp_min(0.0)
    cover = torch.maximum((long * 0.5).ceil(), -q[:, 2:4]).minimum(long)
    low_core = core.clamp_max(0.0) + cover
    high_core = torch.where(core < 0, -torch.ones_like(core), core)
    hedge_cap = torch.where(core.abs() > 0, g, q[:, 2:4].clamp_min(0.0))
    far_cap = torch.where(core.abs() > 0, g, q[:, 4:6].clamp_min(0.0))
    lo = torch.cat((low_core, -cover, torch.zeros_like(core)), 1) / g
    hi = torch.cat((high_core, hedge_cap, far_cap), 1) / g

    z = u.to(q).clamp(-1.0, 1.0)
    scale = (1 + z[:, 3:4]) * 5.0  # intervention in [0,10]
    stress = (1 + z[:, 4:5]) * 2.0  # loss and collateral weights in [0,4]
    eta = (1 + z[:, 5:6]) * 2.0
    S = s["spot"][:, None]
    d = s["delta"]
    ga = 0.005 * S * s["gamma"]
    ve = s["vega"] / S
    # Normalize each Greek by the P&L of a unit-delta group at +1% spot.
    # Gamma includes 1/2. Vega is supplied per unit IV, shock is 0.01.
    w = (2 * scale / 3).sqrt()
    A = torch.stack((d, ga, ve), 1) * w[:, :, None]
    b = 2.0 * z[:, :3] * w
    # Taylor P&L for ±3% spot crossed with ±4 IV points, per 3% spot.
    up, down = 3 * ga + d, 3 * ga - d
    vol = (4 / 3) * ve
    Z = torch.stack((up + vol, up - vol, down + vol, down - vol), 1)
    Z = Z * (0.5 * scale * stress).sqrt()[:, :, None]
    trace = (A.square().sum((1, 2)) + Z.square().sum((1, 2)))[:, None]
    rho = RIDGE * trace + 1.0e-5

    mult = s["mult"][:, None]
    cap = s["capital"][:, None]
    ratio = g / (COST_FRACTION * cap)
    D = s["depth"].clamp_min(1.0) / g
    a = ratio * (s["half"] * mult + s["fee"][:, None])
    h = (2 / 3) * ratio * s["tick"][:, None] * mult * D.rsqrt()
    m = scale * eta * s["margin"] * g / (0.5 * cap)
    return Problem(g, y0, lo, hi, A, b, Z, rho, a, h, D, m, trace + rho)


def _prox(y, base, spread, alpha, depth, shift, lo, hi):
    # Two monotone branches for the short-margin kink at zero. After
    # soft thresholding solve t + alpha*sqrt((t-D)+) = abs(move).
    v = y[:, None, :] + shift - base[:, None, :]
    soft = (v.abs() - spread).clamp_min(0.0)
    excess = (soft - depth).clamp_min(0.0)
    correction = (
        2 * excess * alpha / (alpha + (alpha.square() + 4 * excess).sqrt()).clamp_min(1e-30)
    )
    both = base[:, None, :] + v.sign() * (soft - correction)
    value = both[:, 0].clamp_min(0.0) + both[:, 1].clamp_max(0.0)
    return value.clamp(lo, hi)


def continuous(p, iterations=NITER):
    """Strongly convex accelerated proximal iterations, fixed work per batch.

    Hessian <= A' A + Z' Z + rho*I <= L*I. Nonsmooth terms and boxes
    have an exact separable prox. No convergence tests synchronize the device.
    """
    inv = p.L.reciprocal()
    t = (p.rho * inv).sqrt()
    beta = (1 - t) / (1 + t)
    spread = (p.a * inv)[:, None, :]
    alpha = (1.5 * p.h * inv)[:, None, :]
    depth = p.D[:, None, :]
    shift = torch.stack((torch.zeros_like(p.m), p.m * inv), 1)
    # Fold the smooth tracking, ridge and identity step into one matrix.
    At = p.A.transpose(1, 2)
    hess = At.bmm(p.A)
    H = -hess * inv[:, :, None]
    H.diagonal(dim1=1, dim2=2).add_(1 - p.rho * inv)
    bias = inv * (At.bmm(p.b.unsqueeze(2)).squeeze(2) + p.rho * p.y0)
    Zt = p.Z.transpose(1, 2) * inv[:, :, None]
    current = y = p.y0
    for _ in range(iterations):
        ycol = y.unsqueeze(2)
        loss = p.Z.bmm(ycol).clamp_max(0.0)
        step = (H.bmm(ycol) - Zt.bmm(loss)).squeeze(2) + bias
        x = _prox(step, p.y0, spread, alpha, depth, shift, p.lo, p.hi)
        y = x + beta * (x - current)
        current = x
    return current


def objective(p, y):
    """Evaluate [batch,candidates,6] normalized holdings."""
    trade = (y - p.y0[:, None, :]).abs()
    extra = (trade - p.D[:, None, :]).clamp_min(0.0)
    linear = (
        trade * p.a[:, None, :]
        + extra * extra.sqrt() * p.h[:, None, :]
        + (-y).clamp_min(0.0) * p.m[:, None, :]
    )
    tracking = y.bmm(p.A.transpose(1, 2)) - p.b[:, None, :]
    stress = y.bmm(p.Z.transpose(1, 2)).clamp_max(0.0)
    return linear.sum(-1) + 0.5 * (
        tracking.square().sum(-1) + stress.square().sum(-1) + p.rho * trade.square().sum(-1)
    )


def integer(p, y, q):
    """Search all 2^6 floor/ceil neighbours and HOLD, not the full lattice."""
    z = y * p.groups
    idx = torch.arange(64, device=q.device)
    powers = torch.arange(6, device=q.device)
    up = ((idx[:, None] >> powers) & 1).bool()
    lots = torch.where(up[None, :, :], z.ceil()[:, None, :], z.floor()[:, None, :])
    lots = lots.clamp((p.lo * p.groups).round()[:, None, :], (p.hi * p.groups).round()[:, None, :])
    lots = torch.cat((q[:, None, :], lots), 1)
    scores = objective(p, lots / p.groups[:, None, :])
    ix = scores.argmin(dim=1)[:, None, None].expand(-1, 1, 6)
    return lots.gather(1, ix).squeeze(1)


_accelerator = None


@torch.no_grad()
def enable_cuda(device="cuda"):
    """Call once before CUDA graph capture. Verify both plans on a separate seed."""
    global _accelerator
    _accelerator = None
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        return {"enabled": False, "reason": "CPU torch reference"}
    try:
        import cuda_solver
        import market
        import engine

        with torch.cuda.device(device):
            kernel = cuda_solver.Kernel(cuda_solver.SOURCE, "plan", device)
            # Dedicated synthetic scenarios and private RNG leave training streams intact.
            seed, size = 67039071, 192
            const, x, rows, sizes, _ = engine.pack(market.generate(size, seed, device))
            rng = torch.Generator(device=device).manual_seed(seed)
            q = x[:, :6]
            max_error, mismatches = 0.0, 0
            for i in (0, 1, 8, 16):
                s = engine.unpack(rows[i], sizes, const)
                u = torch.rand((size, 6), device=device, generator=rng) * 2 - 1
                u[0::8] = -1.0
                u[1::8] = 1.0
                u[2::8] = 0.0
                p = coefficients(s, q, u)
                y = continuous(p)
                expected = integer(p, y, q)
                fast_y, fast_q = cuda_solver.solve(kernel, s, q, u, NITER, COST_FRACTION, RIDGE)
                err = (y - fast_y).abs().nan_to_num(nan=float("inf")).max().item()
                max_error = max(max_error, err)
                mismatches += int((expected != fast_q).any(-1).sum())
                q.copy_(expected)
            metrics = dict(
                accounts=size * 4, max_abs_error=max_error, integer_mismatches=mismatches
            )
            if max_error > 1.0e-10 or mismatches:
                return dict(enabled=False, reason="FP64 or integer parity check failed", **metrics)
            _accelerator = kernel, cuda_solver
            return dict(enabled=True, **metrics)
    except Exception as exc:
        return {"enabled": False, "reason": f"{type(exc).__name__}: {exc}"}


def joint(s, q, u):
    """Return integer target lots. Caller must apply the post-trade funding gate."""
    if _accelerator is not None:
        kernel, module = _accelerator
        if (
            q.device == kernel.device
            and q.dtype == torch.float64
            and all(
                s[k].dtype == q.dtype and s[k].device == q.device
                for k in module.CONSTANTS + module.QUOTES
            )
        ):
            return module.solve(kernel, s, q, u, NITER, COST_FRACTION, RIDGE)[1]
    p = coefficients(s, q, u)
    return integer(p, continuous(p), q)
