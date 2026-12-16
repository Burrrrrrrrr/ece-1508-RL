"""Optional H action menu for packed CUDA rollouts. Reference: engine.menu."""

import torch
import engine
from cuda_solver import Kernel


_reference = engine.menu
_constants = ("groups", "capital", "fee", "tick", "mult")
_quotes = ("spot", "delta", "vega", "mid", "half", "depth", "margin")


SOURCE = r"""
__device__ double friction(double lots, double half_spread, double dep,
                           double mult, double tick, double fee) {
    double qty=fabs(lots), extra=fmax(qty-dep,0.);
    return qty*(half_spread*mult+fee)+(2./3.)*tick*mult*extra*sqrt(extra/dep);
}

__device__ float clip(double x) {
    return (float)fmax(-10.,fmin(10.,x));
}

// One half-warp per account. One thread per template, all 16 before filtering.
extern "C" __global__ void menu(
    const double *groups, const double *capital, const double *fees,
    const double *ticks, const double *multipliers,
    const double *spot, const double *delta, const double *vega, const double *mid,
    const double *spread, const double *depth, const double *margin,
    int stride, const double *q, int qs, const double *cash, int cs,
    int batch, double *targets, bool *mask, float *previews) {
    int slot=blockIdx.x*blockDim.x+threadIdx.x, n=slot/16, action=slot%16;
    if (n>=batch) return;
    int offset=n*stride;
    q+=n*qs;
    delta+=offset; vega+=offset; mid+=offset;
    spread+=offset; depth+=offset; margin+=offset;
    double g=fmax(1.,groups[n]), cap=capital[n], mult=multipliers[n];
    double tick=ticks[n], fee=fees[n];
    double d=0., v=0., t[6];
    #pragma unroll
    for (int j=0; j<6; ++j) {
        d+=delta[j]*q[j];
        v+=vega[j]*q[j];
    }
    double adj=nearbyint(-v/fmax(vega[4]+vega[5],1.e-9));
    int lane=threadIdx.x%32;
    unsigned group=(lane<16 ? 0xffffu : 0xffff0000u);
    unsigned earlier=group & ((1u<<lane)-1u);
    #pragma unroll
    for (int j=0; j<6; ++j) {
        double x=q[j];
        if (action==1) x=0.;
        if (j>=2 && action==j) {
            double floor_qty=(j<4 ? -fmax(q[j-2],0.) : 0.);
            double change=fabs(delta[j])>.0001 ? -d/delta[j] : 0.;
            x=fmin(g,fmax(floor_qty,nearbyint(q[j]+change)));
        }
        if (j==2 || j==3) {
            if (action==j+4 || action==9) x=g;
            if (action==8) x=ceil(g*.5);
        }
        if (action==10 || action==11) {
            double mag=floor(fabs(q[j])*(action==10 ? .75 : .5));
            if (j<2 && q[j]!=0.) mag=fmax(mag,1.);
            x=copysign(mag,q[j]);
        }
        if (action==12+j%2) {
            double c=q[j%2], transfer=copysign(floor(fabs(c)*.5),c);
            if (j<2) x=q[j]-transfer;
            if (j>=4) x=fmax(-g,fmin(g,q[j]+transfer));
        }
        if (action==14 && j>=4) x=fmin(g,fmax(0.,q[j]+adj));
        if (action==15 && j>=2) x=0.;
        t[j]=x;
        targets[slot*6+j]=x;
        // Each lot count is an integer. Normalize signed zero before comparison.
        earlier&=__match_any_sync(group,x==0. ? 0LL : __double_as_longlong(x));
    }
    double old_coll=0., new_coll=0., marked=0., cost=0., reserve=0.;
    double cum_funds=0., cum_coll=0., min_funds=1.e300, max_coll=-1.e300;
    double td=0., tv=0.;
    #pragma unroll
    for (int j=0; j<6; ++j) {
        double dq=t[j]-q[j], old=fmax(0.,-q[j]), next=fmax(0.,-t[j]);
        double before=margin[j]*old, after=margin[j]*next;
        double paid=friction(dq,spread[j],depth[j],mult,tick,fee);
        cost+=paid;
        marked+=mid[j]*q[j];
        old_coll+=before;
        new_coll+=after;
        cum_funds+=margin[j]*(old-next)-mid[j]*mult*dq-paid;
        cum_coll+=after-before;
        min_funds=fmin(min_funds,cum_funds);
        max_coll=fmax(max_coll,cum_coll);
        reserve+=friction(t[j],spread[j],depth[j],mult,tick,fee)+
                 fmax(next*(mid[j]*mult-margin[j]),0.);
        td+=t[j]*delta[j];
        tv+=t[j]*vega[j];
    }
    double money=cash[n*cs], net=money+marked*mult-cost;
    bool covered=t[2]>=-fmax(0.,t[0]) && t[3]>=-fmax(0.,t[1]) && t[4]>=0. && t[5]>=0.
              && q[2]>=-fmax(0.,t[0]) && q[3]>=-fmax(0.,t[1]);
    bool legal=covered && money-old_coll+min_funds>=fmax(reserve,.05*cap)
               && old_coll+max_coll<=.5*net && net>.9*cap;
    bool ok=(action<2 || legal) && !earlier;
    mask[slot]=ok;
    float *preview=previews+5*slot;
    preview[0]=ok ? 1.f : 0.f;
    preview[1]=ok ? clip(cost/cap*1000.) : 0.f;
    preview[2]=ok ? clip(td/g) : 0.f;
    preview[3]=ok ? clip(tv/(g*spot[offset])) : 0.f;
    preview[4]=ok ? clip(new_coll/cap) : 0.f;
}
"""


def _make_menu(kernel):
    def menu(s, q, cash):
        if (
            q.device != kernel.device
            or q.dtype != torch.float64
            or cash.device != q.device
            or cash.dtype != q.dtype
            or q.stride(1) != 1
            or not len(q)
            or any(s[k].dtype != q.dtype or s[k].device != q.device for k in _constants + _quotes)
        ):
            return _reference(s, q, cash)
        quotes = [s[k] for k in _quotes]
        stride = quotes[0].stride(0)
        if any(x.stride(0) != stride or (x.ndim == 2 and x.stride(1) != 1) for x in quotes):
            return _reference(s, q, cash)
        const = [s[k].contiguous() for k in _constants]
        batch = len(q)
        t = q.new_empty(batch, 16, 6)
        mask = q.new_empty(batch, 16, dtype=torch.bool)
        preview = q.new_empty(batch, 80, dtype=torch.float32)
        kernel(
            (batch + 3) // 4,
            64,
            *const,
            *quotes,
            stride,
            q,
            q.stride(0),
            cash,
            cash.stride(0),
            batch,
            t,
            mask,
            preview,
        )
        return t, mask, preview

    return menu


@torch.no_grad()
def enable(device="cuda"):
    """Check non-aligned batches, both core sides, exits and tight cash before capture."""
    engine.menu = _reference
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        return {"enabled": False, "reason": "CPU torch reference"}
    try:
        import market

        with torch.cuda.device(device):
            fast = _make_menu(Kernel(SOURCE, "menu", device))
            size, seed = 193, 67039072
            const, x, rows, sizes, _ = engine.pack(market.generate(size, seed, device))
            q, cash = x[:, :6], x[:, 6]
            rng = torch.Generator(device=device).manual_seed(seed)
            lane = torch.arange(size, device=device)
            mismatch, masks, max_error = 0, 0, 0.0
            for i in (0, 1, 2, 7, 16, 18):
                s = engine.unpack(rows[i], sizes, const)
                if i == 7:
                    cash[::4] *= 0.2
                    q[1::8] = 0.0
                t, m, z = _reference(s, q, cash)
                tf, mf, zf = fast(s, q, cash)
                mismatch += int((tf != t).any(-1).sum())
                masks += int((mf != m).sum())
                err = (zf - z).abs().nan_to_num(nan=float("inf")).max().item()
                max_error = max(max_error, err)
                weights = torch.rand(m.shape, device=device, generator=rng) * m
                weights[:, 1] = 0.0
                q.copy_(t[lane, weights.argmax(1)])
            metrics = dict(
                accounts=size * 6,
                target_mismatches=mismatch,
                mask_mismatches=masks,
                max_abs_error=max_error,
            )
            if mismatch or masks or max_error > 1.0e-6:
                return dict(enabled=False, reason="H menu parity check failed", **metrics)
            engine.menu = fast
            return dict(enabled=True, **metrics)
    except Exception as exc:
        return {"enabled": False, "reason": f"{type(exc).__name__}: {exc}"}
