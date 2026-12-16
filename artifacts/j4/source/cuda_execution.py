"""Batched fill audit, self-financing transition and five minute risk checks."""

import torch
import engine
from cuda_solver import Kernel


_reference = engine.execution
_constants = ("capital", "fee", "tick", "mult")
_quotes = tuple(prefix + k for prefix in ("", "fill_", "risk_") for k in engine.EXEC)


SOURCE = r"""
// Match the six-lot reduction tree on the CUDA reference path.
__device__ double sum6(const double *x) {
    return ((x[0]+x[4])+(x[1]+x[5]))+(x[2]+x[3]);
}

struct Market {
    const double *mid, *half_spread, *depth, *margin;
    double mult, tick, fee, cap;

    __device__ double cost(int j, double lots) const {
        double qty=fabs(lots), extra=fmax(qty-depth[j],0.);
        return qty*(half_spread[j]*mult+fee)+(2./3.)*tick*mult*extra*sqrt(extra/depth[j]);
    }

    __device__ bool screen(const double *q, const double *t, double cash,
                           double &new_cash, double &paid) const {
        double flow[6], fees[6], nominal[6], old[6], need[6];
        double running=0., coll_change=0., lowest=1.e300, highest=-1.e300;
        #pragma unroll
        for (int j=0; j<6; ++j) {
            double dq=t[j]-q[j], before=fmax(-q[j],0.), after=fmax(-t[j],0.);
            fees[j]=cost(j,dq);
            flow[j]=mid[j]*dq;
            nominal[j]=mid[j]*q[j];
            old[j]=margin[j]*before;
            running+=margin[j]*(before-after)-mid[j]*mult*dq-fees[j];
            coll_change+=margin[j]*after-old[j];
            lowest=fmin(lowest,running);
            highest=fmax(highest,coll_change);
            need[j]=cost(j,t[j])+fmax(after*(mid[j]*mult-margin[j]),0.);
        }
        paid=sum6(fees);
        new_cash=cash-sum6(flow)*mult-paid;
        double net=cash+sum6(nominal)*mult-paid, old_coll=sum6(old);
        bool covered=t[2]>=-fmax(0.,t[0]) && t[3]>=-fmax(0.,t[1]) && t[4]>=0. && t[5]>=0.
                  && q[2]>=-fmax(0.,t[0]) && q[3]>=-fmax(0.,t[1]);
        return covered && cash-old_coll+lowest>=fmax(sum6(need),.05*cap)
               && old_coll+highest<=.5*net && net>.9*cap;
    }
};

// Mode 0: hold or timed exit. Mode 1: H or Delta. Mode 2: J or fixed insurance.
extern "C" __global__ void execute(
    const double *capital, const double *fees, const double *ticks, const double *mults,
    const double *mid, const double *spread, const double *depth, const double *margin,
    const double *fmid, const double *fspread, const double *fdepth, const double *fmargin,
    const double *rmid, const double *rspread, const double *rdepth, const double *rmargin,
    const double *risk_count, int stride, const double *state, const bool *live,
    const double *target, const bool *exiting, int mode, int size,
    double *next, double *evidence) {
    int n=blockIdx.x*blockDim.x+threadIdx.x;
    if (n>=size) return;
    int offset=n*stride;
    const double *q=state+11*n, *t=target+6*n;
    double *out=next+11*n, *proof=evidence+13*n;
    if (!live[n]) {
        #pragma unroll
        for (int j=0; j<11; ++j) out[j]=q[j];
        #pragma unroll
        for (int j=0; j<6; ++j) proof[j]=proof[7+j]=q[j];
        proof[6]=0.;
        return;
    }
    double cap=capital[n], fee=fees[n], tick=ticks[n], mult=mults[n];
    double cash=q[6], costs=q[7], code=q[8], minutes=q[9], rejected=q[10];
    bool exit=exiting[n];
    Market fill{fmid+offset, fspread+offset, fdepth+offset, fmargin+offset, mult,tick,fee,cap};
    double new_cash=0., paid=0.;
    bool allowed=false;
    if (mode==0) {
        if (exit) {
            double mark[6], close[6];
            #pragma unroll
            for (int j=0; j<6; ++j) {
                mark[j]=fill.mid[j]*q[j];
                close[j]=fill.cost(j,q[j]);
            }
            paid=sum6(close);
            new_cash=cash+sum6(mark)*mult-paid;
            allowed=new_cash>=0.;
        }
    } else {
        allowed=fill.screen(q,t,cash,new_cash,paid);
        if (exit && new_cash>=0.) allowed=true;
        if (mode==2 && !exit && allowed) {
            Market now{mid+offset, spread+offset, depth+offset, margin+offset, mult,tick,fee,cap};
            double unused_cash, unused_paid;
            allowed=now.screen(q,t,cash,unused_cash,unused_paid);
        }
    }
    bool changed=false;
    double post[6];
    #pragma unroll
    for (int j=0; j<6; ++j) {
        changed |= q[j]!=t[j];
        proof[7+j]=t[j];
        proof[j]=post[j]=allowed ? t[j] : q[j];
    }
    if (allowed) {
        cash=new_cash;
        costs+=paid;
    } else if (changed) rejected+=1.;
    int when=0;
    if (allowed && exit) {
        code=2.;
    } else {
        int count=(int)risk_count[offset];
        #pragma unroll 1
        for (int r=0; r<count; ++r) {
            int k=offset+6*r;
            double mark[6], coll[6];
            #pragma unroll
            for (int j=0; j<6; ++j) {
                mark[j]=rmid[k+j]*post[j];
                coll[j]=rmargin[k+j]*fmax(-post[j],0.);
            }
            double nav=cash+sum6(mark)*mult, margin_now=sum6(coll);
            if (nav<=.9*cap || margin_now>.5*nav || margin_now>cash) {
                Market at_stop{rmid+k,rspread+k,rdepth+k,rmargin+k,mult,tick,fee,cap};
                double close[6];
                #pragma unroll
                for (int j=0; j<6; ++j) close[j]=at_stop.cost(j,post[j]);
                double cost=sum6(close);
                cash=nav-cost;
                costs+=cost;
                code=3.;
                when=r+1;
                break;
            }
        }
        minutes+=when ? when : count;
    }
    proof[6]=when;
    #pragma unroll
    for (int j=0; j<6; ++j) out[j]=when ? 0. : post[j];
    out[6]=cash; out[7]=costs; out[8]=code; out[9]=minutes; out[10]=rejected;
}
"""


def _make_execution(kernel):
    def execution(s, state, live, target, exiting, key):
        risk = s["risk_count"]
        stride = risk.stride(0)
        if (
            not len(state)
            or state.device != kernel.device
            or state.dtype != torch.float64
            or target.dtype != state.dtype
            or live.dtype != torch.bool
            or exiting.dtype != torch.bool
            or any(x.device != state.device for x in (live, target, exiting))
            or any(
                s[k].device != state.device or s[k].dtype != state.dtype
                for k in _constants + _quotes + ("risk_count",)
            )
            or any(
                s[k].stride(0) != stride
                or s[k].stride(-1) != 1
                or (s[k].ndim == 3 and s[k].stride(1) != 6)
                for k in _quotes
            )
        ):
            return _reference(s, state, live, target, exiting, key)
        const = [s[k].contiguous() for k in _constants]
        quotes = [s[k] for k in _quotes]
        size = len(state)
        after = state.new_empty(size, 11)
        evidence = state.new_empty(size, 13)
        mode = 0 if key in ("hold", "exit") else 2 if key in ("j", "fixed") else 1
        kernel(
            (size + 31) // 32,
            32,
            *const,
            *quotes,
            risk,
            stride,
            state.contiguous(),
            live.contiguous(),
            target.contiguous(),
            exiting.contiguous(),
            mode,
            size,
            after,
            evidence,
        )
        return after, evidence

    return execution


@torch.no_grad()
def enable(device="cuda"):
    """Compare forced exits, funding rejections, risk stops and repeated transitions."""
    engine.execution = _reference
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        return {"enabled": False, "reason": "CPU torch reference"}
    try:
        import market

        with torch.cuda.device(device):
            fast = _make_execution(Kernel(SOURCE, "execute", device))
            size, seed = 193, 67039073
            c, x, rows, sizes, _ = engine.pack(market.generate(size, seed, device))
            lane = torch.arange(size, device=device)
            mismatch, max_error, counts = 0, 0.0, torch.zeros(3, device=device)
            for key in ("hold", "fixed", "exit", "j", "h", "delta"):
                state = x.clone()
                for i in range(6):
                    s = engine.unpack(rows[i], sizes, c)
                    q = state[:, :6]
                    live = (state[:, 8] == 0) & (s["valid"] > 0)
                    t = q.clone()
                    close = (lane % 9 == i) & (key not in ("hold", "fixed", "delta"))
                    if key not in ("hold", "exit"):
                        t[:, 2] = (c["groups"] * 0.5).floor()
                        t[::11, 4] = -1.0  # deliberately unsupported calendar short
                    t[close] = 0.0
                    if i == 2:
                        state[2::7, 6] *= 0.08
                    y, proof = _reference(s, state, live, t, close, key)
                    yf, pf = fast(s, state, live, t, close, key)
                    mismatch += int(
                        (pf != proof).any(-1).sum() + (y[:, 8:] != yf[:, 8:]).any(-1).sum()
                    )
                    err = (yf - y).abs().nan_to_num(nan=float("inf")).max().item()
                    max_error = max(max_error, err)
                    counts += torch.stack(
                        (
                            (live & (y[:, 8] == 2)).sum(),
                            (proof[:, 6] > 0).sum(),
                            (y[:, 10] > state[:, 10]).sum(),
                        )
                    )
                    state = y
            metrics = dict(
                accounts=size * 36,
                mismatches=mismatch,
                max_abs_error=max_error,
                exits_stops_rejections=counts.int().tolist(),
            )
            if mismatch or max_error > 1.0e-7 or not counts.min().item():
                return dict(enabled=False, reason="Execution parity check failed", **metrics)
            engine.execution = fast
            return dict(enabled=True, **metrics)
    except Exception as exc:
        return {"enabled": False, "reason": f"{type(exc).__name__}: {exc}"}
