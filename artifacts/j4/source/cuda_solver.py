"""Optional FP64 J solver. Build with the CUDA runtime already used by torch."""

import ctypes as ct
import os
from pathlib import Path
import sys

import torch


def _nvrtc():
    major = torch.version.cuda.split(".")[0]
    if os.name == "nt":
        for base in (
            Path(sys.prefix) / "bin",
            Path(sys.prefix) / "Library/bin",
            Path(torch.__file__).parent / "lib",
        ):
            for file in base.glob(f"nvrtc64_{major}*.dll"):
                lib = ct.CDLL(str(file))
                lib.builtins = [ct.CDLL(str(dll)) for dll in base.glob("nvrtc-builtins64*.dll")]
                return lib
    for lib in (f"libnvrtc.so.{major}", "libnvrtc.so"):
        try:
            return ct.CDLL(lib)
        except OSError:
            pass
    for root in sys.path:
        for name in ("cuda_nvrtc", f"cu{major}"):
            folder = Path(root) / "nvidia" / name / "lib"
            for lib in folder.glob(f"libnvrtc.so.{major}*"):
                return ct.CDLL(str(lib))
    raise OSError("CUDA NVRTC runtime unavailable")


def _check(result, api):
    if result:
        raise RuntimeError(f"{api} failed ({result})")


def _build(source, name, device):
    rtc = _nvrtc()
    prog = ct.c_void_p()
    _check(
        rtc.nvrtcCreateProgram(ct.byref(prog), source.encode(), name.encode(), 0, None, None),
        "nvrtcCreateProgram",
    )
    try:
        a, b = torch.cuda.get_device_capability(device)
        opts = (ct.c_char_p * 3)(
            f"--gpu-architecture=sm_{a}{b}".encode(), b"--std=c++17", b"--fmad=false"
        )
        size = ct.c_size_t()
        if rtc.nvrtcCompileProgram(prog, len(opts), opts):
            rtc.nvrtcGetProgramLogSize(prog, ct.byref(size))
            log = ct.create_string_buffer(size.value)
            rtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(log.value.decode(errors="replace"))
        _check(rtc.nvrtcGetCUBINSize(prog, ct.byref(size)), "nvrtcGetCUBINSize")
        code = ct.create_string_buffer(size.value)
        _check(rtc.nvrtcGetCUBIN(prog, code), "nvrtcGetCUBIN")
        return code
    finally:
        rtc.nvrtcDestroyProgram(ct.byref(prog))


class Kernel:
    """Compile once in the active CUDA context, launch on torch's current stream."""

    def __init__(self, source, name, device):
        self.device = torch.cuda.current_stream(device).device
        self.driver = ct.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        self.module = ct.c_void_p()
        self.fn = ct.c_void_p()
        code = _build(source, name, self.device)
        _check(self.driver.cuModuleLoadData(ct.byref(self.module), code), "cuModuleLoadData")
        _check(
            self.driver.cuModuleGetFunction(ct.byref(self.fn), self.module, name.encode()),
            "cuModuleGetFunction",
        )

    def __call__(self, blocks, threads, *args):
        vals = [
            (
                ct.c_void_p(x.data_ptr())
                if isinstance(x, torch.Tensor)
                else ct.c_double(x) if isinstance(x, float) else ct.c_int(x)
            )
            for x in args
        ]
        ptrs = (ct.c_void_p * len(args))(*(ct.addressof(x) for x in vals))
        stream = ct.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        _check(
            self.driver.cuLaunchKernel(self.fn, blocks, 1, 1, threads, 1, 1, 0, stream, ptrs, None),
            "cuLaunchKernel",
        )


SOURCE = r"""
// One warp per account. Six lanes solve the proximal subproblem, then
// all lanes score floor/ceil pairs and lane zero also scores HOLD.
__device__ double prox(double v, double base, double spread, double alpha, double depth) {
    double soft = fmax(fabs(v) - spread, 0.);
    double excess = fmax(soft - depth, 0.);
    double correction = 2.*excess*alpha/fmax(alpha+sqrt(alpha*alpha + 4.*excess), 1.e-30);
    return base + copysign(soft-correction, v);
}

struct Data {
    double A[3][6], b[3], Z[4][6], rho;
    double lots[3][6], y[3][6], cost[3][6], sq[3][6];
};

__device__ double score(const Data &p, int id) {
    double linear = 0., trade = 0., track = 0., stress = 0., y[6];
    #pragma unroll
    for (int j=0; j<6; ++j) {
        int k = id ? (((id-1)>>j)&1) : 2;
        y[j] = p.y[k][j];
        linear += p.cost[k][j];
        trade += p.sq[k][j];
    }
    #pragma unroll
    for (int r=0; r<3; ++r) {
        double ax = 0.;
        #pragma unroll
        for (int j=0; j<6; ++j) ax = fma(y[j], p.A[r][j], ax);
        double e = ax - p.b[r];
        track += e*e;
    }
    #pragma unroll
    for (int r=0; r<4; ++r) {
        double zx = 0.;
        #pragma unroll
        for (int j=0; j<6; ++j) zx = fma(y[j], p.Z[r][j], zx);
        double e = fmin(zx,0.);
        stress += e*e;
    }
    return linear + .5*(track + stress + p.rho*trade);
}

extern "C" __global__ void plan(
    const double *groups, const double *capital, const double *mult,
    const double *fee, const double *tick,
    const double *spot, const double *delta, const double *gamma, const double *vega,
    const double *depth, const double *half_spread, const double *margin,
    int stride, const double *q, int qs, const double *u, int us,
    int iterations, double cost_fraction, double ridge, double *cont, double *out) {
    __shared__ Data p;
    int n=blockIdx.x, i=threadIdx.x;
    const unsigned mask=0x3fu;
    q += n*qs;
    u += n*us;
    if (i<6) {
        int k = n*stride+i;
        double g=fmax(groups[n],1.), cap=capital[n], S=spot[n*stride];
        double scale=(1.+fmax(-1.,fmin(1.,u[3])))*5.;
        double stress=(1.+fmax(-1.,fmin(1.,u[4])))*2.;
        double eta=(1.+fmax(-1.,fmin(1.,u[5])))*2.;
        double w=sqrt(2.*scale/3.), wz=sqrt(.5*scale*stress);
        double d=delta[k], ga=.005*S*gamma[k], ve=vega[k]/S;
        p.A[0][i]=w*d; p.A[1][i]=w*ga; p.A[2][i]=w*ve;
        if (i<3) p.b[i]=2.*fmax(-1.,fmin(1.,u[i]))*w;
        double up=3.*ga+d, down=3.*ga-d, vol=(4./3.)*ve;
        p.Z[0][i]=(up+vol)*wz; p.Z[1][i]=(up-vol)*wz;
        p.Z[2][i]=(down+vol)*wz; p.Z[3][i]=(down-vol)*wz;
        double ratio=g/(cost_fraction*cap), D=fmax(depth[k],1.)/g;
        double a=ratio*(half_spread[k]*mult[n]+fee[n]);
        double h=(2./3.)*ratio*tick[n]*mult[n]/sqrt(D);
        double m=scale*eta*margin[k]*g/(.5*cap);
        double base=q[i]/g, core=q[i%2], lng=fmax(0.,core);
        double cover=fmin(lng,fmax(ceil(lng*.5),-q[i%2+2]));
        double low=i<2 ? fmin(0.,core)+cover : (i<4 ? -cover : 0.);
        double high=i<2 ? (core<0.? -1. : core) : (core!=0.? g : fmax(0.,q[i]));
        __syncwarp(mask);
        double ta=0., tz=0.;
        #pragma unroll
        for (int r=0; r<3; ++r) ta+=p.A[r][i]*p.A[r][i];
        #pragma unroll
        for (int r=0; r<4; ++r) tz+=p.Z[r][i]*p.Z[r][i];
        double trace=0.;
        #pragma unroll
        for (int j=0; j<6; ++j) trace+=__shfl_sync(mask, ta+tz, j);
        double rho=ridge*trace+1.e-5, inv=1./(trace+rho), t=sqrt(rho*inv);
        double beta=(1.-t)/(1.+t), spread=a*inv, alpha=1.5*h*inv, shift=m*inv;
        double H[6], Zt[4], Zrow[6], bias=0.;
        if (i==0) p.rho=rho;
        #pragma unroll
        for (int r=0; r<3; ++r) bias=fma(p.A[r][i],p.b[r],bias);
        bias=inv*(bias+rho*base);
        #pragma unroll
        for (int r=0; r<4; ++r) Zt[r]=p.Z[r][i]*inv;
        #pragma unroll
        for (int j=0; j<6; ++j) {
            double hess=0.;
            #pragma unroll
            for (int r=0; r<3; ++r) hess=fma(p.A[r][i],p.A[r][j],hess);
            H[j]=-hess*inv+(j==i ? 1.-rho*inv : 0.);
            Zrow[j]=p.Z[i%4][j];
        }
        double current=base, y=base;
        #pragma unroll 1
        for (int it=0; it<iterations; ++it) {
            double hy=0., zy=0., zloss=0.;
            #pragma unroll
            for (int j=0; j<6; ++j) {
                double yj=__shfl_sync(mask,y,j);
                hy=fma(H[j],yj,hy);
                zy=fma(Zrow[j],yj,zy);
            }
            #pragma unroll
            for (int r=0; r<4; ++r)
                zloss=fma(Zt[r],__shfl_sync(mask,fmin(zy,0.),r),zloss);
            double step=(hy-zloss)+bias;
            double x=fmax(0.,prox(step-base,base,spread,alpha,D))+
                     fmin(0.,prox(step+shift-base,base,spread,alpha,D));
            x=fmin(high/g,fmax(low/g,x));
            y=x+beta*(x-current);
            current=x;
        }
        cont[6*n+i]=current;
        double z=current*g;
        #pragma unroll
        for (int r=0; r<3; ++r) {
            double lots=r==2 ? q[i] : fmax(low,fmin(high,r ? ceil(z) : floor(z)));
            double yr=lots/g, trade=fabs(yr-base), extra=fmax(trade-D,0.);
            p.lots[r][i]=lots; p.y[r][i]=yr;
            p.cost[r][i]=trade*a+extra*sqrt(extra)*h+fmax(-yr,0.)*m;
            p.sq[r][i]=trade*trade;
        }
    }
    __syncwarp();
    int best=i+1;
    double val=score(p,best), other=score(p,best+32);
    if (other<val) { best+=32; val=other; }
    if (i==0) {
        double hold=score(p,0);
        if (hold<=val) { best=0; val=hold; }
    }
    #pragma unroll
    for (int j=16; j>0; j/=2) {
        double v=__shfl_down_sync(0xffffffff,val,j);
        int id=__shfl_down_sync(0xffffffff,best,j);
        if (v<val || (v==val && id<best)) { val=v; best=id; }
    }
    best=__shfl_sync(0xffffffff,best,0);
    if (i<6) out[n*6+i]=p.lots[best ? (((best-1)>>i)&1) : 2][i];
}
"""


CONSTANTS = ("groups", "capital", "mult", "fee", "tick")
QUOTES = ("spot", "delta", "gamma", "vega", "depth", "half", "margin")


def solve(kernel, s, q, u, iterations, cost_fraction, ridge):
    """Support views of the packed market as well as standalone test tensors."""
    const = [s[name].contiguous() for name in CONSTANTS]
    quotes = [s[name] for name in QUOTES]
    stride = quotes[0].stride(0)
    if any(x.stride(0) != stride or (x.ndim == 2 and x.stride(1) != 1) for x in quotes):
        packed = torch.cat((quotes[0][:, None], *quotes[1:]), dim=1)
        stride = packed.stride(0)
        quotes = [packed[:, 0]] + list(packed[:, 1:].split(6, dim=1))
    u = u.to(q).contiguous()
    if q.stride(1) != 1:
        q = q.contiguous()
    cont = torch.empty_like(q, memory_format=torch.contiguous_format)
    target = torch.empty_like(cont)
    kernel(
        len(q),
        32,
        *const,
        *quotes,
        stride,
        q,
        q.stride(0),
        u,
        u.stride(0),
        iterations,
        cost_fraction,
        ridge,
        cont,
        target,
    )
    return cont, target
