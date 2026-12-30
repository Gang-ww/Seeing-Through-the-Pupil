import torch
import triton
import triton.language as tl


@triton.jit
def _polar(Z,A,P,Y,D,DA,DP,N,BACK:tl.constexpr,B:tl.constexpr):
    i = tl.program_id(0)*B+tl.arange(0,B)
    valid = i<N
    x = tl.load(Z+2*i,valid,0.)
    y = tl.load(Z+2*i+1,valid,0.)
    a = tl.load(A+i,valid,0.)
    p = tl.load(P+i,valid,0.)
    c,s = tl.cos(p),tl.sin(p)
    r,j = x*c-y*s,x*s+y*c
    if BACK:
        dr = tl.load(D+2*i,valid,0.)
        dj = tl.load(D+2*i+1,valid,0.)
        tl.store(DA+i,dr*r+dj*j,valid)
        tl.store(DP+i,a*(dj*r-dr*j),valid)
        tl.store(Y+2*i,a*(dr*c+dj*s),valid)
        tl.store(Y+2*i+1,a*(dj*c-dr*s),valid)
    else:
        tl.store(Y+2*i,a*r,valid)
        tl.store(Y+2*i+1,a*j,valid)


class Polar(torch.autograd.Function):
    @staticmethod
    def forward(ctx,z,a,p):
        z,a,p = z.contiguous(),a.contiguous(),p.contiguous()
        ctx.save_for_backward(z,a,p)
        y = torch.empty_like(z)
        n = a.numel()
        _polar[(triton.cdiv(n,256),)](z,a,p,y,None,None,None,n,False,256)
        return y

    @staticmethod
    def backward(ctx,d):
        z,a,p = ctx.saved_tensors
        dz,da,dp = torch.empty_like(z),torch.empty_like(a),torch.empty_like(p)
        n = a.numel()
        _polar[(triton.cdiv(n,256),)](z,a,p,dz,d.contiguous(),da,dp,n,True,256)
        return dz,da,dp


def fused_mul(z,a,p):
    return Polar.apply(z,a,p)
