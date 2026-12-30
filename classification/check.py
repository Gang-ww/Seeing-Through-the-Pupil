import torch
from models import response, decode, RANGES, Nano, ACTIVE, ABLATIONS, GroupedLinear

torch.manual_seed(42)
torch.set_num_threads(4)
for profile,bounds in RANGES.items():
    raw=torch.linspace(-25,25,1001).reshape(-1,1,1).expand(-1,1,12)
    for v,i in zip(decode(raw,profile),[0,0,None,1,2,3,4,4,4,None,None,None]):
        if i is not None:
            a,b=bounds[i]
            assert abs(v.min()-a)<1e-4 and abs(v.max()-b)<1e-4
            assert (v.diff(dim=0)>=-1e-6).all()
    for h,w in [(7,7),(8,8),(7,8),(8,7)]:
        x=torch.randn(2,4,12,1,1,requires_grad=True)
        a,p=response(x,torch.fft.rfftfreq(w),torch.fft.fftfreq(h)[:,None],w%2==0,profile)
        z=torch.polar(a,p)
        check=torch.fft.rfft2(torch.fft.irfft2(z,s=(h,w)))
        torch.testing.assert_close(z,check,atol=2e-6,rtol=1e-5)
        torch.testing.assert_close(z.abs(),a)
        z.real.sum().backward()
        assert torch.isfinite(x.grad).all()
    print(profile,"bounds, monotonicity, Hermitian, magnitude and gradients OK")


raw=torch.randn(2,8,12,1,1)
grid=(torch.fft.rfftfreq(16),torch.fft.fftfreq(12)[:,None],True)
a,p=response(raw,*grid)
for cols,amp_changed,phase_changed in [(slice(9,12),False,True),(slice(3,9),True,False),(slice(0,3),True,True)]:
    edit=raw.clone()
    edit[:,:,cols]+=0.4
    a1,p1=response(edit,*grid)
    assert (not torch.equal(a,a1))==amp_changed
    assert (not torch.equal(p,p1))==phase_changed
    if not amp_changed:
        torch.testing.assert_close(torch.polar(a1,p1).abs(),torch.polar(a,p).abs())
print("Phase-only, envelope-only and shared-geometry perturbations OK")

from models.spectral import SpectralExpertFilter,_rfft2_no_save
from models import parameter_count
for h,w in [(7,7),(8,8),(7,8),(8,7)]:
    x=torch.randn(2,4,h,w,requires_grad=True)
    y=torch.fft.rfft2(x)
    g=torch.randn_like(y)
    torch.testing.assert_close(torch.autograd.grad(y,x,g)[0],torch.autograd.grad(_rfft2_no_save(x),x,g)[0])
print("Pupil RFFT backward vs PyTorch OK")
from training.runtime import parse_args
from torch import nn

raw=torch.randn(2,4,12,1,1)
a,p=response(raw,*grid)
a0,p0=response(raw[:,:,list(ACTIVE['no_upm'])],*grid,ablation='no_upm')
assert torch.equal(a,a0) and p0 is None
a1,p1=response(raw[:,:,list(ACTIVE['standard_butterworth'])],*grid,ablation='standard_butterworth')
assert torch.equal(p,p1)
du,dv,angle,_,n,_,gl,gm,gh,*_=decode(raw,"classification")
u,v,_=grid
x=(angle.cos()*u+angle.sin()*v)/du
y=(angle.cos()*v-angle.sin()*u)/dv
low=1/(1+(x*x+y*y)**n)
ref=gl*low**2+2*gm*low*(1-low)+gh*(1-low)**2
torch.testing.assert_close(a1,SpectralExpertFilter._symmetrize_real_fft_boundary(ref,True))
image=torch.rand(1,3,224,224)
for mode in ABLATIONS:
    args=parse_args(['--ablation',mode])
    assert args.drop_path==.1 and mode in args.output
    torch.manual_seed(42)
    model=Nano(ablation=mode).eval()
    assert [len(s.blocks) for s in model.stages]==[3,3,12,3]
    filters=[m for m in model.modules() if isinstance(m,SpectralExpertFilter)]
    assert len(filters)==39 and all(f.predictor.outputs_per_channel==len(ACTIVE[mode]) for f in filters)
    macs=[]
    def count(m,inputs,out):
        macs.append(out.numel()*(m.weight[0].numel() if isinstance(m,nn.Conv2d) else m.in_features))
    hooks=[m.register_forward_hook(count) for m in model.modules() if isinstance(m,(nn.Linear,nn.Conv2d,GroupedLinear))]
    z=model(image)
    for hook in hooks:hook.remove()
    assert z.shape==(1,1000)
    if mode=='full':baseline=z.detach()
    torch.testing.assert_close(z,baseline,atol=2e-5,rtol=1e-4)
    z.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    with torch.no_grad():
        model.to(memory_format=torch.channels_last)
        torch.testing.assert_close(z,model(image.contiguous(memory_format=torch.channels_last)),atol=2e-5,rtol=1e-4)
    print(mode, parameter_count(model),sum(macs)/1e9,"GMACs, gradients and channels-last OK")
