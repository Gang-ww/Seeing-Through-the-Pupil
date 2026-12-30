import torch
from model.network import PupilPan,VARIANTS
from engine.runtime import MODEL_CLASSES
from model.tiny_a import response

torch.set_num_threads(2)
for variant in VARIANTS:
    torch.manual_seed(555)
    m=PupilPan(variant=variant)
    for h,w in [(16,16),(17,19)]:
        out=m(torch.rand(2,8,h,w),torch.rand(2,1,h,w))
        assert out.shape==(2,8,h,w)
        out.abs().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
        m.zero_grad(set_to_none=True)
    print(variant,sum(p.numel() for p in m.parameters()))
raw=torch.randn(2,4,12,1,1)
u,v=torch.fft.rfftfreq(16),torch.fft.fftfreq(16)[:,None]
a,p=response(raw,u,v,True,"pan")
b,q=response(raw,u,v,True,"pan","no_upm")
assert q is None and torch.equal(a,b)
raw[:,:,3]=__import__("math").log(.5/6)
raw[:,:,5]=__import__("math").log(1/3)
for x,y in zip(response(raw,u,v,True,"pan"),response(raw,u,v,True,"pan","standard_butterworth")):
    torch.testing.assert_close(x,y)
print("Ablations verified")
