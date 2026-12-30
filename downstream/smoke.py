import torch
from downstream.backbone import PupilTiny
torch.set_num_threads(6)
model = PupilTiny()
for h,w in [(128,192),(160,224)]:
    outputs = model(torch.randn(1,3,h,w))
    print([tuple(x.shape) for x in outputs])
    for i,x in enumerate(outputs):
        assert x.shape == (1,80*2**i,h//(4*2**i),w//(4*2**i))
    sum(x[:,0].mean() for x in outputs).backward()
    print("norm",torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
    model.zero_grad(set_to_none=True)
