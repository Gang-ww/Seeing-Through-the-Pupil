import argparse,json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from models.butterflow import ButterFlowClassifier

p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
torch.set_num_threads(3)
m=ButterFlowClassifier(variant='tiny')
ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
m.load_state_dict({k.replace('_orig_mod.','').replace('module.',''):v for k,v in ck['model'].items()},strict=True)
m.cuda().eval()
for s in m.stages:
 for b in s.blocks:
  if b.local is not None: b.local.allow_window_pad=True
dirs=sorted(p for p in (a.data/'val').iterdir() if p.is_dir()); assert len(dirs)==1000
files=[sorted(x for x in dirs[i].iterdir() if x.suffix.lower() in ('.jpg','.jpeg','.png'))[0] for i in np.linspace(0,999,100,dtype=int)]
def get(f,n):
 t=transforms.Compose([transforms.Resize(round(n/.875),interpolation=InterpolationMode.BICUBIC),transforms.CenterCrop(n),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
 return t(Image.open(f).convert('RGB')).unsqueeze(0).cuda()
def features(x):
 x=m.stem(x)
 for d,s in zip(m.downsamples,m.stages):x=s(d(x))
 return x
acc=np.zeros((672,672),dtype=np.float64)
for i,f in enumerate(files):
 x=get(f,672).requires_grad_(); y=features(x); grad=torch.autograd.grad(y[:,:,y.shape[-2]//2,y.shape[-1]//2].sum(),x)[0]
 acc+=grad.clamp(min=0).sum(dim=1).detach().cpu().numpy()[0]
 if (i+1)%10==0: print('ERF',i+1,flush=True)
raw=acc/acc.sum();vis=np.log10(acc/acc.max()*1000+1)/np.log10(1001)
metrics={}
for threshold in [.2,.3,.5,.95]:
 for r in range(1,337):
  if raw[336-r:336+r,336-r:336+r].sum()>=threshold:break
 metrics['t'+str(int(threshold*100))]=round(((2*r)/672)**2,4)
metrics.update(vis_gt20=round(float((vis>=.2).mean()),4),vis_gt30=round(float((vis>=.3).mean()),4))
mods=[m.stem]+[b for st in m.stages for b in st.blocks]; vals=np.zeros(len(mods))
def value(x):
 x=x.detach().float();h,w=x.shape[-2:];spec=torch.fft.fftshift(torch.fft.fft2(x),dim=(-2,-1)).abs();dc=spec[:,:,h//2,w//2].clamp_min(1e-6)
 yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=x.device),torch.linspace(-1,1,w,device=x.device),indexing='ij');mask=(xx**2+yy**2).sqrt()>=.7
 return (spec[:,:,mask].mean(-1).clamp_min(1e-6).log()-dc.log()).mean().item()
for i,f in enumerate(files):
 out=[0.]*len(mods);hs=[]
 for k,mod in enumerate(mods):
  def hook(_m,_i,o,k=k):out[k]=value(o)
  hs.append(mod.register_forward_hook(hook))
 with torch.no_grad():features(get(f,224))
 for h in hs:h.remove()
 vals+=np.array(out)
 if (i+1)%10==0:print('HF',i+1,flush=True)
np.savez_compressed(a.output,vis=vis,metrics=json.dumps(metrics),depths=np.linspace(0,1,len(mods)),hf=vals/len(files))
print(metrics,flush=True)
