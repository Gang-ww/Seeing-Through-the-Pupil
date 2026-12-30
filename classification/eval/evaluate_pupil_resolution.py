import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
from models.butterflow import ButterFlowClassifier

p = argparse.ArgumentParser()
p.add_argument('--size', type=int, required=True)
p.add_argument('--data', type=Path, required=True)
p.add_argument('--checkpoint', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--batch-size', type=int, default=32)
a = p.parse_args()
torch.set_num_threads(3)
torch.backends.cuda.matmul.allow_tf32 = True
ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
state = {k.replace('_orig_mod.', '').replace('module.', ''): v for k, v in ck['model'].items()}
model = ButterFlowClassifier(variant='tiny')
model.load_state_dict(state, strict=True)
for stage in model.stages:
    for block in stage.blocks:
        if block.local is not None:
            block.local.allow_window_pad = True
model.cuda().eval()
tf = transforms.Compose([transforms.Resize(a.size, interpolation=InterpolationMode.BICUBIC),
    transforms.CenterCrop(a.size), transforms.ToTensor(),
    transforms.Normalize([.485,.456,.406], [.229,.224,.225])])
data = datasets.ImageFolder(a.data / 'val', tf)
assert len(data.classes)==1000 and len(data)==50000
assert data.classes == sorted(x.name for x in (a.data/'train').iterdir() if x.is_dir())
loader = DataLoader(data, batch_size=a.batch_size, shuffle=False, num_workers=6, pin_memory=True)
correct = total = 0
with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
    for images, labels in loader:
        features = model.stem(images.cuda(non_blocking=True))
        for downsample, stage in zip(model.downsamples, model.stages):
            features = stage(downsample(features))
        pred = model.head(model.head_dropout(model.norm(features.mean(dim=(-2, -1))))).argmax(1).cpu()
        total += labels.numel()
        correct += (pred == labels).sum().item()
        if total % 6400 == 0:
            print(a.size,total,correct,flush=True)
a.output.write_text(json.dumps({'size':a.size,'n':total,'correct':correct,'top1':100*correct/total,'crop_pct':1.0,'precision':'bf16'}, indent=2))
print(a.output.read_text(),flush=True)
