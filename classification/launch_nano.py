import argparse
import os
import subprocess
import sys
from pathlib import Path
from models import ABLATIONS

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--groups", nargs=2, required=True, help="two equal GPU lists, e.g. 4,5 6,7")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("runs/nano"))
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    cards = [g.split(",") for g in a.groups]
    ids = [i for group in cards for i in group]
    if any(not i.isdigit() for i in ids) or len(set(map(int,ids))) != len(ids) or len(set(map(len,cards))) != 1:
        p.error("GPU lists must be numeric, equal-sized and disjoint")
    n = len(cards[0])
    if a.batch_size <= 0 or 1024 % (n*a.batch_size):
        p.error("GPU count per group times batch size must divide 1024")
    if not a.dry_run and not all((a.data/s).is_dir() for s in ("train","val")):
        p.error("Missing ImageNet train or val directory")
    plans = []
    for mode, group in zip(ABLATIONS,a.groups):
        folder = a.output/mode
        if not a.dry_run and folder.exists() and any(folder.iterdir()):
            p.error(f"Nonempty output directory: {folder}")
        cmd = [sys.executable,"-m","torch.distributed.run","--standalone",f"--nproc_per_node={n}",
               str(Path(__file__).resolve().with_name("train.py")), "--ablation",mode,
               "--data",str(a.data.resolve()),"--output",str(folder.resolve()),
               "--batch-size",str(a.batch_size),"--accumulation-steps",str(1024//(n*a.batch_size)),
               "--workers",str(a.workers),"--ema","--channels-last","--compile","--compile-scope","full"]
        if mode != "no_upm":
            cmd.append("--triton")
        print(group,mode," ".join(cmd),flush=True)
        plans.append((group,folder,cmd))
    if a.dry_run:
        return
    jobs = []
    for group,folder,cmd in plans:
        folder.mkdir(parents=True,exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=group,CUDA_DEVICE_ORDER="PCI_BUS_ID",
                   PYTHONUNBUFFERED="1",OMP_NUM_THREADS="2",TORCHINDUCTOR_COMPILE_THREADS="2")
        with (folder/"train.log").open("x") as log:
            job = subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
        jobs.append(job)
        (folder/"launcher.pid").write_text(str(job.pid))
    codes = [job.wait() for job in jobs]
    if any(codes):
        raise SystemExit(f"Exit codes: {dict(zip(ABLATIONS,codes))}")

if __name__ == "__main__":
    main()
