"""Kaggle GPU job: download OmniObject3D produce scans, train TriSplat, evaluate on held-out potatoes.
Everything it produces lands in /kaggle/working (checkpoints/, results/, train_log.txt)."""
import os
import subprocess
import sys
import time

REPO = "https://github.com/bahumanyarg11/trisplat"
CODE = "/tmp/trisplat"
DATA = "/tmp/omni"
WORK = "/kaggle/working"
TRAIN_MINUTES = float(os.environ.get("TRAIN_MINUTES", "90"))
MAX_OBJECTS = int(os.environ.get("MAX_OBJECTS", "500"))
T0 = time.time()


def sh(cmd, check=True, log=None):
    print(f"\n$ {cmd}   [{(time.time() - T0) / 60:.1f} min]", flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
        if log:
            log.write(line)
            log.flush()
    if p.wait() != 0 and check:
        raise SystemExit(f"command failed: {cmd}")
    return p.returncode


GSPLAT_TEST = ("import torch; from gsplat import rasterization; d='cuda'; n=100; "
               "r,a,_=rasterization(torch.randn(n,3,device=d)*.1+torch.tensor([0,0,2.],device=d), "
               "torch.tensor([[1.,0,0,0]],device=d).repeat(n,1), torch.full((n,3),.05,device=d), torch.ones(n,device=d), "
               "torch.rand(n,3,device=d), torch.eye(4,device=d)[None], "
               "torch.tensor([[[100.,0,32],[0,100.,32],[0,0,1]]],device=d), 64, 64); print('gsplat ok', r.shape)")


def install_gsplat():
    import torch
    maj, mi = torch.__version__.split("+")[0].split(".")[:2]
    cu = (torch.version.cuda or "").replace(".", "")
    tries = [f"pip install -q gsplat --index-url https://docs.gsplat.studio/whl/pt{maj}{mi}cu{cu}",
             "pip install -q ninja gsplat"]
    for t in tries:
        if sh(t, check=False) == 0 and sh(f'{sys.executable} -c "{GSPLAT_TEST}"', check=False) == 0:
            return True
    return False


def main():
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
    sh(f"rm -rf {CODE} && git clone --depth 1 {REPO} {CODE}")
    sh("pip install -q trimesh scikit-image huggingface_hub lpips", check=False)
    fast = install_gsplat()
    print("renderer:", "gsplat (CUDA)" if fast else "pure PyTorch fallback (smaller settings)", flush=True)
    sys.path.insert(0, CODE)
    from trisplat.omni import download
    # preflight: 6 potatoes, 3 training steps, 1 evaluation -> any bug shows up in minutes, not after the big download
    download(DATA, keywords=["potato"], max_objects=6)
    sh(f"cd {CODE} && {sys.executable} train.py --data omni --omni-root {DATA} --steps 3 --batch 2 --workers 0 "
       f"--out /tmp/preflight")
    sh(f"cd {CODE} && {sys.executable} tools/eval_omni.py --ckpt /tmp/preflight/last.pt --omni-root {DATA} "
       f"--out /tmp/preflight/results --n 1")
    print("PREFLIGHT OK", flush=True)
    ids = download(DATA, max_objects=MAX_OBJECTS, workers=32)
    print(f"downloaded {len(ids)} objects  [{(time.time() - T0) / 60:.1f} min]", flush=True)
    os.makedirs(f"{WORK}/checkpoints", exist_ok=True)
    size = "--batch 4 --tgt-size 128 --n-target 6" if fast else "--batch 2 --tgt-size 64 --n-target 3"
    with open(f"{WORK}/train_log.txt", "w") as log:
        sh(check=False, cmd=f"cd {CODE} && {sys.executable} train.py --data omni --omni-root {DATA} --minutes {TRAIN_MINUTES} "
           f"{size} --workers 4 --out {WORK}/checkpoints", log=log)
    if not os.path.exists(f"{WORK}/checkpoints/last.pt"):
        raise SystemExit("training produced no checkpoint")
    sh(f"cd {CODE} && {sys.executable} tools/eval_omni.py --ckpt {WORK}/checkpoints/last.pt --omni-root {DATA} "
       f"--out {WORK}/results --n 8", check=False)
    sh(f"cp -r {CODE}/trisplat {WORK}/code_snapshot", check=False)
    print(f"\nALL DONE in {(time.time() - T0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
