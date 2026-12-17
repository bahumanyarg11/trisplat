"""End-to-end check on a synthetic fruit (CPU, ~1 min):
renders 3 rig photos of a known fruit, runs infer.py (visual hull, and TriSplat if a checkpoint
is given) and compares the measured size with the true size.

  python tests/smoke_test.py [--ckpt checkpoints/last.pt]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from trisplat import rig as R  # noqa: E402
from trisplat.render import render  # noqa: E402
from trisplat.synth import belt_background, make_produce  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--kind", default="potato")
    ap.add_argument("--workdir", default=None)
    a = ap.parse_args()
    W, H = 640, 360
    rig = R.nominal_rig(W, H)
    obj = make_produce(15000, seed=7, kind=a.kind)
    m = torch.tensor(obj["means"], dtype=torch.float32)[None]
    n = m.shape[1]
    cams = [rig[v] for v in R.VIEW_NAMES]
    K, w2c = R.cams_to_tensors(cams)
    with torch.no_grad():
        rgb, al = render(m, torch.tensor([1.0, 0, 0, 0]).repeat(1, n, 1), torch.full((1, n, 3), obj["scale"]),
                         torch.ones(1, n), torch.tensor(obj["rgb"], dtype=torch.float32)[None], w2c[None], K[None], H, W)
    tmp = a.workdir or tempfile.mkdtemp()
    os.makedirs(tmp, exist_ok=True)
    rng = np.random.default_rng(0)
    for i, v in enumerate(R.VIEW_NAMES):
        bg = np.array(Image.fromarray((belt_background(64, rng) * 255).astype(np.uint8)).resize((W, H))) / 255.0
        img = rgb[0, i].numpy() + (1 - al[0, i].numpy()) * bg
        Image.fromarray((img.clip(0, 1) * 255).astype(np.uint8)).save(os.path.join(tmp, f"cam{i}.jpg"), quality=95)
    out = os.path.join(tmp, "out")
    cmd = [sys.executable, os.path.join(os.path.dirname(__file__), "..", "infer.py"), "--capture", tmp,
           "--out", out, "--mask", "belt"] + (["--ckpt", a.ckpt] if a.ckpt else [])
    subprocess.run(cmd, check=True)
    st = json.load(open(os.path.join(out, "stats.json")))
    true = sorted([s * 1000 for s in obj["size"]], reverse=True)
    print(f"{obj['kind']}: true axes ~{np.round(true)} mm, measured {st['axes_mm']} mm, volume {st['volume_cm3']:.0f} cm3")
    print("outputs in", out, sorted(os.listdir(out)))


if __name__ == "__main__":
    main()
