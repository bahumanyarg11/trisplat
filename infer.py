"""3 photos (top, left, right) -> 3D fruit.

  python infer.py --top top.jpg --left left.jpg --right right.jpg --out out/ [--ckpt checkpoints/last.pt]
  python infer.py --capture captures/00012 --out out/          # cam0/cam1/cam2.jpg from host_pi.py

Always writes the visual-hull mesh (hull_mesh.ply), the smooth fitted model (fruit_mesh.ply/.glb,
viewer.html: drag to rotate) and size/volume (stats.json).
With --ckpt it also writes the TriSplat Gaussians (gaussians.ply) and a turntable GIF.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

from trisplat import rig as R
from trisplat.hull import hull_mesh
from trisplat.segment import fruit_mask


def scaled(cam, w, h):
    if (cam.width, cam.height) == (w, h):
        return cam
    K = cam.K.copy()
    K[0] *= w / cam.width
    K[1] *= h / cam.height
    return R.Camera(K, cam.R, cam.t, w, h, cam.dist)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top")
    ap.add_argument("--left")
    ap.add_argument("--right")
    ap.add_argument("--capture", help="folder with cam0.jpg cam1.jpg cam2.jpg")
    ap.add_argument("--order", default="top,left,right", help="which view cam0,cam1,cam2 are")
    ap.add_argument("--rig", help="rig.json from tools/calibrate_rig.py (default: nominal printed arch)")
    ap.add_argument("--ckpt")
    ap.add_argument("--mask", default="auto", choices=["auto", "rembg", "belt"])
    ap.add_argument("--out", default="out")
    ap.add_argument("--hull-res", type=int, default=128)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if a.capture:
        names = a.order.split(",")
        paths = {n: os.path.join(a.capture, f"cam{i}.jpg") for i, n in enumerate(names)}
    else:
        paths = {"top": a.top, "left": a.left, "right": a.right}
    imgs = {n: np.asarray(Image.open(paths[n]).convert("RGB")) for n in R.VIEW_NAMES}
    rig = R.load_rig(a.rig) if a.rig else R.nominal_rig()
    if a.rig is None:
        print("WARNING: no --rig given, using the nominal camera poses of the printed arch (calibrate for accuracy)")
    cams = [scaled(rig[n], imgs[n].shape[1], imgs[n].shape[0]) for n in R.VIEW_NAMES]
    masks = [fruit_mask(imgs[n], a.mask) for n in R.VIEW_NAMES]
    for n, m in zip(R.VIEW_NAMES, masks):
        Image.fromarray((m * 255).astype(np.uint8)).save(os.path.join(a.out, f"mask_{n}.png"))

    # 1) visual hull (no learning): mesh + size, and a better fruit centre for the ROI crop
    mesh, stats = hull_mesh(cams, masks, [imgs[n] for n in R.VIEW_NAMES], res=a.hull_res)
    mesh.export(os.path.join(a.out, "hull_mesh.ply"))
    center = mesh.bounds.mean(0)
    stats["center_m"] = [round(float(c), 4) for c in center]
    print("hull:", stats)

    # 1b) smooth produce surface fitted to the 3 outlines (better shape than the blocky hull)
    from trisplat.fit import fruit_mesh
    from trisplat.hull import carve
    occ, lo, vox = carve(cams, masks, res=96)
    fmesh, fstats = fruit_mesh(cams, masks, [imgs[n] for n in R.VIEW_NAMES], occ, lo, vox)
    fmesh.export(os.path.join(a.out, "fruit_mesh.ply"))
    fmesh.export(os.path.join(a.out, "fruit_mesh.glb"))
    stats["fitted"] = fstats
    print("fitted surface:", fstats)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
    from make_viewer import write_viewer
    write_viewer([(fmesh, "Fitted 3D model", "Fitted from 3 photos: %s mm, %.0f cm3" % (fstats["axes_mm"], fstats["volume_cm3"]))],
                 os.path.join(a.out, "viewer.html"))

    # 2) TriSplat Gaussians
    if a.ckpt:
        from trisplat.export import save_gaussian_ply, turntable
        from trisplat.model import TriSplat
        dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
        cfg = ck["cfg"]
        model = TriSplat(cfg["dim"], cfg["n_depth"], cfg["backbone"]).to(dev).eval()
        model.load_state_dict(ck["model"])
        S = cfg["img_size"]
        ims, ms, rc = [], [], []
        for n, cam, m in zip(R.VIEW_NAMES, cams, masks):
            ims.append(R.crop_roi(imgs[n], cam, S, center) / 255.0)
            ms.append(R.crop_roi((m * 255).astype(np.uint8)[..., None].repeat(3, -1), cam, S, center)[..., :1] / 255.0)
            rc.append(R.roi_camera(cam, S, center))
        t = lambda x: torch.tensor(np.stack(x), dtype=torch.float32, device=dev).permute(0, 3, 1, 2)[None]
        K, w2c = R.cams_to_tensors(rc, dev)
        with torch.no_grad():
            g = model(t(ims), t(ms), K[None], w2c[None], torch.tensor(center, dtype=torch.float32, device=dev)[None])
        n = save_gaussian_ply(os.path.join(a.out, "gaussians.ply"), {k: v[0] for k, v in g.items()})
        turntable(g, center, os.path.join(a.out, "turntable.gif"))
        stats["n_gaussians"] = n
    with open(os.path.join(a.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
