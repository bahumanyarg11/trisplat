"""Evaluate a trained TriSplat on held-out OmniObject3D potatoes (3 views in, 13 views checked).

Writes, per potato: comparison.png (top: real views, bottom: predicted), gaussians.ply,
turntable.gif; plus viewer.html (rotate the predicted 3D potatoes) and metrics.json.
  python tools/eval_omni.py --ckpt checkpoints/last.pt --omni-root /tmp/omni --out results
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from make_viewer import pack_points, write_viewer  # noqa: E402
from trisplat.export import save_gaussian_ply, turntable  # noqa: E402
from trisplat.model import TriSplat  # noqa: E402
from trisplat.omni import list_objects, make_sample, split_ids  # noqa: E402
from trisplat.render import render  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--omni-root", default="/tmp/omni")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--size", type=int, default=256)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    cfg = ck["cfg"]
    model = TriSplat(cfg["dim"], cfg["n_depth"], cfg["backbone"], radius=cfg["radius"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    _, val = split_ids(list_objects(a.omni_root))
    os.makedirs(a.out, exist_ok=True)
    from PIL import Image
    metrics, viewer = {}, []
    rng = np.random.default_rng(0)
    for oid in val[:a.n]:
        s = make_sample(a.omni_root, oid, rng, cfg["img_size"], a.size, all_targets=True)
        b = {k: v[None].to(dev) for k, v in s.items() if torch.is_tensor(v)}
        with torch.no_grad():
            g = model(b["ctx_img"], b["ctx_mask"], b["ctx_K"], b["ctx_w2c"], b["center"], sample_depth=False)
            rgb, alpha = render(g["means"], g["quats"], g["scales"], g["opacities"], g["colors"],
                                b["tgt_w2c"], b["tgt_K"], a.size, a.size)
        pred = rgb[0].permute(0, 3, 1, 2).clamp(0, 1)
        gt = b["tgt_img"][0]
        mse = ((pred - gt) ** 2).mean((1, 2, 3))
        psnr = float((-10 * torch.log10(mse.clamp(min=1e-10))).mean())
        iou = float(((alpha[0].permute(0, 3, 1, 2) > 0.5) & (b["tgt_mask"][0] > 0.5)).sum() /
                    ((alpha[0].permute(0, 3, 1, 2) > 0.5) | (b["tgt_mask"][0] > 0.5)).sum().clamp(min=1))
        metrics[oid] = {"psnr_novel_views": round(psnr, 2), "silhouette_iou": round(iou, 3)}
        print(oid, metrics[oid], flush=True)
        d = os.path.join(a.out, oid)
        os.makedirs(d, exist_ok=True)
        ctx = torch.nn.functional.interpolate(b["ctx_img"][0], (a.size, a.size))
        k = min(6, gt.shape[0])
        row = lambda x: torch.cat(list(x), 2)
        top = torch.cat([row(ctx), row(gt[:k])], 2)
        bot = torch.cat([torch.ones_like(row(ctx)), row(pred[:k])], 2)
        grid = torch.cat([top, bot], 1).permute(1, 2, 0).cpu().numpy()
        Image.fromarray((grid * 255).astype(np.uint8)).save(os.path.join(d, "comparison.png"))
        gb = {k2: v[0] for k2, v in g.items()}
        save_gaussian_ply(os.path.join(d, "gaussians.ply"), gb)
        turntable(g, np.zeros(3), os.path.join(d, "turntable.gif"), dist=0.2)
        op = gb["opacities"].reshape(-1).cpu().numpy()
        keep = op > 0.3
        if keep.sum() < 500:   # weak model: show the most opaque 20% instead of nothing
            keep = op >= np.quantile(op, 0.8)
        viewer.append((pack_points(gb["means"].cpu().numpy()[keep], gb["colors"].cpu().numpy()[keep], oid,
                                   f"{oid}: predicted from 3 views. PSNR on 13 unseen views {psnr:.1f} dB, outline IoU {iou:.2f}"), None, None))
    write_viewer(viewer, os.path.join(a.out, "viewer.html"), "TriSplat: potatoes from 3 views")
    summary = {"mean_psnr": round(float(np.mean([m["psnr_novel_views"] for m in metrics.values()])), 2),
               "mean_iou": round(float(np.mean([m["silhouette_iou"] for m in metrics.values()])), 3), "objects": metrics,
               "train_steps": ck["step"]}
    json.dump(summary, open(os.path.join(a.out, "metrics.json"), "w"), indent=2)
    print("summary", summary["mean_psnr"], summary["mean_iou"])


if __name__ == "__main__":
    main()
