"""Train TriSplat (3 views in -> novel views out).

Real data (OmniObject3D produce scans, downloaded on the GPU machine):
  python train.py --data omni --omni-root /tmp/omni --minutes 100 --batch 4
Procedural data (no download):
  python train.py --data synth --steps 30000
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from trisplat.model import TriSplat
from trisplat.render import render


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_loader(a, dev):
    if a.data == "omni":
        from trisplat.omni import OmniProduce, list_objects, split_ids
        train_ids, val_ids = split_ids(list_objects(a.omni_root))
        print(f"OmniObject3D: {len(train_ids)} training objects, {len(val_ids)} held-out potatoes")
        ds = OmniProduce(a.omni_root, train_ids, a.img_size, a.tgt_size, a.n_target, a.seed)
        dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, num_workers=a.workers, pin_memory=True,
                                         persistent_workers=a.workers > 0)
        return iter(dl), a.radius or 0.6 * 0.19 / 1.2
    from trisplat.synth import SyntheticProduce
    ds = SyntheticProduce(a.img_size, a.tgt_size, a.n_target, a.n_points, device=dev if dev.type == "cuda" else "cpu")
    rng = np.random.default_rng(a.seed)

    def gen():
        while True:
            ss = [ds.sample(rng) for _ in range(a.batch)]
            b = {k: torch.stack([s[k] for s in ss]) for k in ss[0] if torch.is_tensor(ss[0][k])}
            b["center"] = torch.tensor([0.0, 0.0, 0.04]).expand(a.batch, 3)
            yield b
    return gen(), a.radius or 0.075


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["omni", "synth"], default="omni")
    ap.add_argument("--omni-root", default="/tmp/omni")
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--minutes", type=float, default=0, help="stop after this many minutes (0 = use --steps)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--tgt-size", type=int, default=128)
    ap.add_argument("--n-target", type=int, default=6)
    ap.add_argument("--n-points", type=int, default=20000)
    ap.add_argument("--radius", type=float, default=0)
    ap.add_argument("--backbone", choices=["dino", "cnn"], default="dino")
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--n-depth", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    dev = pick_device(a.device)
    os.makedirs(a.out, exist_ok=True)
    loader, radius = make_loader(a, dev)
    cfg = {"dim": a.dim, "n_depth": a.n_depth, "backbone": a.backbone, "img_size": a.img_size, "radius": float(radius), "data": a.data}
    model = TriSplat(a.dim, a.n_depth, a.backbone, radius=radius).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    step = 0
    if a.resume:
        ck = torch.load(a.resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
    try:
        import lpips
        lp = lpips.LPIPS(net="vgg").to(dev).eval().requires_grad_(False)
    except Exception:  # noqa: BLE001
        lp = None
    budget = a.minutes * 60 if a.minutes else None
    print(f"device {dev}, trainable params {sum(p.numel() for p in params) / 1e6:.2f}M, lpips={'on' if lp else 'off'}, "
          f"budget={'%.0f min' % a.minutes if budget else '%d steps' % a.steps}", flush=True)
    t0 = time.time()
    model.train()
    ema = None

    def save(tag="last"):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": cfg},
                   os.path.join(a.out, f"{tag}.pt"))

    while True:
        elapsed = time.time() - t0
        if (budget and elapsed > budget) or (not budget and step >= a.steps):
            break
        frac = min(elapsed / budget, 1.0) if budget else step / a.steps
        lr = a.lr * min(1.0, (step + 1) / 500) * (0.5 * (1 + np.cos(np.pi * frac)) * 0.95 + 0.05)
        for g in opt.param_groups:
            g["lr"] = lr
        b = next(loader)
        b = {k: v.to(dev, non_blocking=True) for k, v in b.items() if torch.is_tensor(v)}
        g = model(b["ctx_img"], b["ctx_mask"], b["ctx_K"], b["ctx_w2c"], b["center"])
        rgb, alpha = render(g["means"], g["quats"], g["scales"], g["opacities"], g["colors"],
                            b["tgt_w2c"], b["tgt_K"], a.tgt_size, a.tgt_size)
        rgb = rgb.permute(0, 1, 4, 2, 3)
        alpha = alpha.permute(0, 1, 4, 2, 3)
        loss_rgb = F.mse_loss(rgb, b["tgt_img"])
        loss_a = F.mse_loss(alpha, b["tgt_mask"])
        loss = loss_rgb + 0.5 * loss_a
        if lp is not None and frac > 0.1:
            loss = loss + 0.05 * lp(rgb.flatten(0, 1) * 2 - 1, b["tgt_img"].flatten(0, 1) * 2 - 1).mean()
        if not torch.isfinite(loss):
            print("non-finite loss, skipping step", flush=True)
            opt.zero_grad(set_to_none=True)
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 0.5)
        opt.step()
        step += 1
        psnr = -10 * torch.log10(loss_rgb.detach().clamp(min=1e-10)).item()
        ema = psnr if ema is None else 0.98 * ema + 0.02 * psnr
        if step % 100 == 0 or step == 1:
            print(f"step {step:6d}  loss {loss.item():.4f}  psnr {psnr:5.2f} (avg {ema:5.2f})  mask {loss_a.item():.4f}  "
                  f"lr {lr:.1e}  {elapsed / 60:5.1f} min", flush=True)
        if step % 1000 == 0:
            save()
            from PIL import Image
            vis = torch.cat([b["tgt_img"][0], rgb[0].detach()], 2).clamp(0, 1)   # top: truth, bottom: prediction
            vis = torch.cat(list(vis), 2).permute(1, 2, 0).cpu().numpy()
            Image.fromarray((vis * 255).astype(np.uint8)).save(os.path.join(a.out, "preview_latest.png"))
    save()
    print(f"done: {step} steps in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
