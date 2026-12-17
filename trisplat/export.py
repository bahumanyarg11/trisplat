"""Save Gaussians as a standard 3DGS .ply (opens in SuperSplat, antimatter15/splat, gsplat viewers)
and render a turntable GIF."""
from __future__ import annotations

import math

import numpy as np
import torch

SH_C0 = 0.28209479177387814


def save_gaussian_ply(path, g, min_opacity=0.02):
    keep = g["opacities"] > min_opacity
    xyz = g["means"][keep].detach().cpu().numpy()
    rgb = g["colors"][keep].detach().cpu().numpy()
    op = g["opacities"][keep].detach().cpu().numpy().clip(1e-4, 1 - 1e-4)
    sc = g["scales"][keep].detach().cpu().numpy().clip(1e-7)
    q = g["quats"][keep].detach().cpu().numpy()
    fields = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
              "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    data = np.concatenate([xyz, np.zeros_like(xyz), (rgb - 0.5) / SH_C0, np.log(op / (1 - op))[:, None],
                           np.log(sc), q], 1).astype(np.float32)
    header = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(data)
    header += "".join("property float %s\n" % f for f in fields) + "end_header\n"
    with open(path, "wb") as f:
        f.write(header.encode())
        f.write(data.tobytes())
    return len(data)


def turntable(g, center, path, size=256, frames=36, dist=0.22, elev=35, fov=40):
    from PIL import Image
    from .render import render
    from .rig import Camera, intrinsics_from_hfov, look_at
    K = intrinsics_from_hfov(size, size, fov)
    imgs = []
    dev = g["means"].device
    for k in range(frames):
        az = 2 * math.pi * k / frames
        el = math.radians(elev)
        eye = np.asarray(center) + dist * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        R, t = look_at(eye, center)
        w2c = torch.eye(4, device=dev)
        w2c[:3, :3] = torch.tensor(R, dtype=torch.float32)
        w2c[:3, 3] = torch.tensor(t, dtype=torch.float32)
        Kt = torch.tensor(K, dtype=torch.float32, device=dev)
        with torch.no_grad():
            rgb, _ = render(g["means"], g["quats"], g["scales"], g["opacities"], g["colors"],
                            w2c[None, None], Kt[None, None], size, size, bg=torch.ones(3, device=dev))
        imgs.append(Image.fromarray((rgb[0, 0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)))
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=80, loop=0)
