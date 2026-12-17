"""Procedural fruit and potatoes as dense surface Gaussians, rendered from the 3-camera rig and
from random extra viewpoints. Gives unlimited (input views -> novel views) training pairs, the
way pixelSplat trains on (context -> target) pairs, without needing a scanned dataset.
"""
from __future__ import annotations

import math
import random

import numpy as np
import torch
from torch.utils.data import IterableDataset

from . import rig as R
from .render import render

# (name, radii range in metres (a, b, c), base RGB, colour jitter)
KINDS = [
    ("apple",  ((0.035, 0.045), (0.035, 0.045), (0.032, 0.042)), (0.70, 0.12, 0.10), 0.25),
    ("green_apple", ((0.034, 0.042), (0.034, 0.042), (0.031, 0.040)), (0.55, 0.75, 0.25), 0.15),
    ("orange", ((0.036, 0.046), (0.036, 0.046), (0.035, 0.045)), (0.95, 0.55, 0.10), 0.10),
    ("tomato", ((0.028, 0.040), (0.028, 0.040), (0.024, 0.034)), (0.85, 0.15, 0.08), 0.10),
    ("lemon",  ((0.026, 0.032), (0.036, 0.048), (0.026, 0.032)), (0.95, 0.85, 0.20), 0.10),
    ("mango",  ((0.034, 0.042), (0.050, 0.065), (0.030, 0.038)), (0.95, 0.70, 0.20), 0.25),
    ("potato", ((0.028, 0.040), (0.040, 0.060), (0.024, 0.034)), (0.66, 0.50, 0.32), 0.12),
]


def _fib_dirs(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], -1)


def _smooth_noise(dirs, rng, n_waves=6, amp=1.0):
    out = np.zeros(len(dirs))
    for _ in range(n_waves):
        k = rng.normal(size=3) * rng.uniform(1.0, 4.0)
        out += np.sin(dirs @ k + rng.uniform(0, 2 * math.pi)) / n_waves
    return out * amp


def make_produce(n_points=20000, seed=None, kind=None):
    with np.errstate(all="ignore"):   # macOS Accelerate emits spurious matmul warnings
        return _make_produce(n_points, seed, kind)


def _make_produce(n_points=20000, seed=None, kind=None):
    """Returns a dict of surface Gaussians (numpy) for one random fruit/potato centred at the origin,
    sitting on z = -c (so the caller can put it on the belt)."""
    rng = np.random.default_rng(seed)
    name, radii, base, jit = KINDS[rng.integers(len(KINDS))] if kind is None else next(k for k in KINDS if k[0] == kind)
    a, b, c = (rng.uniform(*r) for r in radii)
    d = _fib_dirs(n_points)
    if name == "potato":                                      # lumpy, slightly bent, with eye pits
        r = 1 + 0.10 * _smooth_noise(d, rng, 10, 2.0) + 0.04 * _smooth_noise(d * 2.5, rng, 12, 2.0)
        eyes = [rng.normal(size=3) for _ in range(rng.integers(6, 12))]
        eyes = [e / np.linalg.norm(e) for e in eyes]
        for e in eyes:
            r -= 0.05 * np.exp(-(1 - d @ e) / 0.0035)
    else:
        r = 1 + _smooth_noise(d, rng, 8, 0.06) * 0.33
        eyes = []
    if name in ("apple", "green_apple"):                      # dimples at stem and calyx
        r -= 0.12 * np.exp(-((1 - np.abs(d[:, 2])) / 0.05))
    pts = d * r[:, None] * np.array([a, b, c])
    if name == "potato":                                      # gentle kidney bend
        pts[:, 2] += rng.uniform(-0.25, 0.25) * (pts[:, 1] / b) ** 2 * c
    yaw = rng.uniform(0, 2 * math.pi)
    Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    pts = pts @ Rz.T
    # colour: base + jitter + smooth variation + blush + spots (bruises / rot / potato eyes)
    col = np.clip(np.array(base) * rng.uniform(0.75, 1.15) + rng.normal(0, jit * 0.25, 3), 0.02, 1.0)
    shade = 1 + 0.25 * _smooth_noise(d, rng, 6)
    rgb = np.clip(col[None] * shade[:, None], 0, 1)
    if name in ("apple", "mango") and rng.random() < 0.7:
        blush = np.clip(_smooth_noise(d, rng, 3, 2.0), 0, 1)[:, None]
        rgb = rgb * (1 - 0.6 * blush) + np.array([0.75, 0.10, 0.08]) * 0.6 * blush
    n_spots = rng.integers(0, 4) if name != "potato" else rng.integers(4, 12)
    for _ in range(n_spots):
        cdir = rng.normal(size=3)
        cdir /= np.linalg.norm(cdir)
        size = rng.uniform(0.05, 0.25) if name != "potato" else rng.uniform(0.02, 0.06)
        w = np.exp(-(1 - d @ cdir) / (size ** 2 / 2))[:, None]
        dark = np.array([0.25, 0.15, 0.08]) * rng.uniform(0.5, 1.2)
        rgb = rgb * (1 - 0.85 * w) + dark * 0.85 * w
    if name == "potato":                                      # russet skin: speckles, patches, dark eyes
        rgb = rgb * (1 + 0.18 * _smooth_noise(d * 6, rng, 16, 2.0))[:, None]
        speck = (rng.random(len(d)) < 0.08)[:, None]
        rgb = np.where(speck, rgb * rng.uniform(0.55, 0.8), rgb)
        for e in eyes:
            w = np.exp(-(1 - d @ e) / 0.0025)[:, None]
            rgb = rgb * (1 - 0.7 * w) + np.array([0.22, 0.14, 0.08]) * 0.7 * w
    rgb = np.clip(rgb + rng.normal(0, 0.02, rgb.shape), 0, 1)
    # bake soft lighting (top LED strip + some fill) so photos have shading like the real rig
    try:
        import trimesh
        from scipy.spatial import ConvexHull
        nrm = trimesh.Trimesh(pts, ConvexHull(d).simplices, process=False).vertex_normals
        nrm = nrm * np.sign((nrm * (pts - pts.mean(0))).sum(1, keepdims=True) + 1e-9)
        L = np.array([0.3, -0.4, 0.87])
        lam = np.clip(nrm @ (L / np.linalg.norm(L)), 0, 1)
        rgb = np.clip(rgb * (0.45 + 0.65 * lam)[:, None], 0, 1)
    except ImportError:
        pass
    area = 4 * math.pi * ((a * b) ** 1.6 + (a * c) ** 1.6 + (b * c) ** 1.6) / 3 ** (1 / 1.6)
    s = 1.6 * math.sqrt(area / n_points)   # enough overlap that the skin is opaque
    zmin = pts[:, 2].min()
    return {"means": pts - np.array([0, 0, zmin]), "rgb": rgb, "scale": s, "kind": name,
            "size": (2 * a, 2 * b, 2 * c)}


def random_view(center, rng, dist=(0.17, 0.26), elev=(15, 85)):
    el = math.radians(rng.uniform(*elev))
    az = rng.uniform(0, 2 * math.pi)
    dd = rng.uniform(*dist)
    eye = center + dd * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    Rm, t = R.look_at(eye, center)
    return R.Camera(np.eye(3), Rm, t, 0, 0)


def _jitter_cam(cam, rng, pos=0.006, ang=3.0):
    eye = cam.center + rng.normal(0, pos, 3)
    Rm, t = R.look_at(eye, R.FRUIT_CENTER + rng.normal(0, 0.008, 3))
    a = np.radians(rng.normal(0, ang / 3))
    roll = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    Rm = roll @ Rm
    return R.Camera(cam.K.copy(), Rm, -Rm @ eye, cam.width, cam.height)


def belt_background(size, rng):
    base = np.array([0.10, 0.45, 0.35]) + rng.normal(0, 0.08, 3)
    if rng.random() < 0.3:
        base = rng.uniform(0.05, 0.6, 3)
    img = base[None, None] + rng.normal(0, 0.03, (size, size, 3))
    return np.clip(img, 0, 1).astype(np.float32)


class SyntheticProduce(IterableDataset):
    """Yields dicts with 3 context views (top, left, right) and `n_target` extra views."""

    def __init__(self, img_size=224, tgt_size=128, n_target=4, n_points=20000, device="cpu", seed=0):
        self.img_size, self.tgt_size, self.n_target = img_size, tgt_size, n_target
        self.n_points, self.device, self.seed = n_points, device, seed
        self.rig = R.nominal_rig()

    def sample(self, rng):
        obj = make_produce(self.n_points, seed=int(rng.integers(1 << 31)))
        offset = np.array([rng.normal(0, 0.012), rng.normal(0, 0.012), 0.0])
        means = obj["means"] + offset
        center = R.FRUIT_CENTER
        ctx = [R.roi_camera(_jitter_cam(self.rig[n], rng), self.img_size) for n in R.VIEW_NAMES]
        tgt = []
        for _ in range(self.n_target):
            cam = random_view(center + rng.normal(0, 0.005, 3), rng)
            cam.K = R.intrinsics_from_hfov(1000, 1000, 60)
            cam.width = cam.height = 1000
            tgt.append(R.roi_camera(cam, self.tgt_size))
        tgt += [R.roi_camera(c, self.tgt_size, center) for c in ctx]   # the 3 input views too
        dev = self.device
        m = torch.tensor(means, dtype=torch.float32, device=dev)[None]
        n = m.shape[1]
        q = torch.tensor([1.0, 0, 0, 0], device=dev).repeat(1, n, 1)
        s = torch.full((1, n, 3), obj["scale"], device=dev)
        o = torch.ones(1, n, device=dev)
        c = torch.tensor(obj["rgb"], dtype=torch.float32, device=dev)[None]
        Kc, Wc = R.cams_to_tensors(ctx, dev)
        with torch.no_grad():
            rgb_c, a_c = render(m, q, s, o, c, Wc[None], Kc[None], self.img_size, self.img_size)
            Kt, Wt = R.cams_to_tensors(tgt, dev)
            # target cameras are ROI cameras at tgt_size already
            rgb_t, a_t = render(m, q, s, o, c, Wt[None], Kt[None], self.tgt_size, self.tgt_size)
        bgs = torch.tensor(np.stack([belt_background(self.img_size, rng) for _ in range(3)]), device=dev)
        ctx_img = rgb_c[0] + (1 - a_c[0]) * bgs
        return {"ctx_img": ctx_img.permute(0, 3, 1, 2).cpu(), "ctx_mask": a_c[0].permute(0, 3, 1, 2).cpu(),
                "ctx_K": Kc.cpu(), "ctx_w2c": Wc.cpu(),
                "tgt_img": rgb_t[0].permute(0, 3, 1, 2).cpu(), "tgt_mask": a_t[0].permute(0, 3, 1, 2).cpu(),
                "tgt_K": Kt.cpu(), "tgt_w2c": Wt.cpu(), "kind": obj["kind"]}

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + (info.id if info else 0) * 9973 + random.randint(0, 1 << 20))
        while True:
            yield self.sample(rng)
