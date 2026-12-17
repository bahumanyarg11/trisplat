"""Smooth produce surface fitted to the 3 silhouettes.

The visual hull of only 3 views is blocky and too big (it keeps every voxel no camera can rule
out). Fruit and potatoes are smooth, star-shaped blobs, so instead we fit
    r(d) = ellipsoid(a, b, c)(d) * exp( sum_k  c_k * m_k(d) )      (m_k = polynomials of degree <= 4)
around a centre, with a rotation, so that its soft-rendered outline matches each camera's mask,
it rests on the belt (lowest point at z = 0) and stays smooth. Initialised from the hull.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def fib_dirs(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], -1)


def _monomials(d, deg=5):
    x, y, z = d.unbind(-1)
    out = [x ** a * y ** b * z ** c for a in range(deg + 1) for b in range(deg + 1 - a)
           for c in range(deg + 1 - a - b) if a + b + c > 0]
    return torch.stack(out, -1)


def _axis_angle(w):
    th = w.norm() + 1e-9
    k = w / th
    Kx = torch.stack([torch.stack([0 * th, -k[2], k[1]]), torch.stack([k[2], 0 * th, -k[0]]),
                      torch.stack([-k[1], k[0], 0 * th])])
    return torch.eye(3) + torch.sin(th) * Kx + (1 - torch.cos(th)) * Kx @ Kx


SIG = 0.5


def fit_surface(cams, masks, occ, lo, vox, n_points=4000, iters=200, mask_scale=0.35, log=False):
    """cams/masks at full res; occ/lo/vox from hull.carve. Returns (verts [N,3] np, faces, dirs)."""
    torch.set_num_threads(4)
    pts = np.argwhere(occ) * vox + lo + vox / 2
    c0 = pts.mean(0)
    ev, evec = np.linalg.eigh(np.cov((pts - c0).T))
    evec = evec[:, ::-1]
    if np.linalg.det(evec) < 0:
        evec[:, 2] *= -1
    ax0 = np.sqrt(np.maximum(ev[::-1], 1e-8) * 5) * 0.9        # a bit inside the (too big) hull
    from scipy.spatial.transform import Rotation
    w0 = Rotation.from_matrix(evec).as_rotvec()
    # masks downsampled, cropped to the fruit area
    views = []
    for cam, m in zip(cams, masks):
        mt = torch.tensor(m, dtype=torch.float32)[None, None]
        h, w = int(m.shape[0] * mask_scale), int(m.shape[1] * mask_scale)
        md = F.interpolate(mt, (h, w), mode="area")[0, 0]
        ys, xs = torch.nonzero(md > 0.5, as_tuple=True)
        pad = 12
        y0, y1 = max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad, h)
        x0, x1 = max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad, w)
        gy, gx = torch.meshgrid(torch.arange(y0, y1), torch.arange(x0, x1), indexing="ij")
        K = torch.tensor(cam.K, dtype=torch.float32).clone()
        K[:2] *= mask_scale
        views.append({"K": K, "R": torch.tensor(cam.R, dtype=torch.float32), "t": torch.tensor(cam.t, dtype=torch.float32),
                      "pix": torch.stack([gx.flatten(), gy.flatten()], -1).float() + 0.5,
                      "target": md[y0:y1, x0:x1].flatten()})
    dirs_np = fib_dirs(n_points)
    dirs = torch.tensor(dirs_np, dtype=torch.float32)
    M = _monomials(dirs)
    center = torch.tensor(c0, dtype=torch.float32, requires_grad=True)
    log_ax = torch.tensor(np.log(ax0), dtype=torch.float32, requires_grad=True)
    w = torch.tensor(w0, dtype=torch.float32, requires_grad=True)
    coef = torch.zeros(M.shape[1], requires_grad=True)
    opt = torch.optim.Adam([{"params": [center], "lr": 1e-3}, {"params": [log_ax, w], "lr": 1e-2},
                            {"params": [coef], "lr": 1e-2}])
    spacing = math.sqrt(4 * math.pi / n_points)

    def surface():
        a = log_ax.exp()
        r_ell = 1.0 / torch.sqrt(((dirs / a) ** 2).sum(-1))
        r = r_ell * torch.exp(M @ coef)
        return center + (r[:, None] * dirs) @ _axis_angle(w).T, r

    for it in range(iters):
        X, r = surface()
        loss = 0
        for v in views:
            pc = X @ v["R"].T + v["t"]
            uv = pc @ v["K"].T
            u = uv[:, :2] / uv[:, 2:]
            sig = (SIG * v["K"][0, 0] * r.detach() * spacing / pc[:, 2].detach()).clamp(min=0.45)
            d2 = ((v["pix"][:, None] - u[None]) ** 2).sum(-1)
            alpha = 0.95 * torch.exp(-d2 / (2 * sig[None] ** 2))
            pred = 1 - torch.exp(torch.log1p(-alpha).sum(1))
            loss = loss + F.binary_cross_entropy(pred.clamp(1e-4, 1 - 1e-4), v["target"])
        zmin = X[:, 2].min()
        loss = loss + 0.5 * (zmin / 0.003) ** 2 + 1e-3 * (coef ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if log and it % 50 == 0:
            print(it, round(float(loss), 4), "zmin_mm", round(float(zmin) * 1000, 2), "axes_mm", (log_ax.exp() * 2000).detach().numpy().round(1))
    X, _ = surface()
    from scipy.spatial import ConvexHull
    faces = ConvexHull(dirs_np).simplices
    # orient faces outward
    tri = dirs_np[faces]
    flip = (np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) * tri.mean(1)).sum(1) < 0
    faces[flip] = faces[flip][:, ::-1]
    return X.detach().numpy().astype(np.float64), faces, dirs_np


def colour_vertices(verts, normals, cams, images, masks):
    fruit_px = np.concatenate([img[m > 0.5][:, :3] for img, m in zip(images, masks)])
    cols = np.tile(np.median(fruit_px, 0), (len(verts), 1)).astype(np.float64)
    acc = np.zeros(len(verts))
    blend = np.zeros((len(verts), 3))
    for cam, img, m in zip(cams, images, masks):
        view = cam.center[None] - verts
        view /= np.linalg.norm(view, axis=1, keepdims=True)
        score = (normals * view).sum(1)
        uv = (verts @ cam.R.T + cam.t) @ cam.K.T
        u = np.clip((uv[:, 0] / uv[:, 2]).astype(int), 0, img.shape[1] - 1)
        v = np.clip((uv[:, 1] / uv[:, 2]).astype(int), 0, img.shape[0] - 1)
        wgt = np.clip(score - 0.15, 0, None) ** 2 * (m[v, u] > 0.5)
        blend += wgt[:, None] * img[v, u, :3]
        acc += wgt
    seen = acc > 1e-6
    cols[seen] = blend[seen] / acc[seen, None]
    return cols, seen


def silhouette_area_ratio(verts, cams, masks):
    """Area of the projected surface outline / area of the mask, per camera."""
    from scipy.spatial import ConvexHull
    from skimage.draw import polygon
    out = []
    for cam, m in zip(cams, masks):
        uv = (verts @ cam.R.T + cam.t) @ cam.K.T
        u = uv[:, :2] / uv[:, 2:]
        hv = u[ConvexHull(u).vertices]
        rr, cc = polygon(hv[:, 1], hv[:, 0], m.shape)
        out.append(len(rr) / max((m > 0.5).sum(), 1))
    return np.array(out)


def calibrate_scale(verts, cams, masks, steps=3):
    """The soft outline used in the fit is slightly wide, so the fit ends a little small:
    scale about the centre until the hard outlines match the masks, keep it on the belt."""
    for _ in range(steps):
        ratio = silhouette_area_ratio(verts, cams, masks).mean()
        c = verts.mean(0)
        verts = c + (verts - c) / np.sqrt(ratio)
        verts[:, 2] -= verts[:, 2].min()
    return verts


def fruit_mesh(cams, masks, images, occ, lo, vox, **kw):
    import trimesh
    verts, faces, _ = fit_surface(cams, masks, occ, lo, vox, **kw)
    verts = calibrate_scale(verts, cams, masks)
    mesh = trimesh.Trimesh(verts, faces, process=False)
    cols, _ = colour_vertices(verts, mesh.vertex_normals, cams, images, masks)
    mesh.visual.vertex_colors = np.c_[cols, np.full(len(cols), 255)].astype(np.uint8)
    ext = verts.max(0) - verts.min(0)
    from numpy.linalg import eigh
    c = verts - verts.mean(0)
    _, ev = eigh(np.cov(c.T))
    proj = c @ ev
    axes = np.sort(proj.max(0) - proj.min(0))[::-1]
    stats = {"volume_cm3": float(abs(mesh.volume) * 1e6), "axes_mm": [round(float(x) * 1000, 1) for x in axes],
             "height_mm": round(float(verts[:, 2].max() * 1000), 1)}
    return mesh, stats
