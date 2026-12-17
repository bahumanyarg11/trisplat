"""Visual hull from the 3 silhouettes (no training needed): a watertight coloured mesh plus
volume and size, useful on its own for grading fruit by size."""
from __future__ import annotations

import numpy as np

from .rig import FRUIT_CENTER


def carve(cams, masks, center=FRUIT_CENTER, radius=0.075, res=128):
    """cams: list of Camera at the masks' resolution; masks: list of HxW float arrays.
    Returns occupancy grid [res,res,res] (bool), grid origin and voxel size."""
    lo = np.array(center) - radius
    lo[2] = max(lo[2], 0.0)                      # nothing below the belt
    hi = np.array(center) + radius
    vox = (hi - lo).max() / res
    ax = [lo[i] + (np.arange(res) + 0.5) * vox for i in range(3)]
    ax[2] = ax[2][ax[2] < hi[2]]
    X = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    occ = np.ones(len(X), bool)
    seen = np.zeros(len(X), int)
    for cam, m in zip(cams, masks):
        pc = X @ cam.R.T + cam.t
        uv = pc @ cam.K.T
        u = uv[:, 0] / uv[:, 2]
        v = uv[:, 1] / uv[:, 2]
        inside = (u >= 0) & (u < m.shape[1] - 1) & (v >= 0) & (v < m.shape[0] - 1) & (pc[:, 2] > 0)
        hit = np.zeros(len(X), bool)
        hit[inside] = m[v[inside].astype(int), u[inside].astype(int)] > 0.5
        occ &= hit | ~inside                     # cannot carve where the camera does not see
        seen += inside
    occ &= seen >= min(2, len(cams))             # and must be seen by at least 2 cameras
    occ = occ.reshape(res, res, len(ax[2]))
    try:                                         # keep the biggest blob (the fruit)
        from scipy import ndimage
        lab, n = ndimage.label(occ)
        if n > 1:
            occ = lab == (1 + int(np.argmax(ndimage.sum(occ, lab, range(1, n + 1)))))
    except ImportError:
        pass
    return occ, lo, vox


def hull_mesh(cams, masks, images, **kw):
    import trimesh
    from skimage.measure import marching_cubes
    occ, lo, vox = carve(cams, masks, **kw)
    if occ.sum() < 10:
        raise RuntimeError("visual hull is empty: check masks and calibration")
    vol = np.pad(occ.astype(np.float32), 1)
    verts, faces, normals, _ = marching_cubes(vol, 0.5)
    verts = (verts - 1) * vox + lo + vox / 2
    # colour each vertex from the camera that sees it most head-on
    fruit_px = np.concatenate([img[m > 0.5][:, :3] for img, m in zip(images, masks)])
    cols = np.tile(np.median(fruit_px, 0), (len(verts), 1))   # unseen parts: median fruit colour
    best = np.full(len(verts), 0.05)
    for cam, img, m in zip(cams, images, masks):
        view = cam.center[None] - verts
        view /= np.linalg.norm(view, axis=1, keepdims=True)
        score = (normals * view).sum(1)
        pc = verts @ cam.R.T + cam.t
        uv = pc @ cam.K.T
        u = np.clip((uv[:, 0] / uv[:, 2]).astype(int), 0, img.shape[1] - 1)
        v = np.clip((uv[:, 1] / uv[:, 2]).astype(int), 0, img.shape[0] - 1)
        on_fruit = m[v, u] > 0.5
        upd = (score > best) & on_fruit
        cols[upd] = img[v[upd], u[upd], :3]
        best[upd] = score[upd]
    mesh = trimesh.Trimesh(verts, faces[:, ::-1], vertex_colors=np.c_[cols, np.full(len(cols), 255)].astype(np.uint8))
    pts = np.argwhere(occ) * vox + lo
    ext = np.sort(2 * np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(pts.T)) * 5, 0)))[::-1]   # ellipsoid axes
    stats = {"volume_cm3": float(occ.sum() * vox ** 3 * 1e6),
             "mesh_volume_cm3": float(abs(mesh.volume) * 1e6) if mesh.is_watertight else None,
             "axes_mm": [round(float(e) * 1000, 1) for e in ext],
             "height_mm": round(float((pts[:, 2].max() + vox) * 1000), 1)}
    return mesh, stats
