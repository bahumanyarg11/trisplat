"""Turn a predicted 3DGS .ply into a solid, coloured mesh (for viewing / measuring).

Each Gaussian is splatted into a density grid (weighted by opacity), the grid is smoothed,
and marching cubes extracts the surface; vertex colours come from nearby Gaussians.
  python tools/gaussians_to_mesh.py results/*/gaussians.ply --viewer results/viewer_mesh.html
"""
import argparse
import os
import sys

import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure

SH_C0 = 0.28209479177387814


def read_gaussians(path):
    with open(path, "rb") as f:
        head = b""
        while not head.endswith(b"end_header\n"):
            head += f.readline()
        n = int([l for l in head.split(b"\n") if l.startswith(b"element vertex")][0].split()[-1])
        d = np.frombuffer(f.read(), np.float32)[: n * 17].reshape(n, 17)
    xyz, rgb = d[:, :3], np.clip(d[:, 6:9] * SH_C0 + 0.5, 0, 1)
    op, sc = 1 / (1 + np.exp(-d[:, 9])), np.exp(d[:, 10:13])
    return xyz, rgb, op, sc


def gaussians_to_mesh(xyz, rgb, op, sc, res=96, level=0.35):
    keep = op > 0.05
    xyz, rgb, op, sc = xyz[keep], rgb[keep], op[keep], sc[keep]
    c = np.median(xyz, 0)
    r = np.percentile(np.linalg.norm(xyz - c, axis=1), 99) * 1.25
    lo, vox = c - r, 2 * r / res
    grid = np.zeros((res, res, res), np.float32)
    ijk = np.clip(((xyz - lo) / vox).astype(int), 0, res - 1)
    np.add.at(grid, tuple(ijk.T), op)
    sigma = max(1.0, float(np.median(sc.max(1))) / vox * 1.5)
    grid = ndimage.gaussian_filter(grid, sigma)
    grid /= np.percentile(grid[grid > 0], 90)
    solid = ndimage.binary_fill_holes(grid > level)
    lab, n = ndimage.label(solid)
    if n > 1:
        solid = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    field = ndimage.gaussian_filter(solid.astype(np.float32), 1.2)
    v, f, _, _ = measure.marching_cubes(np.pad(field, 1), 0.5)
    v = (v - 1) * vox + lo
    mesh = trimesh.Trimesh(v, f[:, ::-1], process=True)
    trimesh.smoothing.filter_taubin(mesh, iterations=10)
    if mesh.volume < 0:
        mesh.invert()
    d, idx = cKDTree(xyz).query(mesh.vertices, k=8)
    w = op[idx] / (d + 1e-4)
    col = (rgb[idx] * w[..., None]).sum(1) / w.sum(1, keepdims=True)
    mesh.visual.vertex_colors = np.c_[(col * 255).astype(np.uint8), np.full(len(col), 255, np.uint8)]
    return mesh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plys", nargs="+")
    ap.add_argument("--viewer", default=None)
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from make_viewer import write_viewer
    models = []
    for p in a.plys:
        name = os.path.basename(os.path.dirname(p)) or os.path.splitext(os.path.basename(p))[0]
        mesh = gaussians_to_mesh(*read_gaussians(p))
        out = os.path.join(os.path.dirname(p), "mesh.glb")
        mesh.export(out)
        ext = np.sort(mesh.bounding_box_oriented.primitive.extents)[::-1] / mesh.scale * mesh.scale
        print(f"{name}: {len(mesh.faces)} faces -> {out}")
        models.append((mesh, name, name))
    if a.viewer:
        write_viewer(models, a.viewer, "TriSplat: potatoes rebuilt from 3 photos")


if __name__ == "__main__":
    main()
