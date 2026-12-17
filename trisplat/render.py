"""Differentiable Gaussian splatting renderer.

Uses gsplat (CUDA) when available; otherwise a small pure-PyTorch EWA splatter that works on
CPU / Apple MPS for tests and small images.
Quaternions are (w, x, y, z). All tensors are batched: means [B,N,3], w2c [B,V,4,4], K [B,V,3,3].
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

try:  # pragma: no cover - only on CUDA machines
    from gsplat import rasterization as _gs_rasterization
except Exception:  # noqa: BLE001
    _gs_rasterization = None


def quat_to_rot(q):
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


def _render_one_torch(means, quats, scales, opac, colors, w2c, K, H, W, bg, pix_chunk=8192):
    R, t = w2c[:3, :3], w2c[:3, 3]
    pc = means @ R.T + t
    z = pc[:, 2].clamp(min=1e-4)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u = fx * pc[:, 0] / z + cx
    v = fy * pc[:, 1] / z + cy
    Rq = quat_to_rot(quats)
    M = Rq * scales[:, None, :]
    cov_cam = R @ (M @ M.transpose(1, 2)) @ R.T
    J = torch.zeros(means.shape[0], 2, 3, device=means.device, dtype=means.dtype)
    J[:, 0, 0] = fx / z
    J[:, 0, 2] = -fx * pc[:, 0] / z ** 2
    J[:, 1, 1] = fy / z
    J[:, 1, 2] = -fy * pc[:, 1] / z ** 2
    cov2 = J @ cov_cam @ J.transpose(1, 2) + 0.3 * torch.eye(2, device=means.device)
    a, b, c = cov2[:, 0, 0], cov2[:, 0, 1], cov2[:, 1, 1]
    det = (a * c - b * b).clamp(min=1e-8)
    ia, ib, ic = c / det, -b / det, a / det
    valid = (pc[:, 2] > 1e-3).float()
    order = torch.argsort(pc[:, 2])
    u, v, ia, ib, ic = u[order], v[order], ia[order], ib[order], ic[order]
    op, col = (opac * valid)[order], colors[order]
    ys, xs = torch.meshgrid(torch.arange(H, device=means.device), torch.arange(W, device=means.device), indexing="ij")
    pix = torch.stack([xs.reshape(-1), ys.reshape(-1)], -1).float() + 0.5
    out_rgb, out_a = [], []
    for s in range(0, pix.shape[0], pix_chunk):
        p = pix[s:s + pix_chunk]
        dx = p[None, :, 0] - u[:, None]
        dy = p[None, :, 1] - v[:, None]
        power = -0.5 * (ia[:, None] * dx * dx + 2 * ib[:, None] * dx * dy + ic[:, None] * dy * dy)
        alpha = (op[:, None] * torch.exp(power.clamp(max=0))).clamp(max=0.99)
        T = torch.cumprod(torch.cat([torch.ones_like(alpha[:1]), 1 - alpha[:-1]], 0), 0)
        w = alpha * T
        acc = w.sum(0)
        out_rgb.append(w.T @ col + (1 - acc)[:, None] * bg)
        out_a.append(acc)
    return torch.cat(out_rgb).reshape(H, W, 3), torch.cat(out_a).reshape(H, W, 1)


def render(means, quats, scales, opacities, colors, w2c, K, H, W, bg=None, backend="auto"):
    """Returns rgb [B,V,H,W,3] and alpha [B,V,H,W,1]."""
    B, V = w2c.shape[:2]
    if bg is None:
        bg = torch.zeros(3, device=means.device)
    use_gs = _gs_rasterization is not None and means.is_cuda and backend in ("auto", "gsplat")
    if use_gs:
        # one call per sample with unbatched inputs: [N,..] Gaussians, [V,4,4] / [V,3,3] cameras.
        # This form is accepted by every gsplat 1.x release (batched layouts changed between versions).
        rgbs, alphas = [], []
        for i in range(B):
            r, a, _ = _gs_rasterization(
                means[i].contiguous(), F.normalize(quats[i], dim=-1).contiguous(), scales[i].contiguous(),
                opacities[i].contiguous(), colors[i].contiguous(), w2c[i].contiguous(), K[i].contiguous(), W, H)
            r = r + (1 - a) * bg.reshape(1, 1, 1, 3)   # composite background here (gsplat's shape checks vary by version)
            rgbs.append(r)
            alphas.append(a)
        return torch.stack(rgbs), torch.stack(alphas)
    rgbs, alphas = [], []
    for b in range(B):
        for v in range(V):
            r, a = _render_one_torch(means[b], quats[b], scales[b], opacities[b], colors[b],
                                     w2c[b, v], K[b, v], H, W, bg)
            rgbs.append(r)
            alphas.append(a)
    return (torch.stack(rgbs).reshape(B, V, H, W, 3), torch.stack(alphas).reshape(B, V, H, W, 1))
