"""TriSplat: a pixelSplat-style feed-forward model for 3 calibrated views (top, left, right).

Same recipe as pixelSplat (Charatan et al., CVPR 2024), adapted to 3 wide-baseline views of one
small object:
  1. Backbone: a small CNN (stride 4) + a frozen-or-finetuned DINOv2 ViT (pretrained), summed,
     exactly like pixelSplat's ResNet + DINO features.
  2. Epipolar cross-view attention: every pixel samples the features of the OTHER views along its
     epipolar line at D depth candidates and attends over them (pixelSplat's epipolar transformer).
     The attention scores also form a plane-sweep cost volume.
  3. Probabilistic depth: per pixel a distribution over D depth bins. During training a depth is
     SAMPLED and the Gaussian's opacity is set to that bin's probability, so gradients reach the
     distribution (pixelSplat's key trick). At test time the most likely bin is used.
  4. Heads predict a sub-bin depth offset, 3D scale, rotation, colour and an opacity factor.
     One Gaussian per feature pixel per view; background pixels are removed with the fruit mask.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1), nn.GroupNorm(8, o), nn.GELU())


class CNNEncoder(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.net = nn.Sequential(conv(3, 32, 2), conv(32, 32), conv(32, dim, 2), conv(dim, dim), conv(dim, dim))

    def forward(self, x):
        return self.net(x)


class DinoEncoder(nn.Module):
    """Pretrained DINOv2 (torch.hub, facebookresearch/dinov2). Patch 14 -> upsampled to stride 4."""

    def __init__(self, dim=64, name="dinov2_vits14", freeze=True):
        super().__init__()
        self.vit = torch.hub.load("facebookresearch/dinov2", name)
        self.freeze = freeze
        if freeze:
            self.vit.requires_grad_(False)
        self.proj = nn.Conv2d(self.vit.embed_dim, dim, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x, out_hw):
        h, w = (x.shape[-2] // 14) * 14, (x.shape[-1] // 14) * 14
        x = F.interpolate((x - self.mean) / self.std, (h, w), mode="bilinear", align_corners=False)
        with torch.set_grad_enabled(not self.freeze and torch.is_grad_enabled()):
            tok = self.vit.forward_features(x)["x_norm_patchtokens"]
        tok = tok.transpose(1, 2).reshape(x.shape[0], -1, h // 14, w // 14)
        return F.interpolate(self.proj(tok), out_hw, mode="bilinear", align_corners=False)


def pixel_rays(K, c2w, h, w, img_hw):
    """Ray origins/directions (z-depth units, i.e. direction has camera-z = 1) for a h x w grid
    covering an image of size img_hw. K: [B,V,3,3] for the full image; c2w: [B,V,4,4]."""
    H, W = img_hw
    dev = K.device
    ys, xs = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
    u = (xs.float() + 0.5) * (W / w)
    v = (ys.float() + 0.5) * (H / h)
    pix = torch.stack([u, v, torch.ones_like(u)], -1).reshape(1, 1, -1, 3)
    d_cam = pix @ torch.linalg.inv(K).transpose(-1, -2)            # [B,V,P,3], z = 1
    d_world = d_cam @ c2w[..., :3, :3].transpose(-1, -2)
    o = c2w[..., :3, 3][:, :, None].expand_as(d_world)
    return o, d_world


class EpipolarAttention(nn.Module):
    def __init__(self, dim=64, n_depth=32, heads=4):
        super().__init__()
        self.dim, self.D, self.heads = dim, n_depth, heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.depth_pe = nn.Linear(16, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, feats, K, w2c, near, far, img_hw):
        """feats [B,V,C,h,w]. Returns updated feats and a cost volume [B,V,D,h,w]."""
        B, V, C, h, w = feats.shape
        D = self.D
        c2w = torch.linalg.inv(w2c)
        o, d = pixel_rays(K, c2w, h, w, img_hw)                     # [B,V,P,3]
        tt = torch.linspace(0, 1, D, device=feats.device)
        depths = near[..., None] + (far - near)[..., None] * tt       # [B,V,D]
        pts = o[:, :, :, None] + d[:, :, :, None] * depths[:, :, None, :, None]   # [B,V,P,D,3]
        freqs = 2.0 ** torch.arange(8, device=feats.device) * math.pi
        pe = torch.cat([torch.sin(tt[:, None] * freqs), torch.cos(tt[:, None] * freqs)], -1)
        pe = self.depth_pe(pe)                                       # [D,C]
        f_flat = feats.flatten(3).transpose(2, 3)                    # [B,V,P,C]
        q = self.q(f_flat)
        H, W = img_hw
        out_v, cost = [], []
        for i in range(V):
            keys, vals, valid = [], [], []
            for j in range(V):
                if j == i:
                    continue
                Xc = pts[:, i] @ w2c[:, j, :3, :3].transpose(-1, -2)[:, None] + w2c[:, j, :3, 3][:, None, None]
                uvw = Xc @ K[:, j].transpose(-1, -2)[:, None]
                z = uvw[..., 2:].clamp(min=1e-4)
                uv = uvw[..., :2] / z
                grid = torch.stack([uv[..., 0] / W * 2 - 1, uv[..., 1] / H * 2 - 1], -1)   # [B,P,D,2]
                ok = ((grid.abs() <= 1).all(-1) & (Xc[..., 2] > 1e-3)).float()           # [B,P,D]
                samp = F.grid_sample(feats[:, j], grid, align_corners=False)               # [B,C,P,D]
                samp = samp.permute(0, 2, 3, 1)                                            # [B,P,D,C]
                keys.append(self.k(samp) + pe)
                vals.append(self.v(samp) + pe)
                valid.append(ok)
            k, v, ok = torch.stack(keys, 1), torch.stack(vals, 1), torch.stack(valid, 1)  # [B,V-1,P,D,*]
            hd = C // self.heads
            qi = q[:, i].reshape(B, 1, -1, 1, self.heads, hd)
            kk = k.reshape(*k.shape[:4], self.heads, hd)
            vv = v.reshape(*v.shape[:4], self.heads, hd)
            score = (qi * kk).sum(-1) / math.sqrt(hd)                  # [B,V-1,P,D,heads]
            score = score.masked_fill(ok[..., None] == 0, -1e4)
            attn = score.softmax(3)
            agg = (attn[..., None] * vv).sum(3)                          # [B,V-1,P,heads,hd]
            n_ok = ok.amax(3).sum(1).clamp(min=1)[..., None, None]       # views that see this ray
            agg = (agg * ok.amax(3)[..., None, None]).sum(1) / n_ok      # mean over other views
            out_v.append(self.o(agg.reshape(B, -1, C)))
            cs = (score.mean(-1) * ok).sum(1) / ok.sum(1).clamp(min=1)   # [B,P,D]
            cost.append(cs)
        upd = torch.stack(out_v, 1)                                      # [B,V,P,C]
        feats = self.norm(f_flat + upd).transpose(2, 3).reshape(B, V, C, h, w)
        cost = torch.stack(cost, 1).transpose(2, 3).reshape(B, V, D, h, w)
        return feats, cost, depths


class TriSplat(nn.Module):
    def __init__(self, dim=64, n_depth=32, backbone="dino", n_attn=2, radius=0.075):
        super().__init__()
        self.D, self.radius = n_depth, radius
        self.cnn = CNNEncoder(dim)
        self.dino = DinoEncoder(dim) if backbone == "dino" else None
        self.attn = nn.ModuleList([EpipolarAttention(dim, n_depth) for _ in range(n_attn)])
        self.depth_head = nn.Sequential(conv(dim + n_depth, dim), nn.Conv2d(dim, n_depth, 3, 1, 1))
        self.gauss_head = nn.Sequential(conv(dim + 3, dim), conv(dim, dim), nn.Conv2d(dim, 1 + 3 + 4 + 3 + 1, 1))

    def forward(self, img, mask, K, w2c, center, sample_depth=None, radius=None):
        """img [B,V,3,H,W] in 0..1, mask [B,V,1,H,W], K [B,V,3,3], w2c [B,V,4,4], center [B,3].
        Returns a dict of Gaussians: means [B,N,3], quats, scales, opacities [B,N], colors."""
        B, V, _, H, W = img.shape
        x = img.flatten(0, 1)
        f = self.cnn(x)
        h, w = f.shape[-2:]
        if self.dino is not None:
            f = f + self.dino(x, (h, w))
        f = f.reshape(B, V, -1, h, w)
        cam_c = torch.linalg.inv(w2c)[..., :3, 3]
        dist = (cam_c - center[:, None]).norm(dim=-1)
        r = self.radius if radius is None else radius
        near, far = (dist - r).clamp(min=1e-3), dist + r
        cost = 0
        for layer in self.attn:
            f, c, depths = layer(f, K, w2c, near, far, (H, W))
            cost = cost + c
        f2 = f.flatten(0, 1)
        logits = self.depth_head(torch.cat([f2, cost.flatten(0, 1)], 1))      # [BV,D,h,w]
        prob = logits.softmax(1)
        if sample_depth is None:
            sample_depth = self.training
        if sample_depth:
            idx = torch.distributions.Categorical(probs=prob.permute(0, 2, 3, 1)).sample()[:, None]
        else:
            idx = prob.argmax(1, keepdim=True)
        p_sel = prob.gather(1, idx)                                             # [BV,1,h,w]
        img_lo = F.interpolate(x, (h, w), mode="area")
        g = self.gauss_head(torch.cat([f2, img_lo], 1))
        off, sc, rot, col, opa = g.split([1, 3, 4, 3, 1], 1)
        step = (far - near).flatten() / (self.D - 1)                           # [BV]
        d0 = near.flatten()[:, None, None, None] + idx.float() * step[:, None, None, None]
        depth = d0 + (off.sigmoid() - 0.5) * step[:, None, None, None]
        o, d = pixel_rays(K, torch.linalg.inv(w2c), h, w, (H, W))
        means = o.reshape(B * V, h, w, 3) + d.reshape(B * V, h, w, 3) * depth.permute(0, 2, 3, 1)
        pix = depth / K.flatten(0, 1)[:, 0, 0][:, None, None, None] * (W / w)  # pixel footprint (m)
        scales = pix.permute(0, 2, 3, 1) * (0.25 + 2.0 * torch.sigmoid(sc.permute(0, 2, 3, 1)))
        quats = F.normalize(rot.permute(0, 2, 3, 1) + torch.tensor([1.0, 0, 0, 0], device=img.device), dim=-1)
        colors = (img_lo + 0.5 * torch.tanh(col)).clamp(0, 1).permute(0, 2, 3, 1)
        m_lo = F.interpolate(mask.flatten(0, 1), (h, w), mode="area")
        opac = (p_sel * opa.sigmoid() * m_lo).permute(0, 2, 3, 1)[..., 0]
        flat = lambda t: t.reshape(B, V * h * w, *t.shape[3:])
        return {"means": flat(means), "quats": flat(quats), "scales": flat(scales),
                "opacities": flat(opac), "colors": flat(colors),
                "depth_prob": prob.reshape(B, V, self.D, h, w)}
