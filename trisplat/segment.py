"""Fruit masks. `rembg` (pretrained U^2-Net / BiRefNet) when installed, else a fast colour
threshold against the conveyor belt (the belt colour is estimated from the image border)."""
from __future__ import annotations

import numpy as np


def belt_threshold_mask(img: np.ndarray, thresh=0.16) -> np.ndarray:
    x = img.astype(np.float32) / 255.0
    border = np.concatenate([x[:8].reshape(-1, 3), x[-8:].reshape(-1, 3), x[:, :8].reshape(-1, 3), x[:, -8:].reshape(-1, 3)])
    belt = np.median(border, 0)
    dist = np.linalg.norm(x - belt, axis=-1)
    m = dist > thresh
    try:
        from scipy import ndimage
        m = ndimage.binary_opening(m, iterations=2)
        lab, n = ndimage.label(m)
        if n > 1:
            sizes = ndimage.sum(m, lab, range(1, n + 1))
            m = lab == (1 + int(np.argmax(sizes)))
        m = ndimage.binary_fill_holes(m)
    except ImportError:
        pass
    return m.astype(np.float32)


_SESSION = None


def rembg_mask(img: np.ndarray) -> np.ndarray:
    global _SESSION
    from PIL import Image
    from rembg import new_session, remove
    if _SESSION is None:
        _SESSION = new_session("u2net")
    m = remove(Image.fromarray(img), session=_SESSION, only_mask=True)
    return (np.asarray(m).astype(np.float32) / 255.0 > 0.5).astype(np.float32)


def fruit_mask(img: np.ndarray, method="auto") -> np.ndarray:
    if method in ("auto", "rembg"):
        try:
            return rembg_mask(img)
        except ImportError:
            if method == "rembg":
                raise
    return belt_threshold_mask(img)
