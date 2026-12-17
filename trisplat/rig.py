"""Camera rig: three calibrated cameras (top, left, right) looking at a fruit on a conveyor belt.

World frame (metres): X across the belt, Y along the belt, Z up, Z = 0 on the belt surface.
Cameras use the OpenCV convention: x right, y down, z forward. `R`, `t` map world -> camera.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np
import torch

VIEW_NAMES = ("top", "left", "right")


@dataclass
class Camera:
    K: np.ndarray            # 3x3 intrinsics (pixels)
    R: np.ndarray            # 3x3 world -> camera rotation
    t: np.ndarray            # 3   world -> camera translation
    width: int
    height: int
    dist: np.ndarray = field(default_factory=lambda: np.zeros(5))  # OpenCV distortion

    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.t

    def to_dict(self):
        return {"K": self.K.tolist(), "R": self.R.tolist(), "t": self.t.tolist(),
                "width": self.width, "height": self.height, "dist": self.dist.tolist()}

    @staticmethod
    def from_dict(d):
        return Camera(np.array(d["K"], float), np.array(d["R"], float), np.array(d["t"], float),
                      int(d["width"]), int(d["height"]), np.array(d.get("dist", [0] * 5), float))


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """World->camera R, t for a camera at `eye` looking at `target` (OpenCV axes)."""
    eye, target, up = (np.asarray(v, float) for v in (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    if abs(np.dot(z, up)) > 0.99:            # looking straight down: use +Y as 'up'
        up = np.array([0.0, 1.0, 0.0])
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])                  # rows = camera axes in world
    return R, -R @ eye


def intrinsics_from_hfov(width, height, hfov_deg):
    f = 0.5 * width / math.tan(math.radians(hfov_deg) / 2)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])


# Nominal rig from the printed camera arch (Hardware_Build/cad/make_print_ready.py):
#   top camera 232 mm above the belt; side cameras 193 mm from the fruit centre,
#   45 deg down, one upstream-left, one downstream-right. Replace with tools/calibrate_rig.py output.
FRUIT_CENTER = np.array([0.0, 0.0, 0.040])
NOMINAL_EYES = {"top": (0.0, -0.010, 0.232),
                "left": (-0.0859, 0.1061, 0.1765),
                "right": (0.0859, -0.1061, 0.1765)}


def nominal_rig(width=1920, height=1080, hfov_deg=70.0):
    K = intrinsics_from_hfov(width, height, hfov_deg)
    rig = {}
    for name in VIEW_NAMES:
        R, t = look_at(NOMINAL_EYES[name], FRUIT_CENTER)
        rig[name] = Camera(K.copy(), R, t, width, height)
    return rig


def save_rig(rig, path):
    with open(path, "w") as f:
        json.dump({"cameras": {k: v.to_dict() for k, v in rig.items()},
                   "fruit_center": FRUIT_CENTER.tolist()}, f, indent=2)


def load_rig(path):
    with open(path) as f:
        d = json.load(f)
    return {k: Camera.from_dict(v) for k, v in d["cameras"].items()}


# ---------------------------------------------------------------- region of interest
def roi_box(cam: Camera, center=FRUIT_CENTER, radius=0.075):
    """Square pixel box (x0, y0, side) in `cam` that contains a sphere of `radius` at `center`."""
    pc = cam.R @ center + cam.t
    u = cam.K @ pc
    u = u[:2] / u[2]
    side = 2 * cam.K[0, 0] * radius / math.sqrt(max(pc[2] ** 2 - radius ** 2, 1e-6))
    return u[0] - side / 2, u[1] - side / 2, side


def roi_camera(cam: Camera, size: int, center=FRUIT_CENTER, radius=0.075) -> Camera:
    """The camera you get after cropping `roi_box` from the image and resizing it to `size`."""
    x0, y0, side = roi_box(cam, center, radius)
    s = size / side
    K = cam.K.copy()
    K[0, 0] *= s
    K[1, 1] *= s
    K[0, 2] = (K[0, 2] - x0) * s
    K[1, 2] = (K[1, 2] - y0) * s
    return Camera(K, cam.R.copy(), cam.t.copy(), size, size)


def crop_roi(img: np.ndarray, cam: Camera, size: int, center=FRUIT_CENTER, radius=0.075):
    """Crop + resize an HxWxC image to the ROI square (pads outside the frame with zeros)."""
    from PIL import Image
    x0, y0, side = roi_box(cam, center, radius)
    pil = Image.fromarray(img)
    box = (int(round(x0)), int(round(y0)), int(round(x0 + side)), int(round(y0 + side)))
    return np.asarray(pil.crop(box).resize((size, size), Image.BILINEAR))


def cams_to_tensors(cams, device="cpu"):
    """List of Camera -> (K [V,3,3], w2c [V,4,4]) float tensors."""
    K = torch.tensor(np.stack([c.K for c in cams]), dtype=torch.float32, device=device)
    w2c = torch.eye(4, device=device).repeat(len(cams), 1, 1)
    w2c[:, :3, :3] = torch.tensor(np.stack([c.R for c in cams]), dtype=torch.float32, device=device)
    w2c[:, :3, 3] = torch.tensor(np.stack([c.t for c in cams]), dtype=torch.float32, device=device)
    return K, w2c
