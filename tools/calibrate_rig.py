"""Calibrate the 3 cameras with a printed chessboard -> rig.json.

1. Intrinsics (optional but recommended), per camera: 10-20 photos of the board at different
   angles in  calib/<view>/intrinsics/*.jpg
2. Extrinsics: lay the board FLAT on the belt, centred under the arch, its long side along the
   belt, and take ONE photo with every camera:  calib/<view>/board.jpg
   The board centre becomes the world origin (X across, Y along the belt, Z up, Z = 0 on the board).

  python tools/calibrate_rig.py --calib calib --cols 9 --rows 6 --square 0.025 --out rig.json

Use a board with an odd x even number of inner corners (e.g. 9 x 6) so its orientation is
unambiguous in all three views. Board thickness is ignored (add it to Z if it is thick).
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from trisplat.rig import VIEW_NAMES, Camera, intrinsics_from_hfov, save_rig  # noqa: E402


def board_points(cols, rows, sq):
    xs, ys = np.meshgrid(np.arange(cols), np.arange(rows))
    obj = np.stack([(xs - (cols - 1) / 2) * sq, (ys - (rows - 1) / 2) * sq, np.zeros_like(xs, float)], -1)
    return obj.reshape(-1, 3).astype(np.float32)


def find(img, cols, rows):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ok, c = cv2.findChessboardCorners(gray, (cols, rows), cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if ok:
        c = cv2.cornerSubPix(gray, c, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
    return ok, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default="calib")
    ap.add_argument("--cols", type=int, default=9)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--square", type=float, default=0.025, help="square size in metres")
    ap.add_argument("--hfov", type=float, default=70.0, help="used only if no intrinsics photos")
    ap.add_argument("--out", default="rig.json")
    a = ap.parse_args()
    obj = board_points(a.cols, a.rows, a.square)
    rig = {}
    for v in VIEW_NAMES:
        board = cv2.imread(os.path.join(a.calib, v, "board.jpg"))
        if board is None:
            sys.exit(f"missing {a.calib}/{v}/board.jpg")
        h, w = board.shape[:2]
        shots = sorted(glob.glob(os.path.join(a.calib, v, "intrinsics", "*.jpg")))
        K, dist = intrinsics_from_hfov(w, h, a.hfov), np.zeros(5)
        if shots:
            O, I = [], []
            for s in shots:
                ok, c = find(cv2.imread(s), a.cols, a.rows)
                if ok:
                    O.append(obj)
                    I.append(c)
            if len(O) >= 5:
                err, K, dist, _, _ = cv2.calibrateCamera(O, I, (w, h), None, None)
                print(f"{v}: intrinsics from {len(O)} photos, reprojection error {err:.2f} px")
        ok, c = find(board, a.cols, a.rows)
        if not ok:
            sys.exit(f"{v}: chessboard not found in board.jpg")
        ok, rvec, tvec = cv2.solvePnP(obj, c, K, dist)
        Rm, _ = cv2.Rodrigues(rvec)
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
        err = np.linalg.norm(proj.reshape(-1, 2) - c.reshape(-1, 2), axis=1).mean()
        cam = Camera(np.asarray(K, float), Rm, tvec.ravel(), w, h, np.asarray(dist, float).ravel()[:5])
        print(f"{v}: camera at {np.round(cam.center * 1000)} mm, board reprojection {err:.2f} px")
        rig[v] = cam
    save_rig(rig, a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
