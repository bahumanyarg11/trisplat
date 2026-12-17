"""OmniObject3D (real scanned objects, CC BY 4.0) as 3-view -> novel-view training data.

Source: Hugging Face mirror `hugging-3d/omniobject3d-3d-objects`. Each object has 16 Blender
renders (512 px RGBA) of the real scan, with camera poses (`renders/transforms.json`).
We keep fruit and vegetable categories. Per sample: 3 views play the rig's top / left / right
cameras (the highest view + two roughly opposite side views), the rest are targets.

World units are rescaled so the cameras sit ~0.19 m from the object, like the printed rig.
"""
from __future__ import annotations

import json
import math
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import IterableDataset

REPO = "hugging-3d/omniobject3d-3d-objects"
PRODUCE = ["apple", "orange", "potato", "tomato", "mango", "lemon", "pear", "peach", "banana", "kiwi",
           "pomegranate", "onion", "garlic", "carrot", "pepper", "eggplant", "cucumber", "pumpkin",
           "lychee", "litchi", "longan", "mangosteen", "durian", "pitaya", "dragon", "pineapple",
           "strawberry", "grape", "coconut", "persimmon", "passion", "melon", "jujube", "zucchini",
           "radish", "yam", "ginger", "taro", "squash", "plum", "apricot", "avocado", "loquat",
           "hawthorn", "chestnut", "walnut", "broccoli", "cabbage", "corn", "fruit", "vegetable"]
SCALE = 0.19 / 1.2
RADIUS = 0.6 * SCALE
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


def select_ids(catalog, keywords=PRODUCE):
    cats = catalog["category"].str.lower()
    keep = cats.apply(lambda c: any(k in c.replace("-", " ").replace("_", " ").split() or k in c for k in keywords))
    return sorted(catalog.loc[keep, "object_id"].tolist())


def download(root, keywords=PRODUCE, max_objects=None, workers=16):
    """Download renders + poses of produce objects into root/objects/<id>/renders/."""
    import pandas as pd
    from huggingface_hub import hf_hub_download, snapshot_download
    cat = pd.read_parquet(hf_hub_download(REPO, "catalog.parquet", repo_type="dataset"))
    ids = select_ids(cat, keywords)
    if max_objects:
        random.Random(0).shuffle(ids)
        ids = sorted(ids[:max_objects])
    print(f"{len(ids)} produce objects in {cat.loc[cat.object_id.isin(ids), 'category'].nunique()} categories")
    snapshot_download(REPO, repo_type="dataset", local_dir=root, max_workers=workers,
                      allow_patterns=[f"objects/{i}/renders/*" for i in ids])
    return ids


def list_objects(root):
    d = os.path.join(root, "objects")
    return sorted(i for i in os.listdir(d) if os.path.exists(os.path.join(d, i, "renders", "transforms.json")))


def split_ids(ids, val_category="potato", val_every=5):
    """Hold out every 5th potato (and nothing else) for evaluation."""
    val = [i for k, i in enumerate(x for x in ids if x.startswith(val_category)) if k % val_every == 0]
    return [i for i in ids if i not in val], val


def load_object(root, oid):
    rd = os.path.join(root, "objects", oid, "renders")
    meta = json.load(open(os.path.join(rd, "transforms.json")))
    views = []
    for f in meta["frames"]:
        c2w = np.array(f["transform_matrix"], float) @ GL_TO_CV
        c2w[:3, 3] *= SCALE
        w = f.get("image_width", 512)
        fx = 0.5 * w / math.tan(0.5 * f.get("camera_angle_x", meta.get("camera_angle_x", 0.857)))
        c = c2w[:3, 3]
        views.append({"path": os.path.join(rd, f["file_path"]), "c2w": c2w, "fx": fx, "w": w,
                      "elev": math.degrees(math.asin(c[2] / np.linalg.norm(c))), "az": math.degrees(math.atan2(c[1], c[0]))})
    return views


def pick_triple(views, rng):
    """top = one of the 3 highest views; left = random other; right = most opposite to left."""
    order = np.argsort([-v["elev"] for v in views])
    top = int(order[rng.integers(min(3, len(order)))])
    rest = [i for i in range(len(views)) if i != top]
    left = rest[rng.integers(len(rest))]
    diff = lambda i: abs((views[i]["az"] - views[left]["az"] + 180) % 360 - 180)
    cands = sorted([i for i in rest if i != left], key=diff, reverse=True)[:2]
    right = cands[rng.integers(len(cands))]
    return [top, left, right]


def _img(path, size):
    im = Image.open(path).convert("RGBA").resize((size, size), Image.BILINEAR)
    a = np.asarray(im).astype(np.float32) / 255.0
    return a[..., :3], a[..., 3:]


def _cam(v, size):
    s = size / v["w"]
    K = np.array([[v["fx"] * s, 0, size / 2], [0, v["fx"] * s, size / 2], [0, 0, 1]], np.float32)
    return K, np.linalg.inv(v["c2w"]).astype(np.float32)


def make_sample(root, oid, rng, img_size=224, tgt_size=128, n_target=6, triple=None, all_targets=False):
    views = load_object(root, oid)
    ctx = triple or pick_triple(views, rng)
    rest = [i for i in range(len(views)) if i not in ctx]
    tgt = rest if all_targets else list(rng.choice(rest, size=min(n_target, len(rest)), replace=False))
    out = {k: [] for k in ("ctx_img", "ctx_mask", "ctx_K", "ctx_w2c", "tgt_img", "tgt_mask", "tgt_K", "tgt_w2c")}
    for i in ctx:
        rgb, a = _img(views[i]["path"], img_size)
        bg = np.clip(rng.uniform(0.05, 0.6, 3)[None, None] + rng.normal(0, 0.03, (img_size, img_size, 3)), 0, 1)
        out["ctx_img"].append(rgb * a + bg * (1 - a))
        out["ctx_mask"].append(a)
        K, w2c = _cam(views[i], img_size)
        out["ctx_K"].append(K)
        out["ctx_w2c"].append(w2c)
    for i in tgt:
        rgb, a = _img(views[i]["path"], tgt_size)
        out["tgt_img"].append(rgb * a)
        out["tgt_mask"].append(a)
        K, w2c = _cam(views[i], tgt_size)
        out["tgt_K"].append(K)
        out["tgt_w2c"].append(w2c)
    t = {}
    for k, v in out.items():
        x = torch.tensor(np.stack(v), dtype=torch.float32)
        t[k] = x.permute(0, 3, 1, 2).contiguous() if x.ndim == 4 else x
    t["center"] = torch.zeros(3)
    t["oid"] = oid
    return t


class OmniProduce(IterableDataset):
    def __init__(self, root, ids, img_size=224, tgt_size=128, n_target=6, seed=0):
        self.root, self.ids, self.img_size, self.tgt_size, self.n_target, self.seed = root, ids, img_size, tgt_size, n_target, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + (info.id if info else 0) * 7919 + random.randint(0, 1 << 20))
        while True:
            oid = self.ids[rng.integers(len(self.ids))]
            try:
                s = make_sample(self.root, oid, rng, self.img_size, self.tgt_size, self.n_target)
            except Exception as e:  # noqa: BLE001 - skip a broken object, keep training
                print("skip", oid, e)
                continue
            s.pop("oid")
            yield s
