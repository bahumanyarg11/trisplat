"""Pretrained baseline: Microsoft TRELLIS multi-image -> 3D (Gaussians + textured GLB).

No training and no calibration needed (TRELLIS does not use camera poses), but it needs a
CUDA GPU with >= 16 GB and the TRELLIS install (https://github.com/microsoft/TRELLIS).
Its shapes are generative: good-looking, but not metrically exact like the calibrated pipeline.

  python scripts/trellis_baseline.py --top top.jpg --left left.jpg --right right.jpg --out out_trellis
"""
import argparse
import os

os.environ.setdefault("SPCONV_ALGO", "native")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", required=True)
    ap.add_argument("--left", required=True)
    ap.add_argument("--right", required=True)
    ap.add_argument("--out", default="out_trellis")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    from PIL import Image
    from trellis.pipelines import TrellisImageTo3DPipeline
    from trellis.utils import postprocessing_utils

    os.makedirs(a.out, exist_ok=True)
    pipe = TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")
    pipe.cuda()
    images = [Image.open(p) for p in (a.top, a.left, a.right)]
    out = pipe.run_multi_image(images, seed=a.seed, mode="stochastic",
                               sparse_structure_sampler_params={"steps": 12, "cfg_strength": 7.5},
                               slat_sampler_params={"steps": 12, "cfg_strength": 3})
    out["gaussian"][0].save_ply(os.path.join(a.out, "gaussians.ply"))
    glb = postprocessing_utils.to_glb(out["gaussian"][0], out["mesh"][0], simplify=0.95, texture_size=1024)
    glb.export(os.path.join(a.out, "fruit.glb"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
