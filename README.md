# TriSplat: 3D fruit and potatoes from 3 photos (top, left, right)

Feed-forward 3D reconstruction of produce on a conveyor belt from **three calibrated cameras**:
one looking straight down and two looking diagonally from the sides. Inspired by
[pixelSplat](https://github.com/dcharatan/pixelsplat) (Charatan et al., CVPR 2024).

Given the three photos it produces:

| Output | How | Needs training? |
|---|---|---|
| `fruit_mesh.ply/.glb` + `viewer.html` | smooth surface fitted to the 3 silhouettes, coloured from the photos | no |
| `stats.json` | length / width / height (mm) and volume (cm³) | no |
| `hull_mesh.ply` | visual hull (blocky upper bound) | no |
| `gaussians.ply` + `turntable.gif` | TriSplat 3D Gaussians (pixelSplat-style network) | yes |

`gaussians.ply` is standard 3DGS format and opens in SuperSplat or any Gaussian-splat viewer.
`viewer.html` is self-contained: open it in a browser, drag to rotate, scroll to zoom.

## Model (pixelSplat, adapted to 3 wide-baseline views of one object)

1. **Backbone**: small CNN (stride 4) plus pretrained, frozen **DINOv2 ViT-S/14**, summed
   (pixelSplat uses ResNet + DINO features the same way).
2. **Epipolar cross-view attention**: each pixel samples the other views' features along its
   epipolar line at 32 depth candidates and attends over them. The attention scores also form
   a plane-sweep cost volume.
3. **Probabilistic depth**: a distribution over depth bins per pixel. In training a depth is
   sampled and the Gaussian's opacity is that bin's probability, so gradients reach the
   distribution (pixelSplat's key idea). At test time the most likely bin is used.
4. **Heads**: depth offset, 3D scale, rotation, colour and opacity. One Gaussian per feature
   pixel per view; background is removed with the fruit mask.

Trained with photometric (MSE + LPIPS) and silhouette losses on held-out views, rendered
with [gsplat](https://github.com/nerfstudio-project/gsplat) (pure-PyTorch fallback included).

## Data

* **OmniObject3D** (real professional scans, CC BY 4.0, Wu et al., CVPR 2023), via the Hugging
  Face mirror `hugging-3d/omniobject3d-3d-objects`: fruit and vegetable categories, 16 posed
  renders per object. Per sample, 3 views play the rig's top/left/right cameras and the others
  are targets. Every 5th potato is held out for evaluation.
* **Procedural produce** (`trisplat/synth.py`): unlimited synthetic fruit/potatoes rendered from
  the exact rig poses, for pre-training or quick tests.

Note: OmniObject3D renders go up to ~30° elevation, while the rig's top camera looks straight
down. The network is pose-conditioned, so it accepts any camera poses, but fine-tuning on rig
captures (or adding synthetic rig-pose samples) will close that gap.

## Pretrained models reused

* **DINOv2** backbone (torch.hub `facebookresearch/dinov2`).
* **rembg** (U²-Net) for fruit masks when installed; otherwise a belt-colour threshold.
* **TRELLIS** multi-image (`scripts/trellis_baseline.py`): pretrained generative baseline, no
  training or calibration needed, CUDA GPU with 16 GB or more.
* pixelSplat's own checkpoints are trained on 2-view room scenes (RealEstate10K / ACID) and do
  not transfer to 3 wide views of a small object, so TriSplat is trained on produce instead.

## Use

```bash
pip install -r requirements.txt          # + gsplat on a CUDA machine for training

# 1. calibrate the 3 cameras once with a chessboard lying on the belt
python tools/calibrate_rig.py --calib calib --cols 9 --rows 6 --square 0.025 --out rig.json

# 2. reconstruct one fruit (cam0/cam1/cam2.jpg as saved by the conveyor's host script)
python infer.py --capture captures/00012 --rig rig.json --out out/ [--ckpt checkpoints/last.pt]

# 3. train on OmniObject3D produce (GPU)
python train.py --data omni --omni-root /tmp/omni --minutes 90
python tools/eval_omni.py --ckpt checkpoints/last.pt --omni-root /tmp/omni --out results
```

On Kaggle: `kaggle kernels push -p kaggle` runs `kaggle/run_kaggle.py` (download, train, evaluate)
on a T4 GPU.

## Layout

```
trisplat/rig.py       camera rig (nominal poses of the printed arch), ROI crops
trisplat/model.py     TriSplat network
trisplat/render.py    Gaussian splatting (gsplat or PyTorch)
trisplat/omni.py      OmniObject3D produce loader
trisplat/synth.py     procedural fruit and potatoes
trisplat/segment.py   fruit masks
trisplat/hull.py      visual hull, size and volume
trisplat/fit.py       smooth surface fitted to the silhouettes
trisplat/export.py    3DGS .ply export, turntable GIF
tools/                calibration, evaluation, HTML 3D viewer
kaggle/               Kaggle GPU job
```

## Credits

pixelSplat (Charatan, Li, Tagliasacchi, Sitzmann, CVPR 2024); OmniObject3D (Wu et al., CVPR 2023,
CC BY 4.0); DINOv2 (Oquab et al., 2023); gsplat (Ye et al., 2024).

## License

MIT
