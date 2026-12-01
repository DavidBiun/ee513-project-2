# Project 2: Raw-to-RGB Image Signal Processor

Classical and learned ISP for a Nikon D5200, built on the Project 1 calibration
(black level, flat field, white-balance gains, color matrix, conversion gain,
read noise).

## Problem

Take a Bayer NEF and produce a displayable RGB image with every stage written
locally: defective-pixel correction, black level, per-Bayer lens shading, white
balance before demosaic, bilinear and Malvar–He–Cutler demosaic, bilateral
denoise, color matrix, tone curve, and unsharp mask. Replace the denoiser with a
small residual DnCNN trained on the measured Poisson–Gaussian noise model, export
it to ONNX, and ask whether the display pipeline helps or hurts an off-the-shelf
detector relative to the camera JPEG and a minimal raw path.

## Method

| Stage | Implementation |
|---|---|
| Calibration | `calibration/d5200_*.json/npz` from Project 1 darks + incandescent white-sheet flat (LED/fluorescent refs excluded; see `report/decision.tex`) |
| Classical ISP | embeddable package `isp` under `src/isp` (shared helpers vendored as `src/imaging`) |
| Demosaic GT | averaged burst → 2×2 quarter-res RGB → remosaic → score |
| Learned denoise | 10-layer residual DnCNN (RGB, 48 ch, ~169k params), mosaic-domain PG pairs + hflip/vflip/rot90 |
| Detector | torchvision Faster R-CNN ResNet-50 FPN @ confidence 0.5 |

## Results (headline)

| Quantity | Value |
|---|---|
| Demosaic PSNR (MHC / bilinear) | 57.0 ± 5.4 / 54.5 ± 5.5 dB |
| Ablation cost: black / shading / tone-before-CCM | 0.00 / 1.08 / 4.64 dB |
| Denoise PSNR: noisy / bilateral / learned | 28.6 / 28.9 / 29.0 dB |
| ONNX CPU latency @ 512² | 206 ± 8 ms |
| Full pipeline @ 1024 crop | 394 ± 24 ms (demosaic+upstream dominates) |
| Detector counts (phone / mine / minimal) | 325 / 315 / 283 |
| Detector agreement vs phone (mine / minimal) | 0.77 ± 0.26 / 0.74 ± 0.22 |
| Ambition N2N − supervised PSNR | −0.36 ± 0.41 dB (matches @ ISO 1600; ≈identity @ 6400) |

## One-command reproduction

From **this repository root** (Python 3.14, CUDA optional). Maps and checkpoints are
committed, so training is skipped:

```bash
uv sync && uv run python scripts/reproduce.py
```

Equivalent step-by-step:

```bash
uv sync
uv run pytest -q
uv run python scripts/build_calibration_maps.py
uv run python scripts/evaluate_part_a.py
uv run python scripts/train_and_eval_denoise.py --skip-train
uv run python scripts/train_and_eval_noise2noise.py --skip-train
uv run python scripts/measure_latency.py
# optional if you have local images/detector/*.NEF:
# uv run python scripts/run_detector_comparison.py
```

`images/detector/` and foliage are gitignored (≈1.4 GB) so the clone stays
pushable; reported detector numbers stay in `results2.json`. Keep those files
locally if you want to re-run the detector script or train with foliage.

Demo UI (optional):

```bash
uv run python scripts/gradio_isp_demo.py
```

Embed the ISP in other code:

```python
from isp import run_isp_file
rgb = run_isp_file("capture.NEF")  # float HxWx3 in [0, 1]
```

## Layout

```
src/isp/           # embeddable classical ISP + learned helpers
src/imaging/       # vendored shared helpers (demosaic, metrics, raw IO)
scripts/           # evaluation, training, detector, latency, demo
calibration/       # maps, checkpoints, metric sidecars, report figures
images/            # burst NEFs in git; detector/ + foliage local-only
tests/             # unit tests for isp
results2.json      # measured Project 2 table
report/            # LaTeX report, statement, resume line
```

## Notes

- The D5200 already subtracts black in-camera (`black_level_dn = 0`), so removing
  the black-level stage costs ~0 dB — a real finding, not a bug.
- The learned denoiser beats bilateral on real burst pairs (about +0.24 dB at
  ISO 6400). The limitation crop is in `calibration/denoise_failure_crop.png`.
- `ensure_maps()` loads `calibration/d5200_maps.npz` by default. Rebuilding with
  `--force` needs Project 1 flats/darks beside this repo and is not required for
  reproduction.
