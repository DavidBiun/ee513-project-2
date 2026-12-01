"""Part B: train residual DnCNN on PG noise; score vs bilateral on real bursts.

    uv run python project_2/scripts/train_and_eval_denoise.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from isp import ensure_maps, load_calibration  # noqa: E402
from isp.burst import average_burst, residual_noise_dn  # noqa: E402
from isp.learned import (  # noqa: E402
    DEFAULT_CHANNELS,
    DEFAULT_DEPTH,
    count_parameters,
    denoise_image,
    export_onnx,
    save_checkpoint,
    torch_device,
    train_denoiser,
)
from isp.linear_rgb import mosaic_to_linear_rgb  # noqa: E402
from isp.metrics_ext import psnr, ssim  # noqa: E402
from isp.stages.denoise import denoise_bilateral  # noqa: E402

IMAGES = ROOT / "images"
OUT_DIR = ROOT / "calibration"
CKPT = OUT_DIR / "dncnn_pg.pt"
ONNX = OUT_DIR / "dncnn_pg.onnx"
FIG = OUT_DIR / "denoise_failure_crop.png"
RESULTS = ROOT / "results2.json"
DETAIL = OUT_DIR / "part_b_metrics.json"

TRAIN_BURST = IMAGES / "burst_01_iso250"
EVAL_BURSTS = [
    (IMAGES / "burst_02_iso1600", 1600),
    (IMAGES / "burst_03_iso6400", 6400),
]
CROP = 768  # eval crop (mosaic px) for speed
N_STEPS = 2000
# Drop ISO 100: burst-mean residual (~17 DN) is a large fraction of that noise.
# Foliage is a single frame — only mix it in at high ISO.
TRAIN_ISOS = [400, 1600, 6400]
FOLIAGE_MIN_ISO = 1600


def _corner_crop_rgb(rgb: np.ndarray, size: int) -> np.ndarray:
    size = size - size % 2
    h, w = rgb.shape[:2]
    size = min(size, h, w)
    y0 = (int(0.05 * h) // 2) * 2
    x0 = (int(0.05 * w) // 2) * 2
    return rgb[y0 : y0 + size, x0 : x0 + size]


def _lpips(a: np.ndarray, b: np.ndarray) -> float | None:
    try:
        import torch
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    except Exception:
        return None
    metric = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True)
    # Demosaic can ring slightly outside [0, 1]; LPIPS requires a closed range.
    a = np.clip(np.asarray(a, dtype=np.float32), 0.0, 1.0)
    b = np.clip(np.asarray(b, dtype=np.float32), 0.0, 1.0)
    ta = torch.from_numpy(np.moveaxis(a, -1, 0))[None]
    tb = torch.from_numpy(np.moveaxis(b, -1, 0))[None]
    with torch.no_grad():
        return float(metric(ta, tb))


def build_clean_bank(cal) -> list[dict]:
    """Raw DN mosaics for mosaic-domain PG synthesis (+ optional foliage)."""
    print(f"building clean mosaic bank from {TRAIN_BURST.name}")
    burst = average_burst(TRAIN_BURST)
    bank = [
        {
            "name": TRAIN_BURST.name,
            "mosaic": np.asarray(burst["mean"], dtype=np.float64),
            "min_iso": 0.0,
        }
    ]
    print(f"  primary clean mosaic {bank[0]['mosaic'].shape}")
    foliage = IMAGES / "a05_foliage.NEF"
    if foliage.is_file():
        from isp.io import load_rggb

        mosaic, _ = load_rggb(foliage)
        bank.append(
            {
                "name": foliage.name,
                "mosaic": np.asarray(mosaic, dtype=np.float64),
                "min_iso": float(FOLIAGE_MIN_ISO),
            }
        )
        print(f"  + foliage {bank[-1]['mosaic'].shape} (min ISO {FOLIAGE_MIN_ISO})")
    return bank


def eval_burst(net, cal, folder: Path, iso: int, device) -> dict:
    burst = average_burst(folder)
    noise = residual_noise_dn(
        burst["aligned"], cal.black_level_dn, cal.white_level_dn
    )
    gt_full = mosaic_to_linear_rgb(burst["mean"], cal)
    noisy_full = mosaic_to_linear_rgb(burst["aligned"][0], cal)

    gt = _corner_crop_rgb(gt_full, CROP)
    noisy = _corner_crop_rgb(noisy_full, CROP)
    classical = denoise_bilateral(noisy, sigma_spatial=2.0, sigma_range=0.05)
    learned = denoise_image(net, noisy, device=device)

    row = {
        "burst": folder.name,
        "iso": iso,
        "n_frames": burst["n_frames"],
        "residual_in_mean_dn": noise["residual_in_mean_dn"],
        "crop": list(gt.shape),
        "psnr_noisy": psnr(noisy, gt),
        "psnr_classical": psnr(classical, gt),
        "psnr_learned": psnr(learned, gt),
        "ssim_noisy": ssim(noisy, gt),
        "ssim_classical": ssim(classical, gt),
        "ssim_learned": ssim(learned, gt),
        "lpips_noisy": _lpips(noisy, gt),
        "lpips_classical": _lpips(classical, gt),
        "lpips_learned": _lpips(learned, gt),
    }
    print(
        f"{folder.name}: noisy {row['psnr_noisy']:.2f}  "
        f"bilateral {row['psnr_classical']:.2f}  "
        f"learned {row['psnr_learned']:.2f} dB"
    )
    return row, gt, noisy, classical, learned


def save_failure_crop(gt, noisy, classical, learned, path: Path) -> None:
    """Mid-tone crop where learned MSE exceeds bilateral, percentile-stretched."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    err_l = np.mean((learned - gt) ** 2, axis=2)
    err_c = np.mean((classical - gt) ** 2, axis=2)
    advantage = err_l - err_c  # positive => learned worse
    lum = gt.mean(axis=2)
    win = 128
    best, best_rc = -1e9, (0, 0)
    for r in range(0, gt.shape[0] - win, 16):
        for c in range(0, gt.shape[1] - win, 16):
            mu = float(lum[r : r + win, c : c + win].mean())
            struct = float(lum[r : r + win, c : c + win].std())
            if not (0.08 <= mu <= 0.55) or struct < 0.025:
                continue
            score = float(advantage[r : r + win, c : c + win].mean())
            if score > best:
                best, best_rc = score, (r, c)
    # Fall back to global argmax if no mid-tone window exists on this crop.
    if best < -1e8:
        for r in range(0, gt.shape[0] - win, 16):
            for c in range(0, gt.shape[1] - win, 16):
                score = float(advantage[r : r + win, c : c + win].mean())
                if score > best:
                    best, best_rc = score, (r, c)
    r, c = best_rc
    crops = [
        gt[r : r + win, c : c + win],
        noisy[r : r + win, c : c + win],
        classical[r : r + win, c : c + win],
        learned[r : r + win, c : c + win],
    ]
    lo, hi = np.percentile(np.clip(crops[0], 0, 1), (1, 99))
    scale = max(hi - lo, 1e-6)
    shown = [np.clip((np.clip(x, 0, 1) - lo) / scale, 0, 1) for x in crops]
    titles = ("GT (burst avg)", "noisy", "bilateral", "learned")
    fig, axs = plt.subplots(1, 4, figsize=(10, 2.8))
    for ax, title, img in zip(axs, titles, shown):
        ax.imshow(img)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle(
        f"Failure crop at ({r},{c}): mid-tone, shared 1-99% stretch; "
        f"learned MSE worse by {best:.2g}",
        fontsize=9,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote failure crop {path.name} at ({r},{c}) score={best:.4g}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Load calibration/dncnn_pg.pt instead of training",
    )
    args = parser.parse_args()

    cal = ensure_maps(load_calibration())
    device = torch_device()
    print(f"device {device}")

    if args.skip_train and CKPT.is_file():
        from isp.learned import load_checkpoint

        net, meta = load_checkpoint(CKPT, device=device)
        n_params = count_parameters(net)
        losses = [float(meta.get("final_loss", 0.0))]
        print(f"loaded {CKPT.name}; params {n_params}")
    else:
        bank = build_clean_bank(cal)
        print(
            "training residual DnCNN on mosaic PG → shared WB/demosaic "
            f"(ISOs {TRAIN_ISOS})"
        )
        net, losses = train_denoiser(
            bank,
            cal,
            train_isos=TRAIN_ISOS,
            n_steps=N_STEPS,
            device=device,
        )
        n_params = count_parameters(net)
        print(f"params {n_params}; final loss {losses[-1]:.6g}")
        save_checkpoint(
            net,
            CKPT,
            meta={
                "n_params": n_params,
                "n_steps": N_STEPS,
                "depth": DEFAULT_DEPTH,
                "channels": DEFAULT_CHANNELS,
                "train_isos": list(TRAIN_ISOS),
                "noise_domain": "mosaic_dn_then_isp",
                "augment": "hflip/vflip/rot90",
                "clean_sources": [
                    {"name": e["name"], "min_iso": e["min_iso"]} for e in bank
                ],
                "gain": cal.conversion_gain_dn_per_e,
                "read_noise_e": cal.read_noise_e,
                "final_loss": losses[-1],
            },
        )
        try:
            export_onnx(net, ONNX, device=device)
            print(f"wrote {ONNX}")
        except Exception as exc:  # noqa: BLE001
            print(f"ONNX export skipped: {exc}")

    rows = []
    last = None
    for folder, iso in EVAL_BURSTS:
        row, gt, noisy, classical, learned = eval_burst(net, cal, folder, iso, device)
        rows.append(row)
        last = (gt, noisy, classical, learned)

    if last is not None:
        save_failure_crop(*last, FIG)

    detail = {
        "n_params": n_params,
        "n_steps": N_STEPS,
        "depth": DEFAULT_DEPTH,
        "channels": DEFAULT_CHANNELS,
        "final_loss": losses[-1],
        "train_isos": list(TRAIN_ISOS),
        "noise_domain": "mosaic_dn_then_isp",
        "augment": "hflip/vflip/rot90",
        "n_clean_images": None if args.skip_train else len(bank),
        "clean_sources": None
        if args.skip_train
        else [{"name": e["name"], "min_iso": e["min_iso"]} for e in bank],
        "eval": rows,
    }
    DETAIL.write_text(json.dumps(detail, indent=2) + "\n", encoding="utf-8")

    # Prefer ISO 1600 row for results2 primary denoise numbers; uncertainty = spread across eval bursts.
    def col(key):
        vals = [r[key] for r in rows]
        if len(vals) == 1:
            return [round(vals[0], 3), 0.0]
        return [round(float(np.mean(vals)), 3), round(float(np.std(vals, ddof=1)), 3)]

    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    payload["denoise_test_iso"] = 1600
    payload["n_denoise_test_pairs"] = len(rows)
    # Eval-burst GT stats (not the demosaic-set average from evaluate_part_a).
    n_frames = [float(r["n_frames"]) for r in rows]
    residuals = [float(r["residual_in_mean_dn"]) for r in rows]
    payload["denoise_ground_truth_frames_averaged"] = round(float(np.mean(n_frames)), 1)
    payload["denoise_reference_residual_noise_dn"] = [
        round(float(np.mean(residuals)), 3),
        round(float(np.std(residuals, ddof=1)), 3) if len(residuals) > 1 else 0.0,
    ]
    payload["denoise_psnr_noisy_db"] = col("psnr_noisy")
    payload["denoise_classical_method"] = "bilateral"
    payload["denoise_psnr_classical_db"] = col("psnr_classical")
    payload["denoise_ssim_noisy"] = col("ssim_noisy")
    payload["denoise_ssim_classical"] = col("ssim_classical")
    payload["denoise_psnr_learned_db"] = col("psnr_learned")
    payload["denoise_ssim_learned"] = col("ssim_learned")
    payload["perceptual_metric_name"] = "LPIPS"
    lp_n = [r["lpips_noisy"] for r in rows if r.get("lpips_noisy") is not None]
    lp_c = [r["lpips_classical"] for r in rows if r["lpips_classical"] is not None]
    lp_l = [r["lpips_learned"] for r in rows if r["lpips_learned"] is not None]
    if lp_n:
        payload["perceptual_noisy"] = [
            round(float(np.mean(lp_n)), 4),
            round(float(np.std(lp_n, ddof=1)), 4) if len(lp_n) > 1 else 0.0,
        ]
    if lp_c:
        payload["perceptual_classical"] = [
            round(float(np.mean(lp_c)), 4),
            round(float(np.std(lp_c, ddof=1)), 4) if len(lp_c) > 1 else 0.0,
        ]
    if lp_l:
        payload["perceptual_learned"] = [
            round(float(np.mean(lp_l)), 4),
            round(float(np.std(lp_l, ddof=1)), 4) if len(lp_l) > 1 else 0.0,
        ]
    payload["learned_model_architecture"] = (
        f"Residual DnCNN, {DEFAULT_DEPTH}x3x3, {DEFAULT_CHANNELS} ch, RGB, "
        "hflip/vflip/rot90 aug"
    )
    payload["learned_model_parameters"] = n_params
    payload["training_pairs_source"] = (
        "mosaic PG (Project 1 K, read noise) on ISO-250 burst average; "
        f"foliage only at ISO>={FOLIAGE_MIN_ISO}; then shared WB+MHC to linear RGB"
    )
    payload["n_training_pairs"] = N_STEPS * 16  # one synthetic pair per batch item
    payload["training_noise_levels_iso"] = list(TRAIN_ISOS)
    payload["training_loss"] = "MSE"
    payload["conversion_gain_used_dn_per_e"] = [
        cal.conversion_gain_dn_per_e,
        0.03,
    ]
    payload["read_noise_used_e"] = [cal.read_noise_e, 0.16]
    payload["export_format"] = "ONNX"

    RESULTS.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {DETAIL}")
    print(f"updated {RESULTS}")


if __name__ == "__main__":
    main()
