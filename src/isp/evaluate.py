"""Demosaic scoring on burst averages, and classical-pipeline stage ablation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from isp.burst import average_burst, quarter_rgb, remosaic_rggb, residual_noise_dn
from isp.calibration import Calibration, default_calibration, ensure_maps
from isp.metrics_ext import interior, psnr, ssim
from isp.pipeline import PipelineConfig, run_isp
from isp.stages.black import apply_black_level
from isp.stages.demosaic import demosaic_bilinear, demosaic_mhc


def score_demosaic_on_average(
    mean_mosaic_dn: np.ndarray,
    cal: Calibration,
    *,
    margin: int = 4,
) -> dict:
    """Quarter-res remosaic test on an already-averaged RGGB mosaic (DN)."""
    linear = apply_black_level(mean_mosaic_dn, cal.black_level_dn, cal.white_level_dn)
    ref = quarter_rgb(linear)
    mosaic = remosaic_rggb(ref)

    bil = demosaic_bilinear(mosaic)
    mhc = demosaic_mhc(mosaic)

    ref_i = interior(ref, margin)
    bil_i = interior(bil, margin)
    mhc_i = interior(mhc, margin)

    return {
        "psnr_bilinear": psnr(bil_i, ref_i),
        "psnr_mhc": psnr(mhc_i, ref_i),
        "ssim_bilinear": ssim(bil_i, ref_i),
        "ssim_mhc": ssim(mhc_i, ref_i),
        "psnr_bilinear_full": psnr(bil, ref),
        "psnr_mhc_full": psnr(mhc, ref),
        "margin": margin,
        "ref_shape": ref.shape,
    }


def evaluate_demosaic_bursts(
    burst_dirs: list[str | Path],
    cal: Calibration | None = None,
) -> dict:
    """Score bilinear vs MHC on each burst average; return mean ± sample std."""
    cal = cal or default_calibration()
    rows = []
    for folder in burst_dirs:
        burst = average_burst(folder)
        noise = residual_noise_dn(
            burst["aligned"], cal.black_level_dn, cal.white_level_dn,
        )
        scores = score_demosaic_on_average(burst["mean"], cal)
        rows.append(
            {
                "folder": Path(folder).name,
                "n_frames": burst["n_frames"],
                "median_shift_px": burst["median_shift_px"],
                "max_shift_px": burst["max_shift_px"],
                **scores,
                **noise,
            }
        )
        print(
            f"{Path(folder).name}: N={burst['n_frames']}  "
            f"bil {scores['psnr_bilinear']:.2f} dB  "
            f"mhc {scores['psnr_mhc']:.2f} dB  "
            f"residual {noise['residual_in_mean_dn']:.3f} DN"
        )

    def mean_std(key: str) -> tuple[float, float]:
        vals = np.array([r[key] for r in rows], dtype=float)
        if len(vals) == 1:
            return float(vals[0]), 0.0
        return float(vals.mean()), float(vals.std(ddof=1))

    return {
        "per_burst": rows,
        "demosaic_psnr_bilinear_db": mean_std("psnr_bilinear"),
        "demosaic_psnr_mhc_db": mean_std("psnr_mhc"),
        "demosaic_ssim_bilinear": mean_std("ssim_bilinear"),
        "demosaic_ssim_mhc": mean_std("ssim_mhc"),
        "n_demosaic_test_images": len(rows),
        "demosaic_reference_frames_averaged": int(
            round(float(np.mean([r["n_frames"] for r in rows])))
        ),
        "residual_in_mean_dn": mean_std("residual_in_mean_dn"),
    }


def _ablation_configs() -> list[tuple[str, str, PipelineConfig]]:
    """(name, change description, config) for at least three stages."""
    base_kw = dict(
        demosaic="mhc",
        denoise="none",
        sharpen_amount=0.0,
        apply_denoise=False,
        apply_sharpen=False,
    )
    return [
        (
            "black level",
            "removed (divide by white only)",
            PipelineConfig(subtract_black=False, **base_kw),
        ),
        (
            "white balance",
            "moved after demosaic",
            PipelineConfig(white_balance_before_demosaic=False, **base_kw),
        ),
        (
            "tone / gamma",
            "applied before color matrix",
            PipelineConfig(gamma_before_matrix=True, **base_kw),
        ),
        (
            "lens shading",
            "removed",
            PipelineConfig(apply_lens_shading=False, **base_kw),
        ),
    ]


def _crop_mosaic(
    mosaic: np.ndarray,
    size: int,
    *,
    where: str = "corner",
) -> tuple[np.ndarray, tuple[int, int]]:
    """Even-sized crop; `where` is 'center' or 'corner' (top-left, 5% inset).

    Corner crops keep lens-shading falloff in the tile; center crops do not.
    """
    size = size - size % 2
    h, w = mosaic.shape[:2]
    size = min(size, h - h % 2, w - w % 2)
    if where == "center":
        y0 = (h - size) // 2 // 2 * 2
        x0 = (w - size) // 2 // 2 * 2
    elif where == "corner":
        y0 = (int(0.05 * h) // 2) * 2
        x0 = (int(0.05 * w) // 2) * 2
    else:
        raise ValueError(f"where must be 'center' or 'corner', got {where!r}")
    return mosaic[y0 : y0 + size, x0 : x0 + size], (y0, x0)


def evaluate_ablation_on_burst(
    burst_folder: str | Path,
    cal: Calibration | None = None,
    *,
    frame_index: int = 0,
    crop_size: int = 1024,
    crop_where: str = "corner",
) -> dict:
    """Ablation costs on one burst: single frame vs average-as-GT.

    GT = correct ISP on the aligned burst mean.
    Correct / ablated = ISP on one aligned frame.
    cost = PSNR(correct, GT) - PSNR(ablated, GT)  (positive => correct better).

    Runs on a crop (`crop_size` mosaic pixels) so full-res MHC stays practical.
    Default crop is a top-left corner tile so lens-shading ablation is visible.
    """
    cal = cal or default_calibration()
    if cal.shading_mosaic is None or cal.defective_mask is None:
        cal = ensure_maps(cal)

    burst = average_burst(burst_folder)
    mean, (y0, x0) = _crop_mosaic(burst["mean"], crop_size, where=crop_where)
    frame = burst["aligned"][frame_index][y0 : y0 + mean.shape[0], x0 : x0 + mean.shape[1]]

    # Keep correction maps aligned with the crop.
    h, w = mean.shape
    cal_crop = replace(
        cal,
        shading_mosaic=None
        if cal.shading_mosaic is None
        else cal.shading_mosaic[y0 : y0 + h, x0 : x0 + w],
        defective_mask=None
        if cal.defective_mask is None
        else cal.defective_mask[y0 : y0 + h, x0 : x0 + w],
    )

    correct_cfg = PipelineConfig(
        demosaic="mhc",
        denoise="none",
        apply_denoise=False,
        sharpen_amount=0.0,
        apply_sharpen=False,
    )
    print(f"ablation crop {mean.shape} from {Path(burst_folder).name}")
    gt = run_isp(mean, cal=cal_crop, config=correct_cfg)
    correct = run_isp(frame, cal=cal_crop, config=correct_cfg)
    psnr_correct = psnr(correct, gt)

    results = []
    for name, change, cfg in _ablation_configs():
        ablated = run_isp(frame, cal=cal_crop, config=cfg)
        psnr_ab = psnr(ablated, gt)
        cost = psnr_correct - psnr_ab
        row = {
            "name": name,
            "change": change,
            "psnr_correct_db": psnr_correct,
            "psnr_ablated_db": psnr_ab,
            "psnr_cost_db": cost,
        }
        results.append(row)
        print(
            f"ablation {name}: correct {psnr_correct:.2f}  "
            f"ablated {psnr_ab:.2f}  cost {cost:+.2f} dB  ({change})"
        )

    return {
        "burst": Path(burst_folder).name,
        "n_frames": burst["n_frames"],
        "frame_index": frame_index,
        "crop_size": int(mean.shape[0]),
        "crop_origin": [int(y0), int(x0)],
        "crop_where": crop_where,
        "psnr_correct_vs_gt_db": psnr_correct,
        "stages": results,
    }
