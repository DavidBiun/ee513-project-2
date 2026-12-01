"""Fill noisy SSIM/LPIPS, eval-burst N and residual DN into results2 + print report numbers.

    uv run python project_2/scripts/update_part_b_eval_report_fields.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from isp import ensure_maps, load_calibration  # noqa: E402
from isp.burst import average_burst, residual_noise_dn  # noqa: E402
from isp.learned import denoise_image, load_checkpoint, torch_device  # noqa: E402
from isp.linear_rgb import mosaic_to_linear_rgb  # noqa: E402
from isp.metrics_ext import psnr, ssim  # noqa: E402
from isp.stages.denoise import denoise_bilateral  # noqa: E402

RESULTS = ROOT / "results2.json"
PART_B = ROOT / "calibration" / "part_b_metrics.json"
EVAL = [
    (ROOT / "images" / "burst_02_iso1600", 1600),
    (ROOT / "images" / "burst_03_iso6400", 6400),
]
CROP = 768


def corner(rgb: np.ndarray, size: int = CROP) -> np.ndarray:
    h, w = rgb.shape[:2]
    size = min(size - size % 2, h, w)
    y0 = (int(0.05 * h) // 2) * 2
    x0 = (int(0.05 * w) // 2) * 2
    return rgb[y0 : y0 + size, x0 : x0 + size]


def lpips(a: np.ndarray, b: np.ndarray) -> float:
    import torch
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

    metric = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True)
    a = np.clip(np.asarray(a, dtype=np.float32), 0.0, 1.0)
    b = np.clip(np.asarray(b, dtype=np.float32), 0.0, 1.0)
    ta = torch.from_numpy(np.moveaxis(a, -1, 0))[None]
    tb = torch.from_numpy(np.moveaxis(b, -1, 0))[None]
    with torch.no_grad():
        return float(metric(ta, tb))


def pair(vals: list[float], ndigits: int) -> list[float]:
    if len(vals) == 1:
        return [round(vals[0], ndigits), 0.0]
    return [
        round(float(np.mean(vals)), ndigits),
        round(float(np.std(vals, ddof=1)), ndigits),
    ]


def main() -> None:
    cal = ensure_maps(load_calibration())
    device = torch_device()
    net, _ = load_checkpoint(
        ROOT / "calibration" / "dncnn_pg.pt", device=device
    )

    rows = []
    ns, residuals = [], []
    for folder, iso in EVAL:
        burst = average_burst(folder)
        noise = residual_noise_dn(
            burst["aligned"], cal.black_level_dn, cal.white_level_dn
        )
        ns.append(float(burst["n_frames"]))
        residuals.append(float(noise["residual_in_mean_dn"]))
        gt = corner(mosaic_to_linear_rgb(burst["mean"], cal))
        noisy = corner(mosaic_to_linear_rgb(burst["aligned"][0], cal))
        classical = denoise_bilateral(noisy, sigma_spatial=2.0, sigma_range=0.05)
        learned = denoise_image(net, noisy.astype(np.float32), device=device)
        row = {
            "burst": folder.name,
            "iso": iso,
            "n_frames": burst["n_frames"],
            "residual_in_mean_dn": noise["residual_in_mean_dn"],
            "psnr_noisy": psnr(noisy, gt),
            "psnr_classical": psnr(classical, gt),
            "psnr_learned": psnr(learned, gt),
            "ssim_noisy": ssim(noisy, gt),
            "ssim_classical": ssim(classical, gt),
            "ssim_learned": ssim(learned, gt),
            "lpips_noisy": lpips(noisy, gt),
            "lpips_classical": lpips(classical, gt),
            "lpips_learned": lpips(learned, gt),
        }
        rows.append(row)
        print(
            f"{folder.name}: N={row['n_frames']} residual={row['residual_in_mean_dn']:.1f} DN  "
            f"SSIM noisy/bilat/learned={row['ssim_noisy']:.3f}/{row['ssim_classical']:.3f}/{row['ssim_learned']:.3f}  "
            f"LPIPS noisy/bilat/learned={row['lpips_noisy']:.3f}/{row['lpips_classical']:.3f}/{row['lpips_learned']:.3f}"
        )

    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    payload["denoise_ground_truth_frames_averaged"] = round(float(np.mean(ns)), 1)
    # Store spread across the two eval bursts as uncertainty.
    payload["denoise_reference_residual_noise_dn"] = pair(residuals, 3)
    payload["denoise_ssim_noisy"] = pair([r["ssim_noisy"] for r in rows], 3)
    payload["denoise_ssim_classical"] = pair([r["ssim_classical"] for r in rows], 3)
    payload["denoise_ssim_learned"] = pair([r["ssim_learned"] for r in rows], 3)
    payload["perceptual_noisy"] = pair([r["lpips_noisy"] for r in rows], 4)
    payload["perceptual_classical"] = pair([r["lpips_classical"] for r in rows], 4)
    payload["perceptual_learned"] = pair([r["lpips_learned"] for r in rows], 4)
    RESULTS.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Refresh part_b_metrics eval rows with lpips_noisy + n_frames.
    if PART_B.is_file():
        detail = json.loads(PART_B.read_text(encoding="utf-8"))
        by_iso = {r["iso"]: r for r in rows}
        for er in detail.get("eval", []):
            src = by_iso.get(er["iso"])
            if src:
                er.update(
                    {
                        "n_frames": src["n_frames"],
                        "residual_in_mean_dn": src["residual_in_mean_dn"],
                        "lpips_noisy": src["lpips_noisy"],
                        "ssim_noisy": src["ssim_noisy"],
                        "lpips_classical": src["lpips_classical"],
                        "lpips_learned": src["lpips_learned"],
                    }
                )
        detail["eval_n_frames"] = ns
        detail["eval_residual_in_mean_dn"] = residuals
        PART_B.write_text(json.dumps(detail, indent=2) + "\n", encoding="utf-8")

    print()
    print("report table means ± sample std:")
    print(
        "SSIM noisy/bilat/learned",
        payload["denoise_ssim_noisy"],
        payload["denoise_ssim_classical"],
        payload["denoise_ssim_learned"],
    )
    print(
        "LPIPS noisy/bilat/learned",
        payload["perceptual_noisy"],
        payload["perceptual_classical"],
        payload["perceptual_learned"],
    )
    print(
        "N_frames mean",
        payload["denoise_ground_truth_frames_averaged"],
        "residual",
        payload["denoise_reference_residual_noise_dn"],
    )
    print(f"updated {RESULTS}")
    print(f"updated {PART_B}")


if __name__ == "__main__":
    main()
