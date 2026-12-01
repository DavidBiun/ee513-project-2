"""Compare bilateral / guided / NLM / learned on Part B eval crops.

    uv run python project_2/scripts/compare_classical_denoisers.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from isp import ensure_maps, load_calibration  # noqa: E402
from isp.burst import average_burst, residual_noise_dn  # noqa: E402
from isp.learned import denoise_image, load_checkpoint, torch_device  # noqa: E402
from isp.linear_rgb import mosaic_to_linear_rgb  # noqa: E402
from isp.metrics_ext import psnr, ssim  # noqa: E402
from isp.stages.denoise import denoise_bilateral, denoise_guided, denoise_nlm  # noqa: E402


def corner(rgb: np.ndarray, size: int = 768) -> np.ndarray:
    h, w = rgb.shape[:2]
    size = min(size - size % 2, h, w)
    y0 = (int(0.05 * h) // 2) * 2
    x0 = (int(0.05 * w) // 2) * 2
    return rgb[y0 : y0 + size, x0 : x0 + size]


def main() -> None:
    cal = ensure_maps(load_calibration())
    device = torch_device()
    net, _ = load_checkpoint(
        ROOT / "calibration" / "dncnn_pg.pt", device=device
    )

    for folder, iso in (("burst_02_iso1600", 1600), ("burst_03_iso6400", 6400)):
        burst = average_burst(ROOT / "images" / folder)
        res = residual_noise_dn(
            burst["aligned"], cal.black_level_dn, cal.white_level_dn
        )
        gt = corner(mosaic_to_linear_rgb(burst["mean"], cal))
        noisy = corner(mosaic_to_linear_rgb(burst["aligned"][0], cal))
        methods = {
            "noisy": noisy,
            "bilateral": denoise_bilateral(noisy, sigma_spatial=2.0, sigma_range=0.05),
            "guided": denoise_guided(noisy),
            "nlm": denoise_nlm(noisy),
            "learned": denoise_image(net, noisy.astype(np.float32), device=device),
        }
        print(
            f"=== {folder} ISO{iso} N={burst['n_frames']} "
            f"residual_in_mean={res['residual_in_mean_dn']:.1f} DN ==="
        )
        for name, img in methods.items():
            print(f"  {name:10s} PSNR={psnr(img, gt):6.2f}  SSIM={ssim(img, gt):.4f}")


if __name__ == "__main__":
    main()
