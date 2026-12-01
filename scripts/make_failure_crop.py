"""Readable Part B failure/limitation crop → denoise_failure_crop.png.

Prefers a mid-tone window where learned MSE exceeds bilateral. If the deeper
net wins every mid-tone tile (common after the capacity bump), falls back to
the mid-tone window with the largest chroma residual vs the burst GT — still a
place the network leaves error a number can hide.

    uv run python project_2/scripts/make_failure_crop.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from isp import ensure_maps, load_calibration  # noqa: E402
from isp.burst import average_burst  # noqa: E402
from isp.learned import denoise_image, load_checkpoint, torch_device  # noqa: E402
from isp.linear_rgb import mosaic_to_linear_rgb  # noqa: E402
from isp.metrics_ext import psnr  # noqa: E402
from isp.stages.denoise import denoise_bilateral  # noqa: E402

OUT = ROOT / "calibration" / "denoise_failure_crop.png"
OUT_VERIFY = ROOT / "calibration" / "part_b_verify" / "failure_crop_midtone.png"
WIN = 128
TILE = 1024


def _center_tile(rgb: np.ndarray, size: int = TILE) -> np.ndarray:
    h, w = rgb.shape[:2]
    size = min(size - size % 2, h, w)
    y0 = ((h - size) // 2 // 2) * 2
    x0 = ((w - size) // 2 // 2) * 2
    return rgb[y0 : y0 + size, x0 : x0 + size]


def _stretch_shared(imgs: list[np.ndarray]) -> list[np.ndarray]:
    ref = np.clip(imgs[0], 0.0, 1.0)
    lo, hi = np.percentile(ref, (1, 99))
    scale = max(hi - lo, 1e-6)
    return [np.clip((np.clip(x, 0.0, 1.0) - lo) / scale, 0.0, 1.0) for x in imgs]


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cal = ensure_maps(load_calibration())
    device = torch_device()
    net, _ = load_checkpoint(
        ROOT / "calibration" / "dncnn_pg.pt", device=device
    )

    burst = average_burst(ROOT / "images" / "burst_03_iso6400")
    gt = _center_tile(mosaic_to_linear_rgb(burst["mean"], cal))
    noisy = _center_tile(mosaic_to_linear_rgb(burst["aligned"][0], cal))
    classical = denoise_bilateral(noisy, sigma_spatial=2.0, sigma_range=0.05)
    learned = denoise_image(net, noisy.astype(np.float32), device=device)

    adv = np.mean((learned - gt) ** 2, axis=2) - np.mean((classical - gt) ** 2, axis=2)
    chroma_err = 0.5 * (
        (learned[..., 0] - gt[..., 0]) ** 2 + (learned[..., 2] - gt[..., 2]) ** 2
    )
    lum = gt.mean(axis=2)

    worse: list[tuple[float, int, int]] = []
    chroma: list[tuple[float, int, int]] = []
    for r in range(0, gt.shape[0] - WIN, 16):
        for c in range(0, gt.shape[1] - WIN, 16):
            mu = float(lum[r : r + WIN, c : c + WIN].mean())
            struct = float(lum[r : r + WIN, c : c + WIN].std())
            if not (0.08 <= mu <= 0.55) or struct < 0.025:
                continue
            worse.append((float(adv[r : r + WIN, c : c + WIN].mean()), r, c))
            chroma.append((float(chroma_err[r : r + WIN, c : c + WIN].mean()), r, c))

    if not worse:
        raise SystemExit("no mid-tone structured window found")

    learned_losses = [t for t in worse if t[0] > 0]
    if learned_losses:
        learned_losses.sort(reverse=True)
        score, r, c = learned_losses[0]
        mode = "learned MSE worse than bilateral"
    else:
        chroma.sort(reverse=True)
        score, r, c = chroma[0]
        # report adv at that site for the title
        adv_here = float(adv[r : r + WIN, c : c + WIN].mean())
        mode = f"largest chroma residual vs GT (learned still ahead of bilat by {-adv_here:.2g} MSE)"
        score = adv_here

    crops = [
        gt[r : r + WIN, c : c + WIN],
        noisy[r : r + WIN, c : c + WIN],
        classical[r : r + WIN, c : c + WIN],
        learned[r : r + WIN, c : c + WIN],
    ]
    titles = ("GT (burst avg)", "noisy", "bilateral", "learned")
    print(
        f"chosen ISO6400 ({r},{c}) mode={mode}; "
        f"PSNR bilat/learned={psnr(crops[2], crops[0]):.2f}/{psnr(crops[3], crops[0]):.2f}"
    )

    shown = _stretch_shared(crops)
    fig, axs = plt.subplots(1, 4, figsize=(10, 2.9))
    for ax, title, img in zip(axs, titles, shown):
        ax.imshow(img)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle(
        f"ISO 6400 mid-tone ({r},{c}), shared 1-99% stretch; {mode}",
        fontsize=9,
    )
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT_VERIFY.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    fig.savefig(OUT_VERIFY, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
