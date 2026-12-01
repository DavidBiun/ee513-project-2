"""Ambition: Noise2Noise on real burst frame pairs vs supervised DnCNN.

Train a second residual DnCNN with no clean target: input = frame i, target =
frame j from the same aligned burst, after the shared mosaic→linear-RGB ISP.
Score both nets on the Part B held-out bursts (frame 0 vs burst mean).

    uv run python project_2/scripts/train_and_eval_noise2noise.py
    uv run python project_2/scripts/train_and_eval_noise2noise.py --skip-train
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from isp import ensure_maps, load_calibration  # noqa: E402
from isp.burst import average_burst  # noqa: E402
from isp.learned import (  # noqa: E402
    DEFAULT_CHANNELS,
    DEFAULT_DEPTH,
    count_parameters,
    denoise_image,
    load_checkpoint,
    save_checkpoint,
    torch_device,
    train_denoiser_n2n,
)
from isp.linear_rgb import mosaic_to_linear_rgb  # noqa: E402
from isp.metrics_ext import psnr, ssim  # noqa: E402
from isp.stages.denoise import denoise_bilateral  # noqa: E402

IMAGES = ROOT / "images"
OUT_DIR = ROOT / "calibration"
CKPT_SUP = OUT_DIR / "dncnn_pg.pt"
CKPT_N2N = OUT_DIR / "dncnn_n2n.pt"
RESULTS = ROOT / "results2.json"
DETAIL = OUT_DIR / "part_ambition_n2n.json"
FIG = OUT_DIR / "n2n_vs_supervised_crop.png"

# High-ISO bursts only: ISO-250 pairs are near-clean and pull the net toward
# identity. Exclude eval frame 0 so the held-out noisy input is never a source.
TRAIN_BURSTS = [
    (IMAGES / "burst_02_iso1600", 1600, (0,)),
    (IMAGES / "burst_03_iso6400", 6400, (0,)),
]
EVAL_BURSTS = [
    (IMAGES / "burst_02_iso1600", 1600),
    (IMAGES / "burst_03_iso6400", 6400),
]
CROP = 768
N_STEPS = 4000
EVAL_FRAME = 0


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
    a = np.clip(np.asarray(a, dtype=np.float32), 0.0, 1.0)
    b = np.clip(np.asarray(b, dtype=np.float32), 0.0, 1.0)
    ta = torch.from_numpy(np.moveaxis(a, -1, 0))[None]
    tb = torch.from_numpy(np.moveaxis(b, -1, 0))[None]
    with torch.no_grad():
        return float(metric(ta, tb))


def build_n2n_bank() -> list[dict]:
    bank = []
    for folder, iso, exclude in TRAIN_BURSTS:
        print(f"loading {folder.name} for N2N (exclude frames {exclude})")
        burst = average_burst(folder)
        bank.append(
            {
                "name": folder.name,
                "iso": iso,
                "aligned": burst["aligned"],
                "exclude_frames": tuple(exclude),
                "n_frames": burst["n_frames"],
            }
        )
        print(
            f"  N={burst['n_frames']} aligned; "
            f"usable={burst['n_frames'] - len(exclude)} frames"
        )
    return bank


def eval_pair(net_sup, net_n2n, cal, folder: Path, iso: int, device) -> dict:
    burst = average_burst(folder)
    gt_full = mosaic_to_linear_rgb(burst["mean"], cal)
    noisy_full = mosaic_to_linear_rgb(burst["aligned"][EVAL_FRAME], cal)
    gt = _corner_crop_rgb(gt_full, CROP)
    noisy = _corner_crop_rgb(noisy_full, CROP)
    classical = denoise_bilateral(noisy, sigma_spatial=2.0, sigma_range=0.05)
    out_sup = denoise_image(net_sup, noisy, device=device)
    out_n2n = denoise_image(net_n2n, noisy, device=device)

    row = {
        "burst": folder.name,
        "iso": iso,
        "n_frames": burst["n_frames"],
        "eval_frame": EVAL_FRAME,
        "crop": list(gt.shape),
        "psnr_noisy": psnr(noisy, gt),
        "psnr_classical": psnr(classical, gt),
        "psnr_supervised": psnr(out_sup, gt),
        "psnr_n2n": psnr(out_n2n, gt),
        "ssim_noisy": ssim(noisy, gt),
        "ssim_classical": ssim(classical, gt),
        "ssim_supervised": ssim(out_sup, gt),
        "ssim_n2n": ssim(out_n2n, gt),
        "lpips_noisy": _lpips(noisy, gt),
        "lpips_classical": _lpips(classical, gt),
        "lpips_supervised": _lpips(out_sup, gt),
        "lpips_n2n": _lpips(out_n2n, gt),
        "delta_psnr_n2n_minus_sup_db": psnr(out_n2n, gt) - psnr(out_sup, gt),
    }
    print(
        f"{folder.name}: noisy {row['psnr_noisy']:.2f}  "
        f"bilateral {row['psnr_classical']:.2f}  "
        f"supervised {row['psnr_supervised']:.2f}  "
        f"n2n {row['psnr_n2n']:.2f}  "
        f"(Δ={row['delta_psnr_n2n_minus_sup_db']:+.3f} dB)"
    )
    return row, gt, noisy, classical, out_sup, out_n2n


def save_compare_crop(gt, noisy, classical, out_sup, out_n2n, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    win = 128
    # Pick a mid-tone structured tile (same spirit as Part B failure crop).
    lum = gt.mean(axis=2)
    best, best_rc = -1.0, (0, 0)
    for r in range(0, gt.shape[0] - win, 16):
        for c in range(0, gt.shape[1] - win, 16):
            tile = lum[r : r + win, c : c + win]
            mu, sd = float(tile.mean()), float(tile.std())
            if 0.08 <= mu <= 0.55 and sd > best:
                best, best_rc = sd, (r, c)
    r, c = best_rc
    crops = [
        gt[r : r + win, c : c + win],
        noisy[r : r + win, c : c + win],
        classical[r : r + win, c : c + win],
        out_sup[r : r + win, c : c + win],
        out_n2n[r : r + win, c : c + win],
    ]
    lo, hi = np.percentile(np.clip(crops[0], 0, 1), (1, 99))
    scale = max(hi - lo, 1e-6)
    shown = [np.clip((np.clip(x, 0, 1) - lo) / scale, 0, 1) for x in crops]
    titles = ("GT", "noisy", "bilateral", "supervised", "Noise2Noise")
    fig, axs = plt.subplots(1, 5, figsize=(12, 2.6))
    for ax, title, img in zip(axs, titles, shown):
        ax.imshow(img)
        ax.set_title(title, fontsize=8)
        ax.axis("off")
    fig.suptitle(
        f"Ambition: Noise2Noise vs supervised (mid-tone crop @ ({r},{c}), shared stretch)",
        fontsize=9,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def _mean_std(vals: list[float]) -> list[float]:
    a = np.asarray(vals, dtype=float)
    if a.size == 0:
        return [0.0, 0.0]
    if a.size == 1:
        return [round(float(a[0]), 4), 0.0]
    return [round(float(a.mean()), 4), round(float(a.std(ddof=1)), 4)]


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Load dncnn_n2n.pt instead of training",
    )
    args = parser.parse_args()

    if not CKPT_SUP.is_file():
        raise FileNotFoundError(
            f"missing supervised checkpoint {CKPT_SUP}; "
            "run train_and_eval_denoise.py first"
        )

    cal = ensure_maps(load_calibration())
    device = torch_device()
    print(f"device {device}")

    net_sup, meta_sup = load_checkpoint(CKPT_SUP, device=device)
    print(
        f"loaded supervised {CKPT_SUP.name} "
        f"({meta_sup.get('n_params', count_parameters(net_sup))} params)"
    )

    if args.skip_train and CKPT_N2N.is_file():
        net_n2n, meta_n2n = load_checkpoint(CKPT_N2N, device=device)
        losses = [float(meta_n2n.get("final_loss", 0.0))]
        n_params = count_parameters(net_n2n)
        print(f"loaded N2N {CKPT_N2N.name}; params {n_params}")
        bank_meta = meta_n2n.get("bursts", [])
    else:
        bank = build_n2n_bank()
        print(
            f"training Noise2Noise residual DnCNN "
            f"({DEFAULT_DEPTH}x{DEFAULT_CHANNELS}, {N_STEPS} steps, no clean target)"
        )
        net_n2n, losses = train_denoiser_n2n(
            bank, cal, n_steps=N_STEPS, device=device
        )
        n_params = count_parameters(net_n2n)
        bank_meta = [
            {
                "name": e["name"],
                "iso": e["iso"],
                "n_frames": e["n_frames"],
                "exclude_frames": list(e["exclude_frames"]),
            }
            for e in bank
        ]
        print(f"params {n_params}; final N2N loss {losses[-1]:.6g}")
        save_checkpoint(
            net_n2n,
            CKPT_N2N,
            meta={
                "n_params": n_params,
                "n_steps": N_STEPS,
                "depth": DEFAULT_DEPTH,
                "channels": DEFAULT_CHANNELS,
                "method": "noise2noise_real_burst_pairs",
                "augment": "hflip/vflip/rot90",
                "bursts": bank_meta,
                "final_loss": losses[-1],
            },
        )
        print(f"wrote {CKPT_N2N}")

    rows = []
    last = None
    for folder, iso in EVAL_BURSTS:
        row, *imgs = eval_pair(net_sup, net_n2n, cal, folder, iso, device)
        rows.append(row)
        last = imgs

    if last is not None:
        save_compare_crop(*last, FIG)

    deltas = [r["delta_psnr_n2n_minus_sup_db"] for r in rows]
    detail = {
        "method": "noise2noise_real_burst_pairs",
        "n_params": n_params,
        "n_steps": N_STEPS,
        "depth": DEFAULT_DEPTH,
        "channels": DEFAULT_CHANNELS,
        "final_loss": losses[-1],
        "bursts": bank_meta,
        "eval_frame_excluded_from_train": EVAL_FRAME,
        "eval": rows,
        "mean_delta_psnr_n2n_minus_supervised_db": _mean_std(deltas),
        "figure": str(FIG.relative_to(ROOT)),
    }
    DETAIL.write_text(json.dumps(detail, indent=2) + "\n", encoding="utf-8")

    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    payload["ambition_noise2noise"] = True
    payload["ambition_n2n_psnr_db"] = _mean_std([r["psnr_n2n"] for r in rows])
    payload["ambition_n2n_ssim"] = _mean_std([r["ssim_n2n"] for r in rows])
    lp = [r["lpips_n2n"] for r in rows if r.get("lpips_n2n") is not None]
    payload["ambition_n2n_lpips"] = _mean_std(lp) if lp else None
    payload["ambition_n2n_minus_supervised_psnr_db"] = _mean_std(deltas)
    payload["ambition_n2n_note"] = (
        "Same 10x48 residual DnCNN; train MSE(net(frame_i), frame_j) on real "
        "aligned high-ISO burst pairs (ISO 1600/6400, 4000 steps); eval frame 0 "
        "excluded from train; scored vs burst-mean GT like supervised."
    )
    RESULTS.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {DETAIL}")
    print(f"updated {RESULTS}")
    print(
        "mean ΔPSNR (N2N − supervised) = "
        f"{detail['mean_delta_psnr_n2n_minus_supervised_db'][0]:+.3f} ± "
        f"{detail['mean_delta_psnr_n2n_minus_supervised_db'][1]:.3f} dB"
    )


if __name__ == "__main__":
    main()
