"""PSNR / SSIM helpers used by Project 2 evaluation scripts."""

from __future__ import annotations

import numpy as np

from imaging.metrics import psnr as unclipped_psnr


def psnr(a: np.ndarray, b: np.ndarray, peak: float = 1.0) -> float:
    return unclipped_psnr(a, b, peak=peak)


def ssim(a: np.ndarray, b: np.ndarray, peak: float = 1.0) -> float:
    """Mean SSIM over channels (or on a 2-D pair)."""
    from skimage.metrics import structural_similarity

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    data_range = float(peak)
    if a.ndim == 2:
        return float(structural_similarity(a, b, data_range=data_range))
    scores = [
        structural_similarity(a[..., c], b[..., c], data_range=data_range)
        for c in range(a.shape[-1])
    ]
    return float(np.mean(scores))


def interior(img: np.ndarray, margin: int) -> np.ndarray:
    if margin <= 0:
        return img
    return img[margin:-margin, margin:-margin]
