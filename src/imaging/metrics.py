"""Image-quality metrics for characterization.

These are the lab copies: no silent clipping, so filter overshoot and values
outside the nominal peak range still count in the error. The course helper
``psu.psnr`` clips both arguments to [0, 1] before the MSE; use that when you
need to match lecture numbers, and use this module when the number has to
reflect what the algorithm actually produced.
"""

import numpy as np

__all__ = ["mse", "rmse", "psnr"]


def mse(a, b):
    """Mean squared error over all elements, with no clipping."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    return float(np.mean((a - b) ** 2))


def rmse(a, b):
    """Root-mean-square error over all elements, with no clipping."""
    return float(np.sqrt(mse(a, b)))


def psnr(a, b, peak=1.0):
    """Peak signal-to-noise ratio in dB, with no clipping before the MSE.

    ``PSNR = 10 * log10(peak**2 / MSE)``. Returns ``inf`` when the images match
    exactly. ``peak`` is the reference full-scale value (1.0 for linear [0, 1]
    imagery, 255 for 8-bit, etc.).
    """
    err = mse(a, b)
    if err == 0:
        return float("inf")
    peak = float(peak)
    return float(10.0 * np.log10((peak * peak) / err))
