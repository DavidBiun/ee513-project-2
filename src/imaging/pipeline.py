"""The lecture 7 classical pipeline: black level, white balance in the mosaic, demosaic, color matrix, gamma.

From notebooks/07_build_an_isp.ipynb. The notebook defaulted to the simulated camera's
constants in imaging.psu; here black, white, and gains are required, so a real capture
can't silently run with the simulation's calibration. The demosaicer is any function
taking an RGGB mosaic to (H, W, 3).
"""

import numpy as np

from imaging import demosaic as dm
from imaging.psu import linear_to_srgb


def black_level(raw, black, white):
    """Raw digital numbers to [0, 1]: black subtracted, divided by the span, clipped."""
    return np.clip((raw.astype(float) - black) / (white - black), 0, 1)


def white_balance_mosaic(m, gains):
    """Per-site (R, G, B) gains on an RGGB mosaic, before interpolation, clipped to [0, 1]."""
    x = m.copy()
    x[0::2, 0::2] *= gains[0]
    x[0::2, 1::2] *= gains[1]
    x[1::2, 0::2] *= gains[1]
    x[1::2, 1::2] *= gains[2]
    return np.clip(x, 0, 1)


def run_isp(raw, black, white, gains, demosaic=dm.mhc, subtract_black=True,
            gamma_before_matrix=False, ccm=None):
    """RGGB raw in, sRGB-encoded RGB out.

    subtract_black=False divides by white alone, and gamma_before_matrix=True applies
    the matrix to encoded values and returns without a second gamma. Both are the
    lecture's deliberate mis-orderings for the stage ablation.
    """
    if subtract_black:
        m = black_level(raw, black, white)
    else:
        m = np.clip(raw.astype(float) / white, 0, 1)
    m = white_balance_mosaic(m, gains)
    rgb = demosaic(m)
    if ccm is not None:
        if gamma_before_matrix:
            return np.clip(linear_to_srgb(rgb) @ np.asarray(ccm).T, 0, 1)
        rgb = np.clip(rgb @ np.asarray(ccm).T, 0, 1)
    return linear_to_srgb(rgb)
