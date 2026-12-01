"""Partial ISP through demosaic: linear camera RGB in [0, 1], no CCM/tone."""

from __future__ import annotations

import numpy as np

from isp.calibration import Calibration, ensure_maps
from isp.stages.black import apply_black_level
from isp.stages.defective import correct_defective
from isp.stages.demosaic import demosaic_mhc
from isp.stages.shading import apply_shading
from isp.stages.white_balance import white_balance_mosaic


def mosaic_to_linear_rgb(
    mosaic_dn: np.ndarray,
    cal: Calibration,
    *,
    demosaic=demosaic_mhc,
    origin: tuple[int, int] = (0, 0),
) -> np.ndarray:
    """DN mosaic -> linear RGB after DPC, black, shading, WB, demosaic.

    ``origin=(r0, c0)`` selects the matching window of the full-frame shading
    and defective maps so cropped training patches get the right gains.
    """
    if cal.shading_mosaic is None or cal.defective_mask is None:
        cal = ensure_maps(cal)
    mosaic_dn = np.asarray(mosaic_dn, dtype=float)
    r0, c0 = (int(origin[0]), int(origin[1]))
    h, w = mosaic_dn.shape[:2]
    h, w = h - h % 2, w - w % 2
    mosaic_dn = mosaic_dn[:h, :w]
    shade = cal.shading_mosaic[r0 : r0 + h, c0 : c0 + w]
    mask = cal.defective_mask[r0 : r0 + h, c0 : c0 + w]
    x = correct_defective(mosaic_dn, mask)
    x = apply_black_level(x, cal.black_level_dn, cal.white_level_dn)
    x = np.clip(apply_shading(x, shade), 0.0, 1.0)
    x = white_balance_mosaic(x, cal.wb_gains)
    return demosaic(x)
