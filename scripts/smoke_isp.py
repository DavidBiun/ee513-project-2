"""Smoke-test the ISP on a center crop of one burst frame.

    uv run python project_2/scripts/smoke_isp.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from isp import PipelineConfig, ensure_maps, load_calibration, load_rggb, run_isp  # noqa: E402

RAW = ROOT / "images" / "burst_01_iso250" / "DSC_0005.NEF"
OUT = ROOT / "calibration" / "smoke_isp.png"
CROP = 512  # mosaic pixels on a side (even)


def main() -> None:
    cal = ensure_maps(load_calibration())
    mosaic, info = load_rggb(RAW)
    print(f"loaded {RAW.name} layout={info['layout']} shape={mosaic.shape}")

    h, w = mosaic.shape
    y0 = (h - CROP) // 2 // 2 * 2
    x0 = (w - CROP) // 2 // 2 * 2
    tile = mosaic[y0 : y0 + CROP, x0 : x0 + CROP]

    # Trim correction maps to the same crop for this smoke path.
    from dataclasses import replace

    cal = replace(
        cal,
        shading_mosaic=None
        if cal.shading_mosaic is None
        else cal.shading_mosaic[y0 : y0 + CROP, x0 : x0 + CROP],
        defective_mask=None
        if cal.defective_mask is None
        else cal.defective_mask[y0 : y0 + CROP, x0 : x0 + CROP],
        wb_gains=tuple(info["as_shot_wb"]),
    )

    rgb, stages = run_isp(
        tile,
        cal=cal,
        config=PipelineConfig(return_stages=True, denoise="bilateral"),
    )
    print(f"output {rgb.shape} range [{rgb.min():.3f}, {rgb.max():.3f}]")
    print(f"stages: {', '.join(stages)}")
    print(f"defective in crop: {int(cal.defective_mask.sum()) if cal.defective_mask is not None else 0}")

    try:
        import imageio.v2 as imageio

        OUT.parent.mkdir(parents=True, exist_ok=True)
        imageio.imwrite(OUT, np.round(rgb * 255).astype(np.uint8))
        print(f"wrote {OUT}")
    except Exception as exc:  # noqa: BLE001
        print(f"skip png write: {exc}")


if __name__ == "__main__":
    main()
