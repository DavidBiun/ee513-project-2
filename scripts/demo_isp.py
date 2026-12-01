"""CLI demo for the Project 2 video: raw in, stages out.

    uv run python project_2/scripts/demo_isp.py path/to/file.NEF
    uv run python project_2/scripts/demo_isp.py   # uses a burst frame
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from imaging.psu import linear_to_srgb  # noqa: E402
from isp import PipelineConfig, ensure_maps, load_calibration, load_rggb, run_isp  # noqa: E402


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    raw_path = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        ROOT / "images" / "burst_01_iso250" / "DSC_0005.NEF"
    )
    out_dir = ROOT / "calibration" / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)

    cal = ensure_maps(load_calibration())
    mosaic, info = load_rggb(raw_path)
    # Center 1024 for a snappy demo.
    size = 1024
    y0 = (mosaic.shape[0] - size) // 2 // 2 * 2
    x0 = (mosaic.shape[1] - size) // 2 // 2 * 2
    tile = mosaic[y0 : y0 + size, x0 : x0 + size]
    from dataclasses import replace

    cal = replace(
        cal,
        shading_mosaic=cal.shading_mosaic[y0 : y0 + size, x0 : x0 + size],
        defective_mask=cal.defective_mask[y0 : y0 + size, x0 : x0 + size],
        wb_gains=tuple(info["as_shot_wb"]),
    )

    rgb, stages = run_isp(
        tile, cal=cal, config=PipelineConfig(return_stages=True, denoise="bilateral"),
    )
    print(f"{raw_path.name} -> {rgb.shape}, stages: {list(stages)}")

    # Linear stages need preview gamma or they look black on an sRGB display.
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.4))
    axs[0].imshow(linear_to_srgb(stages["02_black"]), cmap="gray", vmin=0, vmax=1)
    axs[0].set_title("after black (preview γ)")
    axs[1].imshow(linear_to_srgb(np.clip(stages["05_demosaic"], 0, 1)))
    axs[1].set_title("after MHC (preview γ)")
    axs[2].imshow(rgb)
    axs[2].set_title("full ISP out")
    for ax in axs:
        ax.axis("off")
    fig.suptitle(f"Project 2 ISP demo — {raw_path.name}")
    fig.tight_layout()
    path = out_dir / "demo_stages.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
