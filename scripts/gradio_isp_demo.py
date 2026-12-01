"""Simple Gradio front end for the Project 2 demo video.

    uv run python project_2/scripts/gradio_isp_demo.py

Opens a local browser UI: pick a sample NEF (or upload one), run the classical
ISP, and compare black-level / demosaic / full output. Optional: skip shading
or put tone before CCM to show a stage before/after.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from imaging.psu import linear_to_srgb  # noqa: E402
from isp import PipelineConfig, ensure_maps, load_calibration, load_rggb, run_isp  # noqa: E402

IMAGES = ROOT / "images"
SAMPLES = {
    "burst ISO 250 (default)": IMAGES / "burst_01_iso250" / "DSC_0005.NEF",
    "burst ISO 1600": IMAGES / "burst_02_iso1600" / "DSC_0029.NEF",
    "burst ISO 6400": IMAGES / "burst_03_iso6400" / "DSC_0048.NEF",
    "foliage detail": IMAGES / "a05_foliage.NEF",
}
CROP = 1024


def _to_u8(rgb: np.ndarray, *, preview_gamma: bool = False) -> np.ndarray:
    """Display helper. Linear ISP stages need preview gamma or they look black."""
    x = np.clip(np.asarray(rgb, dtype=float), 0.0, 1.0)
    if preview_gamma:
        x = linear_to_srgb(x)
    return np.round(x * 255.0).astype(np.uint8)


def _gray_u8(x: np.ndarray, *, preview_gamma: bool = False) -> np.ndarray:
    g = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
    if preview_gamma:
        g = linear_to_srgb(g)
    g8 = np.round(g * 255.0).astype(np.uint8)
    return np.stack([g8, g8, g8], axis=-1)


def _center_tile(mosaic: np.ndarray, size: int = CROP):
    h, w = mosaic.shape
    size = min(size, h - (h % 2), w - (w % 2))
    size -= size % 2
    y0 = (h - size) // 2 // 2 * 2
    x0 = (w - size) // 2 // 2 * 2
    return mosaic[y0 : y0 + size, x0 : x0 + size], (y0, x0)


def run_demo(
    sample_name: str,
    upload_path: str | None,
    skip_shading: bool,
    tone_before_ccm: bool,
):
    import gradio as gr

    raw_path = Path(upload_path) if upload_path else SAMPLES.get(sample_name)
    if raw_path is None or not Path(raw_path).is_file():
        raise gr.Error("Pick a sample or upload a .NEF file.")

    cal = ensure_maps(load_calibration())
    mosaic, info = load_rggb(raw_path)
    tile, (y0, x0) = _center_tile(mosaic)
    cal = replace(
        cal,
        shading_mosaic=cal.shading_mosaic[y0 : y0 + tile.shape[0], x0 : x0 + tile.shape[1]],
        defective_mask=cal.defective_mask[y0 : y0 + tile.shape[0], x0 : x0 + tile.shape[1]],
        wb_gains=tuple(info["as_shot_wb"]),
    )
    cfg = PipelineConfig(
        return_stages=True,
        denoise="bilateral",
        apply_lens_shading=not skip_shading,
        gamma_before_matrix=tone_before_ccm,
    )
    rgb, stages = run_isp(tile, cal=cal, config=cfg)
    note = (
        f"{Path(raw_path).name} | crop {tile.shape[0]}×{tile.shape[1]} | "
        f"as-shot WB {tuple(round(g, 3) for g in info['as_shot_wb'])} | "
        f"shading={'off' if skip_shading else 'on'} | "
        f"tone-before-CCM={'yes' if tone_before_ccm else 'no'}"
    )
    return (
        _gray_u8(stages["02_black"], preview_gamma=True),
        _to_u8(stages["05_demosaic"], preview_gamma=True),
        _to_u8(rgb),  # already display-referred (tone curve applied)
        note,
    )


def main() -> None:
    import gradio as gr

    choices = [k for k, p in SAMPLES.items() if p.is_file()]
    if not choices:
        raise SystemExit("No sample NEFs found under images/")

    with gr.Blocks(title="Project 2 ISP demo") as demo:
        gr.Markdown(
            "# Project 2 — Nikon D5200 raw-to-RGB ISP\n"
            "Classical pipeline on a center crop. Toggle a stage to show before/after.\n\n"
            "Black-level and demosaic panels use a **preview gamma** so linear light "
            "is visible; the full ISP panel is the real tone-mapped output."
        )
        with gr.Row():
            sample = gr.Dropdown(choices, value=choices[0], label="Sample NEF")
            upload = gr.File(label="Or upload a .NEF", file_types=[".NEF", ".nef"])
        with gr.Row():
            skip_shading = gr.Checkbox(label="Skip lens shading", value=False)
            tone_before = gr.Checkbox(label="Tone before CCM (ablation)", value=False)
        go = gr.Button("Run ISP", variant="primary")
        status = gr.Textbox(label="Status", interactive=False)
        with gr.Row():
            out_black = gr.Image(label="After black level (preview γ)", type="numpy")
            out_demo = gr.Image(label="After MHC demosaic (preview γ)", type="numpy")
            out_full = gr.Image(label="Full ISP output (tone-mapped)", type="numpy")

        def _wrap(sample_name, upload_file, skip, tone_first):
            path = None
            if upload_file:
                # Gradio may hand back a path string or a file-like with .name.
                path = getattr(upload_file, "name", upload_file)
            return run_demo(sample_name, path, skip, tone_first)

        go.click(
            _wrap,
            inputs=[sample, upload, skip_shading, tone_before],
            outputs=[out_black, out_demo, out_full, status],
        )

    demo.launch(inbrowser=True)


if __name__ == "__main__":
    main()
