"""Assignment 5: demosaicing against a quarter-resolution ground truth.

Capture: project_2/images/a05_foliage.NEF, one base-ISO frame of a detail scene.

Items run in order. An item that is not written yet raises NotImplementedError,
which stops the run there; everything computed before it is still written to
assignment_05_results.tex, so the report can \\input it as the items fill in.

Run from anywhere:  .venv\\Scripts\\python.exe project_2\\assignment_05\\demosaic_report.py

Pick one crop box interactively (zoom/pan, click to center):
  .venv\\Scripts\\python.exe project_2\\assignment_05\\demosaic_report.py pick
  .venv\\Scripts\\python.exe project_2\\assignment_05\\demosaic_report.py pick failure
      (failure opens linked bilinear | MHC views; pan/zoom one, both move)
"""

import sys
from pathlib import Path

import matplotlib

# Agg for batch figures; TkAgg when launching the crop-box picker.
_PICK = len(sys.argv) > 1 and sys.argv[1] in ("pick", "--pick")
_PICK_WHICH = "failure" if (_PICK and len(sys.argv) > 2 and sys.argv[2] == "failure") else "edge"
matplotlib.use("TkAgg" if _PICK else "Agg")
import matplotlib.pyplot as plt
import numpy as np

from imaging import demosaic, psu
from imaging.color import to_display
from imaging.raw import block_reduce, linear_rgb, load_raw, saturation_code

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIG_DIR = HERE / "figures"
FIG_DPI = 300
RESULTS_TEX = HERE / "assignment_05_results.tex"
RAW_PATH = ROOT / "project_2" / "images" / "a05_foliage.NEF"

# Lecture 7 make_figures.py and psu_imaging.py, from Canvas Slides. Not in the repo yet.
SLIDES_DIR = ROOT / "slides" / "07 Demosaicing"

MARGIN = 4
# Side length of the square crop centered on each click (reference pixels).
CROP_SIZE = 64
# (row0, row1, col0, col1) on the quarter-resolution reference, chosen by eye.
EDGE_BOX = (886, 998, 230, 342)
FAILURE_BOX = (1086, 1158, 1781, 1853)


# Part 1: a reference you can trust

def item01_cfa(results):
    """Read the CFA layout and align the mosaic so the top-left site is red."""
    bayer, layout, black, white = load_raw(RAW_PATH)
    red = layout.index("R")
    row_off, col_off = red // 2, red % 2
    aligned = bayer[row_off:, col_off:]
    h, w = aligned.shape
    aligned = aligned[:h - h % 2, :w - w % 2]

    tile = [[layout[2 * ((r + row_off) % 2) + (c + col_off) % 2] for c in (0, 1)] for r in (0, 1)]
    aligned_layout = "".join(tile[0] + tile[1])
    assert aligned_layout == "RGGB", f"{layout} shifted by ({row_off}, {col_off}) is {aligned_layout}"

    print(f"CFA {layout}, offset {row_off} row(s), {col_off} col(s); "
          f"aligned mosaic {aligned.shape[0]} x {aligned.shape[1]}")
    results["CFAPattern"] = layout
    results["CFARowOffset"] = row_off
    results["CFAColOffset"] = col_off
    results["_mosaic"] = aligned
    results["_black"] = black
    results["_white"] = white


def item02_reference(results):
    """Quarter-resolution ground truth: black removed, scaled to [0, 1], one pixel per 2x2 block."""
    mosaic = results["_mosaic"].astype(np.float64)
    black = results["_black"]
    peak, fraction, brightest = saturation_code(RAW_PATH, results["_white"])
    saturation = float(peak) if peak is not None else results["_white"]

    scaled = np.clip((mosaic - black) / (saturation - black), 0, 1)
    ref = np.stack([
        scaled[0::2, 0::2],
        0.5 * (scaled[0::2, 1::2] + scaled[1::2, 0::2]),
        scaled[1::2, 1::2],
    ], axis=-1)

    fig, ax = plt.subplots(figsize=(8, 8 * ref.shape[0] / ref.shape[1]))
    ax.imshow(to_display(ref))
    ax.axis("off")
    fig.savefig(FIG_DIR / "a05_reference.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)

    clipped = float(np.mean(ref >= 1.0))
    print(f"black {black:.1f}, saturation {saturation:.0f} "
          f"({'histogram spike' if peak is not None else 'file white level'}), "
          f"reference {ref.shape[0]} x {ref.shape[1]}, {100 * clipped:.3f}% of values at 1")
    results["BlackLevel"] = f"{black:.1f}"
    results["SaturationCode"] = f"{saturation:.0f}"
    results["ReferenceHeight"] = ref.shape[0]
    results["ReferenceWidth"] = ref.shape[1]
    results["ReferenceClippedPct"] = f"{100 * clipped:.3f}"
    results["_reference"] = ref


def item03_round_trip(results):
    """Re-mosaic the reference and assert the sampled sites return it unchanged."""
    ref = results["_reference"]
    h, w = ref.shape[0] - ref.shape[0] % 2, ref.shape[1] - ref.shape[1] % 2
    ref = ref[:h, :w]

    # RGGB: (row parity, col parity) -> channel
    sites = {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 2}
    mosaic = np.empty((h, w), dtype=ref.dtype)
    for (r, c), ch in sites.items():
        mosaic[r::2, c::2] = ref[r::2, c::2, ch]

    worst = 0.0
    for (r, c), ch in sites.items():
        diff = np.abs(mosaic[r::2, c::2] - ref[r::2, c::2, ch])
        worst = max(worst, float(diff.max()))
        assert np.array_equal(mosaic[r::2, c::2], ref[r::2, c::2, ch]), \
            f"site ({r}, {c}) channel {'RGB'[ch]} off by up to {diff.max():.3g}"
    n_sites = mosaic.size

    print(f"re-mosaic {h} x {w}, {n_sites} sites read back exactly (max error {worst:g})")
    results["RemosaicHeight"] = h
    results["RemosaicWidth"] = w
    results["RoundTripMaxError"] = f"{worst:g}"
    results["_reference"] = ref
    results["_ref_mosaic"] = mosaic


# Part 2: two algorithms

def item08_kernels(results):
    """Print the four MHC filter patterns."""
    for name, kernel in demosaic.MHC_KERNELS.items():
        print(f"{name}:")
        print(kernel)
        print()


def item09_side_by_side(results):
    """Demosaic the re-mosaiced reference with bilinear and MHC; write three PNGs."""
    mosaic = results["_ref_mosaic"]
    ref = results["_reference"]
    bil = demosaic.bilinear(mosaic)
    mhc = demosaic.mhc(mosaic)

    # One shared scale so the three panels match when placed side by side.
    scale = float(np.percentile(ref, 99.0))
    for name, img in (("a05_reference", ref), ("a05_bilinear", bil), ("a05_mhc", mhc)):
        path = FIG_DIR / f"{name}.png"
        plt.imsave(path, to_display(img, scale=scale), dpi=FIG_DPI)
        print(f"wrote {path.name} {img.shape[0]} x {img.shape[1]}")

    results["_bilinear"] = bil
    results["_mhc"] = mhc

    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    for ax, name, img in zip(axs, ("a05_reference", "a05_bilinear", "a05_mhc"), (ref, bil, mhc)):
        ax.imshow(to_display(img, scale=scale))
        ax.axis("off")
        ax.set_title(name)
    fig.savefig(FIG_DIR / "a05_side_by_side.png", dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def item10_reference_check(results):
    """Largest absolute difference from the lecture 7 bilinear_demosaic and mhc_demosaic."""
    import importlib.util

    candidates = [
        SLIDES_DIR / "make_figures.py",
        ROOT / "notebooks" / "07_make_figures.py",
        ROOT / "notebooks" / "make_figures.py",
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError(
            f"make_figures.py not found under {SLIDES_DIR} or notebooks/"
        )

    # Canvas ships make_figures.py next to psu_imaging.py; the notebooks copy
    # keeps psu_imaging in notebooks/. Preload so the lecture file's import hits
    # sys.modules even when it prepends the repo root to sys.path.
    for parent in (path.parent, ROOT / "notebooks"):
        s = str(parent)
        if s not in sys.path:
            sys.path.insert(0, s)
    import psu_imaging  # noqa: F401

    spec = importlib.util.spec_from_file_location("a05_lecture_make_figures", path)
    mf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mf)

    mosaic = results["_mosaic"].astype(np.float64)
    bil_diff = float(np.max(np.abs(demosaic.bilinear(mosaic) - mf.bilinear_demosaic(mosaic))))
    mhc_diff = float(np.max(np.abs(demosaic.mhc(mosaic) - mf.mhc_demosaic(mosaic))))

    print(f"vs {path.name}: bilinear max |diff| {bil_diff:.6g}, "
          f"mhc max |diff| {mhc_diff:.6g}")
    results["BilinearRefMaxDiff"] = f"{bil_diff:.6g}"
    results["MhcRefMaxDiff"] = f"{mhc_diff:.6g}"



def item12_sites_unchanged(results):
    """Both methods return the measured sites exactly."""
    # item09 demosaiced the remosaic, not the full-sensor mosaic.
    mosaic = results["_ref_mosaic"]
    # RGGB: (row parity, col parity) -> channel that was measured there.
    sites = {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 2}
    for name, img in (("bilinear", results["_bilinear"]), ("mhc", results["_mhc"])):
        for (r, c), ch in sites.items():
            measured = mosaic[r::2, c::2]
            got = img[r::2, c::2, ch]
            diff = np.abs(got - measured)
            assert np.array_equal(got, measured), (
                f"{name} site ({r}, {c}) channel {'RGB'[ch]} "
                f"off by up to {diff.max():.3g}"
            )
    print("bilinear and mhc measured sites unchanged")


# Part 3: what the correction is worth

def item13_psnr(results):
    """PSNR of both methods, whole frame and interior (MARGIN excluded), peak 1.0."""
    # Same metric as lecture / psu_imaging: MSE after clip to [0, 1], peak 1.0.
    ref = results["_reference"]
    bil = results["_bilinear"]
    mhc = results["_mhc"]
    peak = 1.0

    ref_i = demosaic.interior(ref, MARGIN)
    bil_i = demosaic.interior(bil, MARGIN)
    mhc_i = demosaic.interior(mhc, MARGIN)

    scores = {
        "PsnrBilinearFull": psu.psnr(bil, ref, peak=peak),
        "PsnrMhcFull": psu.psnr(mhc, ref, peak=peak),
        "PsnrBilinearInterior": psu.psnr(bil_i, ref_i, peak=peak),
        "PsnrMhcInterior": psu.psnr(mhc_i, ref_i, peak=peak),
    }
    for key, val in scores.items():
        results[key] = f"{val:.2f}"
    results["PsnrPeak"] = f"{peak:g}"
    results["PsnrMargin"] = MARGIN

    print(f"PSNR (peak {peak:g}, margin {MARGIN}):")
    print(f"  {'':12s} {'full':>8s} {'interior':>8s}")
    print(f"  {'bilinear':12s} {scores['PsnrBilinearFull']:8.2f} "
          f"{scores['PsnrBilinearInterior']:8.2f}")
    print(f"  {'mhc':12s} {scores['PsnrMhcFull']:8.2f} "
          f"{scores['PsnrMhcInterior']:8.2f}")


def item15_quieter(results):
    """Box-average the reference by 2, re-mosaic, and score both methods again."""
    ref = results["_reference"]
    # Per-channel 2x2 mean: halves noise std (four independent samples).
    quiet = np.stack(
        [block_reduce(ref[..., c], 2, "mean") for c in range(3)],
        axis=-1,
    )
    h, w = quiet.shape[0] - quiet.shape[0] % 2, quiet.shape[1] - quiet.shape[1] % 2
    quiet = quiet[:h, :w]

    sites = {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 2}
    mosaic = np.empty((h, w), dtype=quiet.dtype)
    for (r, c), ch in sites.items():
        mosaic[r::2, c::2] = quiet[r::2, c::2, ch]

    bil = demosaic.bilinear(mosaic)
    mhc = demosaic.mhc(mosaic)
    peak = 1.0
    quiet_i = demosaic.interior(quiet, MARGIN)
    bil_i = demosaic.interior(bil, MARGIN)
    mhc_i = demosaic.interior(mhc, MARGIN)

    scores = {
        "PsnrBilinearQuietFull": psu.psnr(bil, quiet, peak=peak),
        "PsnrMhcQuietFull": psu.psnr(mhc, quiet, peak=peak),
        "PsnrBilinearQuietInterior": psu.psnr(bil_i, quiet_i, peak=peak),
        "PsnrMhcQuietInterior": psu.psnr(mhc_i, quiet_i, peak=peak),
    }
    for key, val in scores.items():
        results[key] = f"{val:.2f}"

    print(f"quieter reference {h} x {w} (2x2 box avg of ref, margin {MARGIN}):")
    print(f"  {'':12s} {'full':>8s} {'interior':>8s}")
    print(f"  {'bilinear':12s} {scores['PsnrBilinearQuietFull']:8.2f} "
          f"{scores['PsnrBilinearQuietInterior']:8.2f}")
    print(f"  {'mhc':12s} {scores['PsnrMhcQuietFull']:8.2f} "
          f"{scores['PsnrMhcQuietInterior']:8.2f}")


def _box_from_center(row, col, size, shape):
    """Axis-aligned (row0, row1, col0, col1) of side `size`, clamped to `shape`."""
    h, w = shape[:2]
    size = int(min(size, h, w))
    r0 = int(np.clip(round(row) - size // 2, 0, h - size))
    c0 = int(np.clip(round(col) - size // 2, 0, w - size))
    return (r0, r0 + size, c0, c0 + size)


def pick_crop_box(ref, which="edge", size=CROP_SIZE):
    """Zoomable / pannable reference; click once to center a single crop box.

    `which` is ``\"edge\"`` (near-horizontal/vertical edge) or ``\"failure\"``.
    Toolbar: pan and zoom. Mouse wheel zooms toward the cursor. Left-click
    centers the box. Keys: [ / ] resize, Enter or q accept.
    Returns (row0, row1, col0, col1).
    """
    from matplotlib.patches import Rectangle

    if which not in ("edge", "failure"):
        raise ValueError(f"which must be 'edge' or 'failure', got {which!r}")

    display = to_display(ref)
    h, w = ref.shape[:2]
    const_name = "EDGE_BOX" if which == "edge" else "FAILURE_BOX"
    color = "#00e5ff" if which == "edge" else "#ff6b00"
    state = {"size": int(size), "box": None}
    rect = {"patch": None}

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(display)
    ax.set_title(f"pick {const_name}: near-H/V edge" if which == "edge"
                 else f"pick {const_name}: where MHC fails")
    fig.canvas.manager.set_window_title(f"a05 crop picker ({which})")

    status = ax.figure.text(
        0.5, 0.01, "", ha="center", va="bottom", fontsize=10, family="monospace",
    )

    def _refresh_status():
        box = state["box"]
        status.set_text(
            f"{const_name}  size={state['size']}  "
            f"[ / ] resize   click center   Enter accept\n"
            f"{const_name} = {box}"
        )
        fig.canvas.draw_idle()

    def _draw_rect(box):
        if rect["patch"] is not None:
            rect["patch"].remove()
            rect["patch"] = None
        if box is None:
            return
        r0, r1, c0, c1 = box
        rect["patch"] = Rectangle(
            (c0 - 0.5, r0 - 0.5), c1 - c0, r1 - r0,
            fill=False, ec=color, lw=1.5,
        )
        ax.add_patch(rect["patch"])

    def on_click(event):
        if event.inaxes is not ax or event.button != 1:
            return
        if event.xdata is None or event.ydata is None:
            return
        # Ignore clicks while toolbar zoom/pan is active.
        mode = getattr(fig.canvas.toolbar, "mode", "")
        if mode:
            return
        state["box"] = _box_from_center(event.ydata, event.xdata, state["size"], ref.shape)
        _draw_rect(state["box"])
        _refresh_status()

    def on_scroll(event):
        if event.inaxes is not ax:
            return
        x = ax.get_xlim()
        y = ax.get_ylim()
        scale = 0.8 if event.step > 0 else 1.25
        cx, cy = event.xdata, event.ydata
        if cx is None or cy is None:
            return
        ax.set_xlim(cx + (x[0] - cx) * scale, cx + (x[1] - cx) * scale)
        ax.set_ylim(cy + (y[0] - cy) * scale, cy + (y[1] - cy) * scale)
        fig.canvas.draw_idle()

    def on_key(event):
        if event.key == "[":
            state["size"] = max(16, state["size"] - 8)
            if state["box"] is not None:
                r0, r1, c0, c1 = state["box"]
                state["box"] = _box_from_center(
                    (r0 + r1) / 2, (c0 + c1) / 2, state["size"], ref.shape,
                )
                _draw_rect(state["box"])
            _refresh_status()
        elif event.key == "]":
            state["size"] = min(min(h, w), state["size"] + 8)
            if state["box"] is not None:
                r0, r1, c0, c1 = state["box"]
                state["box"] = _box_from_center(
                    (r0 + r1) / 2, (c0 + c1) / 2, state["size"], ref.shape,
                )
                _draw_rect(state["box"])
            _refresh_status()
        elif event.key in ("enter", "q"):
            plt.close(fig)

    _refresh_status()
    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("scroll_event", on_scroll)
    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show(block=True)

    print("Paste into demosaic_report.py:", flush=True)
    print(f"{const_name} = {state['box']}", flush=True)
    return state["box"]


def pick_crop_box_compare(bil, mhc_img, ref=None, size=CROP_SIZE):
    """Linked bilinear | MHC viewer; pan/zoom either pane, both stay matched.

    Built for picking FAILURE_BOX: find where MHC's gradient correction is no
    better (or worse) than bilinear. Axes share x/y, so toolbar pan/zoom and
    scroll-wheel zoom on one mirror on the other. Click either pane to center
    the crop; [ / ] resize; Enter or q accept.
    Returns (row0, row1, col0, col1).
    """
    from matplotlib.patches import Rectangle

    if bil.shape != mhc_img.shape:
        raise ValueError(f"shape mismatch: bil {bil.shape} vs mhc {mhc_img.shape}")
    h, w = bil.shape[:2]
    scale = float(np.percentile(ref if ref is not None else bil, 99.0))
    bil_d = to_display(bil, scale=scale)
    mhc_d = to_display(mhc_img, scale=scale)

    state = {"size": int(size), "box": None}
    rects = {"bil": None, "mhc": None}
    color = "#ff6b00"

    fig, (ax_bil, ax_mhc) = plt.subplots(
        1, 2, figsize=(16, 8), sharex=True, sharey=True,
    )
    ax_bil.imshow(bil_d)
    ax_mhc.imshow(mhc_d)
    ax_bil.set_title("bilinear (drive pan/zoom here or on MHC)")
    ax_mhc.set_title("MHC (linked)")
    fig.suptitle("FAILURE_BOX: where MHC does not help (or is worse)", fontsize=11)
    fig.canvas.manager.set_window_title("a05 compare picker (failure)")

    status = fig.text(
        0.5, 0.01, "", ha="center", va="bottom", fontsize=10, family="monospace",
    )

    def _refresh_status():
        status.set_text(
            f"FAILURE_BOX  size={state['size']}  "
            f"[ / ] resize   click either pane   Enter accept\n"
            f"FAILURE_BOX = {state['box']}"
        )
        fig.canvas.draw_idle()

    def _draw_rects(box):
        for key, ax in (("bil", ax_bil), ("mhc", ax_mhc)):
            if rects[key] is not None:
                rects[key].remove()
                rects[key] = None
            if box is None:
                continue
            r0, r1, c0, c1 = box
            rects[key] = Rectangle(
                (c0 - 0.5, r0 - 0.5), c1 - c0, r1 - r0,
                fill=False, ec=color, lw=1.5,
            )
            ax.add_patch(rects[key])

    def on_click(event):
        if event.inaxes not in (ax_bil, ax_mhc) or event.button != 1:
            return
        if event.xdata is None or event.ydata is None:
            return
        mode = getattr(fig.canvas.toolbar, "mode", "")
        if mode:
            return
        state["box"] = _box_from_center(event.ydata, event.xdata, state["size"], bil.shape)
        _draw_rects(state["box"])
        _refresh_status()

    def on_scroll(event):
        if event.inaxes not in (ax_bil, ax_mhc):
            return
        ax = event.inaxes
        x, y = ax.get_xlim(), ax.get_ylim()
        scale_z = 0.8 if event.step > 0 else 1.25
        cx, cy = event.xdata, event.ydata
        if cx is None or cy is None:
            return
        # sharex/sharey propagate to the other pane.
        ax.set_xlim(cx + (x[0] - cx) * scale_z, cx + (x[1] - cx) * scale_z)
        ax.set_ylim(cy + (y[0] - cy) * scale_z, cy + (y[1] - cy) * scale_z)
        fig.canvas.draw_idle()

    def on_key(event):
        if event.key == "[":
            state["size"] = max(16, state["size"] - 8)
            if state["box"] is not None:
                r0, r1, c0, c1 = state["box"]
                state["box"] = _box_from_center(
                    (r0 + r1) / 2, (c0 + c1) / 2, state["size"], bil.shape,
                )
                _draw_rects(state["box"])
            _refresh_status()
        elif event.key == "]":
            state["size"] = min(min(h, w), state["size"] + 8)
            if state["box"] is not None:
                r0, r1, c0, c1 = state["box"]
                state["box"] = _box_from_center(
                    (r0 + r1) / 2, (c0 + c1) / 2, state["size"], bil.shape,
                )
                _draw_rects(state["box"])
            _refresh_status()
        elif event.key in ("enter", "q"):
            plt.close(fig)

    _refresh_status()
    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("scroll_event", on_scroll)
    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show(block=True)

    print("Paste into demosaic_report.py:", flush=True)
    print(f"FAILURE_BOX = {state['box']}", flush=True)
    return state["box"]


def crop_figure(ref, bil, mhc_img, box, out_path, title):
    """Magnified crops of reference, bilinear, MHC, with the absolute error of each."""
    r0, r1, c0, c1 = box
    scale = float(np.percentile(ref, 99.0))
    names = ("reference", "bilinear", "MHC")
    imgs = (ref, bil, mhc_img)
    ref_crop = ref[r0:r1, c0:c1]

    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.2))
    errs = []
    for j, (name, img) in enumerate(zip(names, imgs)):
        crop = img[r0:r1, c0:c1]
        axes[0, j].imshow(to_display(crop, scale=scale), interpolation="nearest")
        axes[0, j].set_title(name, fontsize=10)
        err = np.abs(crop - ref_crop).mean(axis=2)
        errs.append(err)

    # Shared color scale so the two methods are comparable; titles carry each
    # method's own MAE / max so the numbers are not identical by construction.
    vmax = float(max(errs[1].max(), errs[2].max(), 1e-6))
    for j, err in enumerate(errs):
        axes[1, j].imshow(err, cmap="magma", vmin=0, vmax=vmax, interpolation="nearest")
        if j == 0:
            axes[1, j].set_title("(zero by definition)", fontsize=9)
        else:
            mae = float(err.mean())
            emax = float(err.max())
            axes[1, j].set_title(f"MAE={mae:.4g}  max={emax:.4g}", fontsize=9)

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{title}  (error color scale 0–{vmax:.3g})", fontsize=10.5, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path.name} box={box} "
          f"bil MAE={errs[1].mean():.4g}  mhc MAE={errs[2].mean():.4g}  "
          f"scale vmax={vmax:.4g}")


def item17_edge_crop(results):
    """A near-vertical or near-horizontal edge, at EDGE_BOX."""
    if EDGE_BOX is None:
        raise ValueError("EDGE_BOX is None; run: demosaic_report.py pick")
    path = FIG_DIR / "a05_edge_crop.png"
    crop_figure(
        results["_reference"], results["_bilinear"], results["_mhc"],
        EDGE_BOX, path,
        "Near-H/V edge: crops (top) and absolute error vs reference (bottom)",
    )
    results["EdgeBox"] = str(EDGE_BOX)


def item18_failure_crop(results):
    """Somewhere the gradient correction doesn't help, at FAILURE_BOX."""
    if FAILURE_BOX is None:
        raise ValueError("FAILURE_BOX is None; run: demosaic_report.py pick failure")
    path = FIG_DIR / "a05_failure_crop.png"
    crop_figure(
        results["_reference"], results["_bilinear"], results["_mhc"],
        FAILURE_BOX, path,
        "Where MHC does not help: crops (top) and absolute error vs reference (bottom)",
    )
    results["FailureBox"] = str(FAILURE_BOX)


def write_results(results):
    """Write every value in `results` as a \\newcommand so the report can \\input it."""
    raise NotImplementedError


ITEMS = [
    item01_cfa,
    item02_reference,
    item03_round_trip,
    item08_kernels,
    item09_side_by_side,
    item10_reference_check,
    item12_sites_unchanged,
    item13_psnr,
    item15_quieter,
    item17_edge_crop,
    item18_failure_crop,
]


def main():
    FIG_DIR.mkdir(exist_ok=True)
    results = {}
    try:
        for item in ITEMS:
            print(f"--- {item.__name__}")
            item(results)
    except NotImplementedError:
        print(f"stopped at {item.__name__}: not written yet")
    finally:
        try:
            write_results(results)
        except NotImplementedError:
            pass


def main_pick(which="edge"):
    """Build imagery and open a crop picker (`edge` on reference, `failure` compare)."""
    print(f"building imagery; picking {which}…", flush=True)
    results = {}
    item01_cfa(results)
    item02_reference(results)
    if which == "edge":
        print("opening reference picker…", flush=True)
        return pick_crop_box(results["_reference"], which="edge", size=CROP_SIZE)

    item03_round_trip(results)
    print("demosaicing for linked bilinear | MHC picker…", flush=True)
    mosaic = results["_ref_mosaic"]
    bil = demosaic.bilinear(mosaic)
    mhc = demosaic.mhc(mosaic)
    print("opening compare picker (pan/zoom either pane; both stay linked)…", flush=True)
    return pick_crop_box_compare(bil, mhc, ref=results["_reference"], size=CROP_SIZE)


if __name__ == "__main__":
    if _PICK:
        main_pick(_PICK_WHICH)
    else:
        main()
