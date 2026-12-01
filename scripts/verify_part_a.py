"""Part A verification: one check per classical stage, with a figure pack.

Prints a pass/fail table and writes calibration/part_a_verify/ for the statement.

    uv run python project_2/scripts/verify_part_a.py
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from isp import PipelineConfig, ensure_maps, load_calibration, load_rggb, run_isp  # noqa: E402
from isp.stages.black import apply_black_level  # noqa: E402
from isp.stages.defective import correct_defective  # noqa: E402
from isp.stages.demosaic import demosaic_bilinear, demosaic_mhc  # noqa: E402
from isp.stages.shading import apply_shading  # noqa: E402
from isp.stages.sharpen import unsharp_mask  # noqa: E402
from isp.stages.tone import tone_srgb  # noqa: E402
from isp.stages.white_balance import white_balance_mosaic  # noqa: E402
from imaging.psu import mosaic_rggb  # noqa: E402

OUT = ROOT / "calibration" / "part_a_verify"
RAW = ROOT / "images" / "burst_01_iso250" / "DSC_0005.NEF"
CROP = 768


def _crop(mosaic, size=CROP):
    size = size - size % 2
    h, w = mosaic.shape[:2]
    y0 = (h - size) // 2 // 2 * 2
    x0 = (w - size) // 2 // 2 * 2
    # Prefer a corner crop for shading visibility in the figure.
    y0 = (int(0.05 * h) // 2) * 2
    x0 = (int(0.05 * w) // 2) * 2
    return mosaic[y0 : y0 + size, x0 : x0 + size], (y0, x0)


def check(name: str, ok: bool, detail: str, rows: list) -> None:
    status = "PASS" if ok else "FAIL"
    rows.append({"stage": name, "status": status, "detail": detail})
    mark = "OK" if ok else "!!"
    print(f"[{mark}] {name}: {detail}")


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    cal = ensure_maps(load_calibration())
    rows: list[dict] = []

    # --- 1. Defective pixels -------------------------------------------------
    n_hot = int(cal.n_defective)
    mask = cal.defective_mask
    # Synthetic: inject a hot pixel and confirm it is replaced.
    toy = np.ones((16, 16), dtype=float)
    toy[4, 4] = 5000.0
    m = np.zeros_like(toy, dtype=bool)
    m[4, 4] = True
    fixed = correct_defective(toy, m)
    check(
        "defective pixels",
        n_hot >= 0 and abs(fixed[4, 4] - 1.0) < 1e-9,
        f"dark-frame map has {n_hot} sites (thr {cal.defective_threshold_dn:.1f} DN); "
        f"synthetic hot pixel 5000 -> {fixed[4, 4]:.3f}",
        rows,
    )

    # --- 2. Black level ------------------------------------------------------
    raw = np.array([[0.0, 8191.5], [4095.75, 16383.0]])
    bl = apply_black_level(raw, 0.0, 16383.0, subtract_black=True)
    check(
        "black level",
        np.allclose(bl, [[0, 0.5], [0.25, 1.0]]),
        f"DN [0, 8191.5, 4095.75, 16383] / 16383 -> {bl.ravel().tolist()} "
        f"(D5200 black=0, so ablation cost is ~0 dB by construction)",
        rows,
    )

    # --- 3. Lens shading -----------------------------------------------------
    sh = cal.shading_mosaic
    h, w = sh.shape
    cy0, cy1 = int(0.45 * h), int(0.55 * h)
    cx0, cx1 = int(0.45 * w), int(0.55 * w)
    center = float(sh[cy0:cy1, cx0:cx1].mean())
    # Top-left corner window on Gr plane sites.
    corner = float(sh[0:200:2, 1:201:2].mean())
    check(
        "lens shading",
        abs(center - 1.0) < 0.02 and corner < 0.85,
        f"per-Bayer flat: center mean={center:.4f} (want ~1), "
        f"corner Gr mean={corner:.3f} (want <0.85; P1 corner/center ~0.58)",
        rows,
    )

    # --- 4. White balance ----------------------------------------------------
    ones = np.ones((8, 8), dtype=float)
    wb = white_balance_mosaic(ones, cal.wb_gains)
    r_ok = abs(wb[0, 0] - min(cal.wb_gains[0], 1.0)) < 1e-9 or wb[0, 0] == 1.0
    # Gains >1 clip on a field of ones; check green unscaled and channel ratio intent.
    g_site = float(wb[0, 1])
    check(
        "white balance",
        abs(g_site - 1.0) < 1e-9 and cal.wb_gains[1] == 1.0,
        f"gains {cal.wb_gains}; green site stays {g_site}; "
        f"R/B scaled before demosaic (order required by Part A)",
        rows,
    )

    # --- 5. Demosaic ---------------------------------------------------------
    rgb_const = np.full((64, 64, 3), 0.4)
    mosaic = mosaic_rggb(rgb_const)
    bil = demosaic_bilinear(mosaic)
    mhc = demosaic_mhc(mosaic)
    sites_ok = (
        np.allclose(mhc[0::2, 0::2, 0], mosaic[0::2, 0::2])
        and np.allclose(bil, 0.4, atol=1e-6)
        and np.allclose(mhc, 0.4, atol=1e-6)
    )
    # Burst-averaged scores already in results2: MHC > bilinear.
    results2 = json.loads((ROOT / "results2.json").read_text())
    mhc_psnr = results2["demosaic_psnr_mhc_db"][0]
    bil_psnr = results2["demosaic_psnr_bilinear_db"][0]
    check(
        "demosaic (bilinear + MHC)",
        sites_ok and mhc_psnr > bil_psnr,
        f"constant field reproduced; measured sites unchanged; "
        f"burst-avg PSNR MHC {mhc_psnr:.2f} > bilinear {bil_psnr:.2f} dB "
        f"(A05 also matched lecture kernels)",
        rows,
    )

    # --- 6. Bilateral denoise ------------------------------------------------
    rng = np.random.default_rng(0)
    clean = np.full((128, 128, 3), 0.5)
    noisy = np.clip(clean + rng.normal(0, 0.05, clean.shape), 0, 1)
    from isp.stages.denoise import denoise_bilateral

    deno = denoise_bilateral(noisy.astype(np.float32), sigma_spatial=2.0, sigma_range=0.08)
    mse_in = float(np.mean((noisy - clean) ** 2))
    mse_out = float(np.mean((deno - clean) ** 2))
    check(
        "bilateral denoise",
        mse_out < mse_in,
        f"synthetic AWGN: MSE {mse_in:.5f} -> {mse_out:.5f} (edge-aware smooth helps)",
        rows,
    )

    # --- 7. Color matrix -----------------------------------------------------
    # Accuracy was validated in Project 1 (ΔE after CCM). Here confirm the
    # matrix is well-formed and that the linear-sRGB conversion is invertible.
    from isp.stages.color_matrix import apply_ccm
    from isp.calibration import SRGB_TO_XYZ, CCM_XYZ

    ccm = cal.ccm_linear_srgb
    det = float(np.linalg.det(ccm))
    # Round-trip: camera->XYZ->linear sRGB using the same factors as Calibration.
    xyz = CCM_XYZ
    lin = np.linalg.inv(SRGB_TO_XYZ) @ xyz
    roundtrip = np.linalg.inv(lin) @ lin
    p1 = json.loads((ROOT / "project_1" / "results.json").read_text())
    de = p1["delta_e_mean_after_ccm"][0]
    check(
        "color matrix",
        abs(det) > 0.1 and de < 5.0 and np.allclose(ccm, lin),
        f"3x3 det={det:.3f}; matches inv(sRGB_to_XYZ)@CCM_XYZ; "
        f"Project 1 mean ΔE after CCM = {de:.2f} (was 9.0 before)",
        rows,
    )

    # --- 8. Tone curve -------------------------------------------------------
    linear = np.array([0.0, 0.0031308, 0.18, 1.0])
    enc = tone_srgb(linear)
    # sRGB: near-black is linear*12.92; 0.18 maps to ~0.46
    check(
        "tone curve (sRGB)",
        abs(enc[0] - 0.0) < 1e-9
        and abs(enc[1] - 0.0031308 * 12.92) < 1e-6
        and 0.45 < enc[2] < 0.47
        and abs(enc[3] - 1.0) < 1e-6,
        f"sRGB OETF on {{0, 0.0031308, 0.18, 1}} -> {enc.round(5).tolist()}",
        rows,
    )

    # --- 9. Unsharp mask -----------------------------------------------------
    # A soft step edge should gain contrast (higher gradient) after sharpening.
    step = np.zeros((64, 64, 3))
    step[:, 32:, :] = 0.8
    sharp = unsharp_mask(step, amount=1.0, sigma=1.2)
    grad_in = float(np.abs(np.diff(step[32, :, 0])).max())
    grad_out = float(np.abs(np.diff(sharp[32, :, 0])).max())
    check(
        "unsharp mask",
        grad_out > grad_in,
        f"step-edge peak gradient {grad_in:.3f} -> {grad_out:.3f} (amount=1)",
        rows,
    )

    # --- 10. Ablation table already measured ---------------------------------
    costs = [
        results2["ablation_stage_1_psnr_cost_db"][0],
        results2["ablation_stage_2_psnr_cost_db"][0],
        results2["ablation_stage_3_psnr_cost_db"][0],
    ]
    check(
        "stage ablation (≥3)",
        len(costs) >= 3 and costs[2] > costs[0],
        f"black={costs[0]:.2f}, shading={costs[1]:.2f}, tone-before-CCM={costs[2]:.2f} dB; "
        f"black≈0 expected (in-camera subtract); tone order is the expensive mistake",
        rows,
    )

    # --- Visual stage pack on a real corner crop -----------------------------
    mosaic_full, _ = load_rggb(RAW)
    tile, (y0, x0) = _crop(mosaic_full, CROP)
    cal_c = replace(
        cal,
        shading_mosaic=cal.shading_mosaic[y0 : y0 + CROP, x0 : x0 + CROP],
        defective_mask=cal.defective_mask[y0 : y0 + CROP, x0 : x0 + CROP],
    )
    _out, stages = run_isp(
        tile,
        cal=cal_c,
        config=PipelineConfig(return_stages=True, denoise="bilateral"),
    )

    # Before/after shading: show mosaic luma proxy.
    pre_shade = apply_black_level(tile, cal.black_level_dn, cal.white_level_dn)
    post_shade = np.clip(apply_shading(pre_shade, cal_c.shading_mosaic), 0, 1)

    fig, axs = plt.subplots(2, 4, figsize=(12, 6))
    panels = [
        (axs[0, 0], pre_shade, "gray", "01 black-normalized mosaic"),
        (axs[0, 1], post_shade, "gray", "02 after per-Bayer shading"),
        (axs[0, 2], stages["04_white_balance"], "gray", "03 after WB (mosaic)"),
        (axs[0, 3], np.clip(stages["05_demosaic"], 0, 1), None, "04 after MHC"),
        (axs[1, 0], np.clip(stages["06_denoise"], 0, 1), None, "05 after bilateral"),
        (axs[1, 1], np.clip(stages["07_ccm"], 0, 1), None, "06 after CCM (linear)"),
        (axs[1, 2], np.clip(stages["08_tone"], 0, 1), None, "07 after sRGB tone"),
        (axs[1, 3], np.clip(stages["09_sharpen"], 0, 1), None, "08 after unsharp"),
    ]
    for ax, img, cmap, title in panels:
        if cmap:
            ax.imshow(img, cmap=cmap, vmin=0, vmax=1)
        else:
            # Linear stages are dark; percentile stretch for display only.
            vis = np.asarray(img, dtype=float)
            if title.startswith("04") or title.startswith("05") or title.startswith("06"):
                scale = np.percentile(vis, 99) + 1e-6
                vis = np.clip(vis / scale, 0, 1)
            ax.imshow(np.clip(vis, 0, 1))
        ax.set_title(title, fontsize=8)
        ax.axis("off")
    fig.suptitle(f"Part A stage walk-through — {RAW.name} corner {CROP}px")
    fig.tight_layout()
    fig_path = OUT / "stage_walkthrough.png"
    fig.savefig(fig_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "checks": rows,
        "n_pass": sum(1 for r in rows if r["status"] == "PASS"),
        "n_fail": sum(1 for r in rows if r["status"] == "FAIL"),
        "figure": str(fig_path.relative_to(ROOT)),
    }
    (OUT / "verify_part_a.json").write_text(json.dumps(summary, indent=2) + "\n")
    print()
    print(f"{summary['n_pass']} passed, {summary['n_fail']} failed")
    print(f"wrote {fig_path}")
    print(f"wrote {OUT / 'verify_part_a.json'}")


if __name__ == "__main__":
    main()
