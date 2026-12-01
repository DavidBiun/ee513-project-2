"""Part B verification: noise model, network, real-burst eval, failure crop.

    uv run python project_2/scripts/verify_part_b.py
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
    make_denoiser,
    synthetic_train_pair,
    torch_device,
)
from isp.linear_rgb import mosaic_to_linear_rgb  # noqa: E402
from isp.metrics_ext import psnr, ssim  # noqa: E402
from isp.noise import add_poisson_gaussian, add_poisson_gaussian_dn  # noqa: E402
from isp.stages.denoise import denoise_bilateral  # noqa: E402
from isp.stages.white_balance import white_balance_mosaic  # noqa: E402
from isp.stages.black import apply_black_level  # noqa: E402

OUT = ROOT / "calibration" / "part_b_verify"
CKPT = ROOT / "calibration" / "dncnn_pg.pt"
ONNX = ROOT / "calibration" / "dncnn_pg.onnx"
FAIL_CROP = ROOT / "calibration" / "denoise_failure_crop.png"
RESULTS = ROOT / "results2.json"
PART_B = ROOT / "calibration" / "part_b_metrics.json"
EVAL_BURST = ROOT / "images" / "burst_02_iso1600"


def check(name: str, ok: bool, detail: str, rows: list) -> None:
    rows.append({"stage": name, "status": "PASS" if ok else "FAIL", "detail": detail})
    print(f"[{'OK' if ok else '!!'}] {name}: {detail}")


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    cal = ensure_maps(load_calibration())
    device = torch_device()
    rows: list[dict] = []
    results2 = json.loads(RESULTS.read_text())
    part_b = json.loads(PART_B.read_text()) if PART_B.is_file() else {}

    # --- 1. Poisson-Gaussian model uses Project 1 constants ------------------
    k = cal.conversion_gain_dn_per_e
    read_e = cal.read_noise_e
    k_json, k_se = results2["conversion_gain_used_dn_per_e"]
    r_json, r_se = results2["read_noise_used_e"]
    train_isos = results2["training_noise_levels_iso"]
    check(
        "PG constants = Project 1",
        abs(k - k_json) < 1e-9 and abs(read_e - r_json) < 1e-9,
        f"K={k}±{k_se} DN/e, read={read_e}±{r_se} e (ISO-ref 100); "
        f"training ISOs {train_isos}",
        rows,
    )
    check(
        "training ISOs drop 100",
        100 not in train_isos and 1600 in train_isos and 6400 in train_isos,
        f"train_isos={train_isos} (ISO 100 omitted; foliage gated in trainer)",
        rows,
    )

    # --- 2. Noise model: mean of many draws ≈ clean; variance rises with ISO -
    rng = np.random.default_rng(0)
    clean = np.full((64, 64), 0.25)  # mosaic-shaped plane
    draws = [
        add_poisson_gaussian(
            clean, gain_dn_per_e=k, read_noise_e=read_e,
            white_dn=cal.white_level_dn, iso=1600, rng=rng,
        )
        for _ in range(64)
    ]
    mean_draw = np.mean(draws, axis=0)
    bias = float(np.mean(np.abs(mean_draw - clean)))
    std_1600 = float(np.std(draws[0] - clean))
    noisy_400 = add_poisson_gaussian(
        clean, gain_dn_per_e=k, read_noise_e=read_e,
        white_dn=cal.white_level_dn, iso=400, rng=rng,
    )
    std_400 = float(np.std(noisy_400 - clean))
    check(
        "PG noise model behavior",
        bias < 0.01 and std_1600 > std_400,
        f"64-draw mean |bias|={bias:.4f} at μ=0.25; "
        f"σ_ISO400={std_400:.4f} < σ_ISO1600={std_1600:.4f}",
        rows,
    )

    # Analytic check at one level: Var[DN] ≈ K*mu_dn + (K*σ_r)^2 with K scaled by ISO.
    mu_dn = 0.25 * cal.white_level_dn
    k_iso = k * (1600 / 100)
    var_theory = k_iso * mu_dn + (k_iso * read_e) ** 2
    # Empirical variance of DN from normalized draws.
    var_emp = float(np.var(np.stack(draws) * cal.white_level_dn))
    ratio = var_emp / var_theory
    check(
        "PG variance vs photon-transfer line",
        0.5 < ratio < 2.0,
        f"at μ={mu_dn:.0f} DN, ISO1600: empirical var={var_emp:.1f}, "
        f"theory Kμ+(Kσ_r)²={var_theory:.1f}, ratio={ratio:.2f}",
        rows,
    )

    # Mosaic-domain noise + WB should inflate B relative to naive post-WB RGB PG.
    rng = np.random.default_rng(1)
    flat_dn = np.full((128, 128), 0.15 * cal.white_level_dn)
    noisy_mos = add_poisson_gaussian_dn(
        flat_dn, gain_dn_per_e=k, read_noise_e=read_e,
        white_dn=cal.white_level_dn, black_dn=cal.black_level_dn, iso=1600, rng=rng,
    )
    pre = apply_black_level(noisy_mos, cal.black_level_dn, cal.white_level_dn)
    post_wb = white_balance_mosaic(pre, cal.wb_gains)
    # Approximate per-channel σ on Bayer sites after WB.
    sig_b = float(post_wb[1::2, 1::2].std())
    sig_g = float(0.5 * (post_wb[0::2, 1::2].std() + post_wb[1::2, 0::2].std()))
    check(
        "mosaic PG then WB: B noisier than G",
        sig_b > 1.2 * sig_g,
        f"after WB at ISO1600 flat: σ_B={sig_b:.4f} > 1.2·σ_G={sig_g:.4f} "
        f"(post-WB RGB PG would understate chroma)",
        rows,
    )

    # --- 3. Architecture -----------------------------------------------------
    net = make_denoiser(in_channels=3)
    n_params = count_parameters(net)
    expected = results2["learned_model_parameters"]
    check(
        "DnCNN architecture",
        n_params == expected == 168915,
        f"residual {DEFAULT_DEPTH}×3×3, {DEFAULT_CHANNELS} ch, RGB → {n_params} params; "
        f"output = input − body(input)",
        rows,
    )

    # --- 4. Checkpoint loads; improves synthetic PG --------------------------
    check(
        "checkpoint present",
        CKPT.is_file(),
        f"{CKPT.name} exists ({CKPT.stat().st_size} bytes)" if CKPT.is_file() else "missing",
        rows,
    )
    net, meta = load_checkpoint(CKPT, device=device)
    # Matched-train check on a real clean-bank crop (flat fields are OOD).
    train_burst = average_burst(ROOT / "images" / "burst_01_iso250")
    noisy, patch = synthetic_train_pair(
        train_burst["mean"],
        cal,
        iso=1600,
        r0=512,
        c0=512,
        patch=128,
        rng=np.random.default_rng(1),
    )
    out = denoise_image(net, noisy, device=device)
    p_in = psnr(noisy, patch)
    p_out = psnr(out, patch)
    check(
        "learned helps on synthetic PG (matched train)",
        p_out > p_in + 0.5,
        f"ISO1600 mosaic-PG→ISP patch PSNR {p_in:.2f} → {p_out:.2f} dB "
        f"(+{p_out - p_in:.2f}); domain={meta.get('noise_domain', 'legacy')}",
        rows,
    )

    # --- 5. ONNX matches PyTorch ---------------------------------------------
    onnx_ok = False
    onnx_detail = "onnx file missing"
    if ONNX.is_file():
        try:
            import onnxruntime as ort
            import torch

            sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
            x = np.moveaxis(noisy, -1, 0)[None].astype(np.float32)
            ort_out = sess.run(None, {"input": x})[0]
            with torch.no_grad():
                t = torch.from_numpy(x).to(device)
                pt_out = net(t).detach().cpu().numpy()
            max_diff = float(np.max(np.abs(ort_out - pt_out)))
            eps = float(np.finfo(np.float32).eps)
            onnx_ok = max_diff < 50 * eps  # allow a few ulps after ORT
            onnx_detail = (
                f"max |PT−ORT|={max_diff:.3e} vs float32 eps={eps:.3e} "
                f"on same 64×64 crop"
            )
        except Exception as exc:  # noqa: BLE001
            onnx_detail = f"ORT compare failed: {exc}"
    check("ONNX ↔ PyTorch", onnx_ok, onnx_detail, rows)

    # --- 6. Real burst eval: numbers vs classical ----------------------------
    # Re-score one crop to confirm part_b_metrics is reproducible.
    burst = average_burst(EVAL_BURST)
    gt_full = mosaic_to_linear_rgb(burst["mean"], cal)
    noisy_full = mosaic_to_linear_rgb(burst["aligned"][0], cal)
    # Same corner 768 as training script.
    size = 768
    y0 = (int(0.05 * gt_full.shape[0]) // 2) * 2
    x0 = (int(0.05 * gt_full.shape[1]) // 2) * 2
    gt = gt_full[y0 : y0 + size, x0 : x0 + size]
    noisy_r = noisy_full[y0 : y0 + size, x0 : x0 + size]
    classical = denoise_bilateral(noisy_r.astype(np.float32))
    learned = denoise_image(net, noisy_r.astype(np.float32), device=device)

    p_n = psnr(noisy_r, gt)
    p_c = psnr(classical, gt)
    p_l = psnr(learned, gt)
    s_c = ssim(classical, gt)
    s_l = ssim(learned, gt)
    # Match stored ISO1600 row within 0.15 dB (float / crop alignment).
    stored = next(r for r in part_b.get("eval", []) if r["iso"] == 1600)
    match = abs(p_c - stored["psnr_classical"]) < 0.2 and abs(p_l - stored["psnr_learned"]) < 0.2
    delta = p_l - p_c
    check(
        "real burst eval (ISO 1600)",
        match,
        f"PSNR noisy/bilateral/learned = {p_n:.2f}/{p_c:.2f}/{p_l:.2f} dB; "
        f"SSIM bilat/learned = {s_c:.3f}/{s_l:.3f}; "
        f"learned−bilateral = {delta:+.2f} dB; "
        f"reproduces part_b_metrics within 0.2 dB",
        rows,
    )

    # Aggregate results2 keys present.
    check(
        "results2 denoise fields",
        results2["denoise_classical_method"] == "bilateral"
        and results2["perceptual_metric_name"] == "LPIPS"
        and results2["n_denoise_test_pairs"] >= 2
        and 19.0 <= float(results2["denoise_ground_truth_frames_averaged"]) <= 20.0
        and results2["denoise_reference_residual_noise_dn"][0] > 0
        and results2.get("denoise_ssim_noisy") is not None
        and results2.get("perceptual_noisy") is not None,
        f"pairs={results2['n_denoise_test_pairs']}, "
        f"N≈{results2['denoise_ground_truth_frames_averaged']}, "
        f"residual {results2['denoise_reference_residual_noise_dn']} DN, "
        f"SSIM noisy={results2.get('denoise_ssim_noisy')}, "
        f"LPIPS noisy/classical/learned "
        f"{results2.get('perceptual_noisy')}/"
        f"{results2['perceptual_classical']}/{results2['perceptual_learned']}",
        rows,
    )

    # --- 7. Failure crop -----------------------------------------------------
    check(
        "failure crop on disk",
        FAIL_CROP.is_file(),
        f"{FAIL_CROP.name}: mid-tone learned-worse window vs burst GT "
        f"(percentile-stretched; see make_failure_crop.py)",
        rows,
    )

    # --- 8. Diagnosis figure: synthetic win vs real loss ---------------------
    fig, axs = plt.subplots(2, 4, figsize=(11, 5.5))
    # Row 0: synthetic
    axs[0, 0].imshow(np.clip(patch, 0, 1))
    axs[0, 0].set_title("synthetic clean", fontsize=8)
    axs[0, 1].imshow(np.clip(noisy, 0, 1))
    axs[0, 1].set_title(f"PG ISO1600 ({p_in:.1f} dB)", fontsize=8)
    axs[0, 2].imshow(np.clip(out, 0, 1))
    axs[0, 2].set_title(f"learned ({p_out:.1f} dB)", fontsize=8)
    axs[0, 3].axis("off")
    axs[0, 3].text(
        0.0, 0.5,
        f"Matched train noise:\nlearned +{p_out - p_in:.1f} dB\n\n"
        f"Train: mosaic PG → WB+MHC\n"
        f"ISOs {results2['training_noise_levels_iso']}\n"
        f"N_steps×batch = {results2['n_training_pairs']} pairs",
        fontsize=8, va="center",
    )
    # Row 1: real
    def stretch(x):
        x = np.clip(x, 0, 1)
        s = np.percentile(x, 99) + 1e-6
        return np.clip(x / s, 0, 1)

    axs[1, 0].imshow(stretch(gt))
    axs[1, 0].set_title("real GT (burst avg)", fontsize=8)
    axs[1, 1].imshow(stretch(noisy_r))
    axs[1, 1].set_title(f"real noisy ({p_n:.1f} dB)", fontsize=8)
    axs[1, 2].imshow(stretch(classical))
    axs[1, 2].set_title(f"bilateral ({p_c:.1f} dB)", fontsize=8)
    axs[1, 3].imshow(stretch(learned))
    axs[1, 3].set_title(f"learned ({p_l:.1f} dB)", fontsize=8)
    for ax in axs.ravel()[:3].tolist() + axs[1].ravel().tolist():
        ax.axis("off")
    fig.suptitle("Part B verify: mosaic-PG train pairs; real-burst learned vs bilateral")
    fig.tight_layout()
    fig_path = OUT / "synthetic_vs_real.png"
    fig.savefig(fig_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "checks": rows,
        "n_pass": sum(1 for r in rows if r["status"] == "PASS"),
        "n_fail": sum(1 for r in rows if r["status"] == "FAIL"),
        "figure": str(fig_path.relative_to(ROOT)),
        "iso1600_psnr": {"noisy": p_n, "bilateral": p_c, "learned": p_l},
    }
    (OUT / "verify_part_b.json").write_text(json.dumps(summary, indent=2) + "\n")
    print()
    print(f"{summary['n_pass']} passed, {summary['n_fail']} failed")
    print(f"wrote {fig_path}")


if __name__ == "__main__":
    main()
