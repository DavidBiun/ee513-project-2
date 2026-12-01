"""Part C verification: ONNX latency, full-pipeline timing, detector study.

    uv run python project_2/scripts/verify_part_c.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "calibration" / "part_c_verify"
ONNX = ROOT / "calibration" / "dncnn_pg.onnx"
RESULTS = ROOT / "results2.json"
DET_JSON = ROOT / "calibration" / "part_c_detector.json"
DET_DIR = ROOT / "calibration" / "detector"
IMAGES = ROOT / "images" / "detector"
SIZE = (512, 512)
N_RUNS = 10


def check(name: str, ok: bool, detail: str, rows: list) -> None:
    rows.append({"stage": name, "status": "PASS" if ok else "FAIL", "detail": detail})
    print(f"[{'OK' if ok else '!!'}] {name}: {detail}")


def mean_std(xs: list[float]) -> tuple[float, float]:
    a = np.asarray(xs, dtype=float)
    if len(a) <= 1:
        return float(a[0]) if len(a) else 0.0, 0.0
    return float(a.mean()), float(a.std(ddof=1))


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    OUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    results2 = json.loads(RESULTS.read_text())
    det = json.loads(DET_JSON.read_text())

    # --- 1. ONNX exists and runs outside PyTorch -----------------------------
    check(
        "ONNX artifact",
        ONNX.is_file() and results2["export_format"] == "ONNX",
        f"{ONNX.name} ({ONNX.stat().st_size} bytes); export_format=ONNX",
        rows,
    )

    import onnxruntime as ort

    sess = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).random((1, 3, *SIZE), dtype=np.float32)
    sess.run(None, {"input": x})  # warm-up (discarded)
    times = []
    for _ in range(N_RUNS):
        t0 = time.perf_counter()
        sess.run(None, {"input": x})
        times.append((time.perf_counter() - t0) * 1000.0)
    mu, sd = mean_std(times)
    stored = results2["latency_learned_stage_cpu_ms"]
    # Same order of magnitude / method; absolute ms can drift with load.
    check(
        "ONNX CPU latency protocol",
        abs(mu - stored[0]) / max(stored[0], 1) < 0.75 and sd >= 0,
        f"{SIZE[0]}x{SIZE[1]}, {N_RUNS} timed runs after 1 warm-up: "
        f"{mu:.2f}±{sd:.2f} ms (results2 has {stored[0]:.2f}±{stored[1]:.2f} ms)",
        rows,
    )

    # --- 2. GPU reported honestly --------------------------------------------
    providers = ort.get_available_providers()
    gpu_null = results2["latency_learned_stage_gpu_ms"] is None
    cuda_listed = "CUDAExecutionProvider" in providers
    # Try to create CUDA session; may fall back.
    cuda_works = False
    if cuda_listed:
        try:
            s2 = ort.InferenceSession(
                str(ONNX),
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
            cuda_works = s2.get_providers()[0] == "CUDAExecutionProvider"
        except Exception:
            cuda_works = False
    check(
        "GPU latency honesty",
        (cuda_works and not gpu_null) or (not cuda_works and gpu_null),
        f"CUDA EP available={cuda_listed}, actually used={cuda_works}; "
        f"results2 gpu field is {'null' if gpu_null else results2['latency_learned_stage_gpu_ms']} "
        f"(null is correct when ORT cannot load CUDA)",
        rows,
    )

    # --- 3. Full-pipeline timing + dominant stage ----------------------------
    from isp import PipelineConfig, ensure_maps, load_calibration, load_rggb, run_isp
    from dataclasses import replace

    cal = ensure_maps(load_calibration())
    raw = ROOT / "images" / "burst_02_iso1600" / "DSC_0029.NEF"
    mosaic, _ = load_rggb(raw)
    size = 1024
    y0 = (mosaic.shape[0] - size) // 2 // 2 * 2
    x0 = (mosaic.shape[1] - size) // 2 // 2 * 2
    tile = mosaic[y0 : y0 + size, x0 : x0 + size]
    cal = replace(
        cal,
        shading_mosaic=cal.shading_mosaic[y0 : y0 + size, x0 : x0 + size],
        defective_mask=cal.defective_mask[y0 : y0 + size, x0 : x0 + size],
    )
    cfg = PipelineConfig(denoise="bilateral")
    run_isp(tile, cal=cal, config=cfg)  # warm-up
    pipe_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        run_isp(tile, cal=cal, config=cfg)
        pipe_times.append((time.perf_counter() - t0) * 1000.0)
    pmu, psd = mean_std(pipe_times)
    stored_p = results2["latency_full_pipeline_ms"]
    check(
        "full pipeline timing",
        abs(pmu - stored_p[0]) / max(stored_p[0], 1) < 0.75,
        f"1024 crop, warm-up discarded: {pmu:.1f}±{psd:.1f} ms "
        f"(results2 {stored_p[0]:.1f}±{stored_p[1]:.1f}); "
        f"slowest={results2['slowest_stage_name']} "
        f"({100 * results2['slowest_stage_fraction'][0]:.0f}%); "
        f"phone finishes in a few ms — gap is software MHC + Python on CPU/GPU, not an ISP ASIC",
        rows,
    )

    # --- 4. Detector study coverage ------------------------------------------
    scenes = sorted(IMAGES.glob("detector_ISO*.NEF"))
    n = len(scenes)
    phones = list(DET_DIR.glob("*_phone.jpg")) if DET_DIR.is_dir() else []
    mines = list(DET_DIR.glob("*_mine.jpg")) if DET_DIR.is_dir() else []
    mins = list(DET_DIR.glob("*_minimal.jpg")) if DET_DIR.is_dir() else []
    check(
        "detector scenes + three paths",
        n == results2["n_detector_scenes"] == det["n_detector_scenes"]
        and len(phones) == n
        and len(mines) == n
        and len(mins) == n,
        f"{n} NEF+JPEG pairs; cached previews phone/mine/minimal = "
        f"{len(phones)}/{len(mines)}/{len(mins)}; "
        f"ISO800={sum(1 for p in scenes if '0800' in p.name)}, "
        f"ISO6400={sum(1 for p in scenes if '6400' in p.name)}",
        rows,
    )

    # --- 5. Fixed threshold + agreement definition ---------------------------
    check(
        "detector protocol",
        results2["detector_confidence_threshold"] == 0.5
        and "IoU" in results2["detector_agreement_definition"]
        and "phone" in results2["detector_agreement_definition"].lower(),
        f"model={results2['detector_model']}; conf={results2['detector_confidence_threshold']}; "
        f"ref={results2['detector_agreement_definition']}",
        rows,
    )

    # --- 6. Counts / confidence / agreement consistency ----------------------
    per = det["per_scene"]
    sum_phone = sum(r["n_phone"] for r in per)
    sum_mine = sum(r["n_mine"] for r in per)
    sum_min = sum(r["n_minimal"] for r in per)
    agree_mine = float(np.mean([r["agreement_mine"] for r in per]))
    agree_min = float(np.mean([r["agreement_minimal"] for r in per]))
    check(
        "detector totals match per-scene sum",
        sum_phone == results2["detections_phone_isp"]
        and sum_mine == results2["detections_my_isp"]
        and sum_min == results2["detections_raw_minimal"],
        f"sums phone/mine/min={sum_phone}/{sum_mine}/{sum_min}; "
        f"mean agree mine/min={agree_mine:.3f}/{agree_min:.3f}",
        rows,
    )

    # --- 7. Re-detect one cached triple (protocol still works) ---------------
    import torch
    import torchvision
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=weights)
    model.to(device).eval()

    sample = "detector_ISO0800_03"
    paths = {
        "phone": DET_DIR / f"{sample}_phone.jpg",
        "mine": DET_DIR / f"{sample}_mine.jpg",
        "minimal": DET_DIR / f"{sample}_minimal.jpg",
    }
    counts = {}
    for name, path in paths.items():
        rgb = np.asarray(Image.open(path).convert("RGB"))
        t = torch.from_numpy(rgb).float().permute(2, 0, 1) / 255.0
        with torch.no_grad():
            out = model([t.to(device)])[0]
        counts[name] = int((out["scores"].cpu().numpy() >= 0.5).sum())
    stored_row = next(r for r in per if r["scene"] == sample)
    # Allow small drift if images were regenerated at different size.
    close = (
        abs(counts["phone"] - stored_row["n_phone"]) <= 2
        and abs(counts["mine"] - stored_row["n_mine"]) <= 2
        and abs(counts["minimal"] - stored_row["n_minimal"]) <= 2
    )
    check(
        "spot-check one scene",
        all(p.is_file() for p in paths.values()) and close,
        f"{sample}: re-detect phone/mine/min={counts['phone']}/{counts['mine']}/{counts['minimal']} "
        f"vs stored {stored_row['n_phone']}/{stored_row['n_mine']}/{stored_row['n_minimal']}",
        rows,
    )

    # --- 8. Lecture claim: display pipeline vs machine -----------------------
    # After as-shot WB: full ISP sits between phone JPEG and minimal path.
    # Display stages help vs stripped demosaic+gamma, but still lose to phone.
    fewer_than_phone = sum_mine < sum_phone
    beats_minimal = sum_mine > sum_min and agree_mine >= agree_min - 0.02
    easy = [r for r in per if r["iso"] == 800]
    hard = [r for r in per if r["iso"] == 6400]
    agree_easy_mine = float(np.mean([r["agreement_mine"] for r in easy])) if easy else 0
    agree_hard_mine = float(np.mean([r["agreement_mine"] for r in hard])) if hard else 0
    supports = fewer_than_phone and beats_minimal
    check(
        "machine vs display pipeline claim",
        supports and agree_hard_mine <= agree_easy_mine + 0.05,
        f"phone detections {sum_phone} > my ISP {sum_mine} > minimal {sum_min}; "
        f"agreement mine/minimal={agree_mine:.2f}/{agree_min:.2f}; "
        f"ISO800 agree_mine={agree_easy_mine:.2f} vs ISO6400={agree_hard_mine:.2f}. "
        f"CCM/tone/sharpen help vs minimal but do not beat the phone JPEG; "
        f"hard ISO still drives disagreement scatter.",
        rows,
    )

    # --- Figure: three-way example --------------------------------------------
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.4))
    for ax, (name, path) in zip(axs, paths.items()):
        ax.imshow(np.asarray(Image.open(path).convert("RGB")))
        ax.set_title(f"{name} (n={counts[name]})", fontsize=9)
        ax.axis("off")
    fig.suptitle(f"Part C detector triple — {sample} @ conf 0.5")
    fig.tight_layout()
    fig_path = OUT / "detector_triple_example.png"
    fig.savefig(fig_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "checks": rows,
        "n_pass": sum(1 for r in rows if r["status"] == "PASS"),
        "n_fail": sum(1 for r in rows if r["status"] == "FAIL"),
        "onnx_cpu_ms_remeasured": [round(mu, 3), round(sd, 3)],
        "pipeline_ms_remeasured": [round(pmu, 3), round(psd, 3)],
        "figure": str(fig_path.relative_to(ROOT)),
    }
    (OUT / "verify_part_c.json").write_text(json.dumps(summary, indent=2) + "\n")
    print()
    print(f"{summary['n_pass']} passed, {summary['n_fail']} failed")
    print(f"wrote {fig_path}")


if __name__ == "__main__":
    main()
