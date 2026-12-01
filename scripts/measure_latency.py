"""Part C latency: ONNX learned stage + rough full-pipeline timing.

    uv run python project_2/scripts/measure_latency.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from isp import PipelineConfig, ensure_maps, load_calibration, load_rggb, run_isp  # noqa: E402

ONNX = ROOT / "calibration" / "dncnn_pg.onnx"
RESULTS = ROOT / "results2.json"
RAW = ROOT / "images" / "burst_02_iso1600" / "DSC_0029.NEF"
SIZE = (512, 512)
N_RUNS = 10


def _mean_std(xs: list[float]) -> list[float]:
    a = np.asarray(xs, dtype=float)
    if len(a) == 1:
        return [round(float(a[0]), 3), 0.0]
    return [round(float(a.mean()), 3), round(float(a.std(ddof=1)), 3)]


def time_onnx(prefer_cuda: bool) -> tuple[list[float], str]:
    import onnxruntime as ort

    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if prefer_cuda
        else ["CPUExecutionProvider"]
    )
    sess = ort.InferenceSession(str(ONNX), providers=providers)
    used = sess.get_providers()[0]
    h, w = SIZE
    x = np.random.default_rng(0).random((1, 3, h, w), dtype=np.float32)
    # Warm-up
    sess.run(None, {"input": x})
    times = []
    for _ in range(N_RUNS):
        t0 = time.perf_counter()
        sess.run(None, {"input": x})
        times.append((time.perf_counter() - t0) * 1000.0)
    return times, used


def time_pipeline_stages(cal) -> dict:
    """Time each stage-ish chunk on a center crop; report dominant stage."""
    mosaic, _ = load_rggb(RAW)
    # 1024 crop keeps this under a minute while still meaningful.
    size = 1024
    y0 = (mosaic.shape[0] - size) // 2 // 2 * 2
    x0 = (mosaic.shape[1] - size) // 2 // 2 * 2
    tile = mosaic[y0 : y0 + size, x0 : x0 + size]
    from dataclasses import replace

    cal = replace(
        cal,
        shading_mosaic=cal.shading_mosaic[y0 : y0 + size, x0 : x0 + size],
        defective_mask=cal.defective_mask[y0 : y0 + size, x0 : x0 + size],
    )

    cfg = PipelineConfig(return_stages=True, denoise="bilateral")
    # Warm-up
    run_isp(tile, cal=cal, config=cfg)

    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        _out, stages = run_isp(tile, cal=cal, config=cfg)
        times.append((time.perf_counter() - t0) * 1000.0)

    # Stage dominance: re-time key blocks coarsely by toggling.
    probes = {
        "demosaic+upstream": PipelineConfig(
            demosaic="mhc", denoise="none", apply_denoise=False,
            apply_ccm=False, apply_tone=False, apply_sharpen=False,
        ),
        "denoise_bilateral": PipelineConfig(
            demosaic="mhc", denoise="bilateral",
            apply_ccm=False, apply_tone=False, apply_sharpen=False,
        ),
        "full": cfg,
    }
    stage_ms = {}
    for name, c in probes.items():
        run_isp(tile, cal=cal, config=c)  # warm
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            run_isp(tile, cal=cal, config=c)
            ts.append((time.perf_counter() - t0) * 1000.0)
        stage_ms[name] = float(np.mean(ts))

    # Attribute denoise cost as full_partial - upstream.
    denoise_ms = max(0.0, stage_ms["denoise_bilateral"] - stage_ms["demosaic+upstream"])
    rest_ms = max(0.0, stage_ms["full"] - stage_ms["denoise_bilateral"])
    parts = {
        "demosaic+upstream": stage_ms["demosaic+upstream"],
        "denoise_bilateral": denoise_ms,
        "ccm+tone+sharpen": rest_ms,
    }
    slowest = max(parts, key=parts.get)
    total = stage_ms["full"]
    return {
        "crop": size,
        "full_pipeline_ms": _mean_std(times),
        "parts_ms": {k: round(v, 2) for k, v in parts.items()},
        "slowest_stage_name": slowest,
        "slowest_stage_fraction": [
            round(parts[slowest] / total, 3) if total > 0 else 0.0,
            0.0,
        ],
    }


def main() -> None:
    cal = ensure_maps(load_calibration())
    payload = json.loads(RESULTS.read_text(encoding="utf-8"))

    print("=== ONNX learned-stage latency ===")
    cpu_times, cpu_prov = time_onnx(prefer_cuda=False)
    print(f"CPU ({cpu_prov}) {SIZE}: {_mean_std(cpu_times)} ms")
    payload["latency_image_size_px"] = list(SIZE)
    payload["latency_learned_stage_cpu_ms"] = _mean_std(cpu_times)

    try:
        gpu_times, gpu_prov = time_onnx(prefer_cuda=True)
        print(f"GPU attempt ({gpu_prov}) {SIZE}: {_mean_std(gpu_times)} ms")
        if "CUDA" in gpu_prov:
            payload["latency_learned_stage_gpu_ms"] = _mean_std(gpu_times)
            payload["gpu_device"] = gpu_prov
        else:
            # Provider list fell back to CPU (missing CUDA/cuDNN DLLs on PATH).
            payload["latency_learned_stage_gpu_ms"] = None
            payload["gpu_device"] = None
            print("CUDA EP unavailable; leaving gpu latency null")
    except Exception as exc:  # noqa: BLE001
        print(f"GPU timing skipped: {exc}")
        payload["latency_learned_stage_gpu_ms"] = None
        payload["gpu_device"] = None

    print("=== full pipeline timing ===")
    pipe = time_pipeline_stages(cal)
    print(pipe)
    payload["latency_full_pipeline_ms"] = pipe["full_pipeline_ms"]
    payload["slowest_stage_name"] = pipe["slowest_stage_name"]
    payload["slowest_stage_fraction"] = pipe["slowest_stage_fraction"]

    RESULTS.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    detail = ROOT / "calibration" / "part_c_latency.json"
    detail.write_text(json.dumps(pipe, indent=2) + "\n", encoding="utf-8")
    print(f"updated {RESULTS}")


if __name__ == "__main__":
    main()
