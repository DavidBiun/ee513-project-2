"""Part A metrics: burst demosaic scores, residual noise, stage ablation.

Writes project_2/results2.json (merging into the template) and a JSON sidecar
with full per-burst detail.

    uv run python project_2/scripts/evaluate_part_a.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from isp import ensure_maps, evaluate_ablation_on_burst, evaluate_demosaic_bursts, load_calibration  # noqa: E402

IMAGES = ROOT / "images"
BURSTS = [
    IMAGES / "burst_01_iso250",
    IMAGES / "burst_02_iso1600",
    IMAGES / "burst_03_iso6400",
]
TEMPLATE = ROOT / "results2.template.json"
RESULTS = ROOT / "results2.json"
DETAIL = ROOT / "calibration" / "part_a_metrics.json"

# Ablation on the mid-ISO burst: noisy enough to matter, not crushed by ISO 6400.
ABLATION_BURST = IMAGES / "burst_02_iso1600"


def _pair(mean_std: tuple[float, float], digits: int = 3) -> list[float]:
    return [round(mean_std[0], digits), round(mean_std[1], digits)]


def main() -> None:
    cal = ensure_maps(load_calibration())

    print("=== demosaic on burst averages ===")
    demo = evaluate_demosaic_bursts(BURSTS, cal)

    print("\n=== stage ablation (corner crop) ===")
    abl = evaluate_ablation_on_burst(
        ABLATION_BURST, cal, frame_index=0, crop_where="corner",
    )

    detail = {"demosaic": demo, "ablation": abl}
    DETAIL.parent.mkdir(parents=True, exist_ok=True)
    DETAIL.write_text(json.dumps(detail, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"\nwrote {DETAIL}")

    # Merge into existing results2.json when present so Part B/C fields survive.
    if RESULTS.is_file():
        payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    else:
        payload = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    payload["camera"] = cal.camera
    if "project1_repository_url" not in payload or payload["project1_repository_url"] == (
        "the repository holding your Project 1 results.json"
    ):
        payload["project1_repository_url"] = None  # fill when the public URL is known

    payload["demosaic_reference"] = (
        "2x2 block quarter resolution of the averaged burst, re-mosaicked"
    )
    payload["demosaic_reference_frames_averaged"] = demo["demosaic_reference_frames_averaged"]
    payload["n_demosaic_test_images"] = demo["n_demosaic_test_images"]
    payload["demosaic_psnr_bilinear_db"] = _pair(demo["demosaic_psnr_bilinear_db"], 2)
    payload["demosaic_psnr_mhc_db"] = _pair(demo["demosaic_psnr_mhc_db"], 2)
    payload["demosaic_ssim_bilinear"] = _pair(demo["demosaic_ssim_bilinear"], 4)
    payload["demosaic_ssim_mhc"] = _pair(demo["demosaic_ssim_mhc"], 4)

    # Residual / N for denoise GT: seed only if Part B has not written eval-burst values yet.
    payload["denoise_reference"] = "mean of N aligned frames of a static scene"
    if payload.get("n_denoise_test_pairs") in (None, 0):
        payload["denoise_ground_truth_frames_averaged"] = demo[
            "demosaic_reference_frames_averaged"
        ]
        payload["denoise_reference_residual_noise_dn"] = _pair(
            demo["residual_in_mean_dn"], 3
        )

    # Three template slots: black (D5200 finding), lens shading, tone-before-matrix.
    by_name = {row["name"]: row for row in abl["stages"]}
    chosen = [
        by_name["black level"],
        by_name["lens shading"],
        by_name["tone / gamma"],
    ]
    for i, row in enumerate(chosen, start=1):
        payload[f"ablation_stage_{i}_name"] = row["name"]
        payload[f"ablation_stage_{i}_change"] = row["change"]
        # Uncertainty: single crop for now; leave 0 rather than invent.
        payload[f"ablation_stage_{i}_psnr_cost_db"] = [round(row["psnr_cost_db"], 2), 0.0]

    RESULTS.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {RESULTS}")


if __name__ == "__main__":
    main()
