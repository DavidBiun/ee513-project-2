"""One-command Project 2 reproduction (after `uv sync`).

Loads shipped maps/checkpoints; does not retrain by default.

    uv sync && uv run python scripts/reproduce.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STEPS = [
    ["pytest", "-q"],
    ["python", "scripts/build_calibration_maps.py"],
    ["python", "scripts/evaluate_part_a.py"],
    ["python", "scripts/train_and_eval_denoise.py", "--skip-train"],
    ["python", "scripts/train_and_eval_noise2noise.py", "--skip-train"],
    ["python", "scripts/measure_latency.py"],
]


def main() -> int:
    for cmd in STEPS:
        print("\n==>", " ".join(cmd), flush=True)
        proc = subprocess.run(cmd, cwd=ROOT)
        if proc.returncode != 0:
            print(f"FAILED ({proc.returncode}): {' '.join(cmd)}", file=sys.stderr)
            return proc.returncode

    det_nefs = list((ROOT / "images" / "detector").glob("detector_ISO*.NEF"))
    if det_nefs:
        cmd = ["python", "scripts/run_detector_comparison.py"]
        print("\n==>", " ".join(cmd), flush=True)
        proc = subprocess.run(cmd, cwd=ROOT)
        if proc.returncode != 0:
            print(f"FAILED ({proc.returncode}): {' '.join(cmd)}", file=sys.stderr)
            return proc.returncode
    else:
        print(
            "\n==> skip detector comparison "
            "(no images/detector/*.NEF; reported counts stay in results2.json)",
            flush=True,
        )

    print("\nAll reproduction steps finished OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
