"""Build or load shading + defective-pixel maps.

By default loads shipped calibration/d5200_maps.npz. Pass --force to rebuild
from Project 1 flats/darks when this repo sits beside project_1.

    uv run python scripts/build_calibration_maps.py
    uv run python scripts/build_calibration_maps.py --force
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from isp.calibration import MAPS_PATH, default_calibration, ensure_maps  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild maps from Project 1 flats/darks (requires sibling project_1/)",
    )
    args = parser.parse_args()

    if not args.force and MAPS_PATH.is_file():
        cal = ensure_maps(default_calibration(), force=False)
        print(f"loaded existing {MAPS_PATH.name}")
        print(f"shading mosaic {cal.shading_mosaic.shape}")
        print(
            f"defective pixels {cal.n_defective} "
            f"(threshold {cal.defective_threshold_dn:.2f} DN)"
        )
        return

    cal = ensure_maps(default_calibration(), force=True)
    print(f"shading mosaic {cal.shading_mosaic.shape}")
    print(
        f"defective pixels {cal.n_defective} "
        f"(threshold {cal.defective_threshold_dn:.2f} DN)"
    )
    print(f"wrote {MAPS_PATH}")


if __name__ == "__main__":
    main()
