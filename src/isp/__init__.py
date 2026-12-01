"""Project 2 classical image signal processor.

Embeddable API::

    from isp import run_isp, run_isp_file, load_calibration, PipelineConfig

    rgb = run_isp_file("capture.NEF")
    rgb, stages = run_isp(mosaic, return_stages=True)

The package lives at ``project_2/src/isp`` and depends on the shared ``imaging``
library for demosaic kernels and the sRGB transfer function.
"""

from isp.calibration import Calibration, default_calibration, ensure_maps, save_defaults
from isp.evaluate import evaluate_ablation_on_burst, evaluate_demosaic_bursts
from isp.io import align_to_rggb, as_shot_wb_gains, load_raw, load_rggb
from isp.pipeline import PipelineConfig, run_isp, run_isp_file

# Alias matching the "load_calibration" wording in the package docstring.
load_calibration = default_calibration

__all__ = [
    "Calibration",
    "PipelineConfig",
    "align_to_rggb",
    "as_shot_wb_gains",
    "default_calibration",
    "ensure_maps",
    "evaluate_ablation_on_burst",
    "evaluate_demosaic_bursts",
    "load_calibration",
    "load_raw",
    "load_rggb",
    "run_isp",
    "run_isp_file",
    "save_defaults",
]

__version__ = "0.1.0"
