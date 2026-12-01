"""Unit checks for the embeddable isp package (no camera files required)."""

from __future__ import annotations

import numpy as np
import pytest

from isp import Calibration, PipelineConfig, run_isp
from isp.io import align_to_rggb, as_shot_wb_gains
from isp.stages.black import apply_black_level
from isp.stages.defective import correct_defective
from isp.stages.white_balance import white_balance_mosaic


def _synthetic_rggb(h=64, w=64, value=1000.0) -> np.ndarray:
    """Constant-ish RGGB mosaic in DN."""
    mosaic = np.full((h, w), value, dtype=float)
    mosaic[0::2, 0::2] = value * 0.7  # R
    mosaic[1::2, 1::2] = value * 0.5  # B
    return mosaic


def test_align_to_rggb_identity():
    mosaic = _synthetic_rggb()
    aligned, offset = align_to_rggb(mosaic, "RGGB")
    assert offset == (0, 0)
    assert aligned.shape == mosaic.shape


def test_align_grbg():
    mosaic = _synthetic_rggb(66, 66)
    # Pretend the file is GRBG: red is at (0, 1).
    aligned, offset = align_to_rggb(mosaic, "GRBG")
    assert offset == (0, 1)
    assert aligned.shape[0] % 2 == 0 and aligned.shape[1] % 2 == 0


def test_as_shot_wb_normalizes_green():
    assert as_shot_wb_gains((1.738, 1.0, 1.965, 1.0)) == pytest.approx(
        (1.738, 1.0, 1.965)
    )
    # Unequal greens: average then normalize.
    assert as_shot_wb_gains((2.0, 1.0, 3.0, 1.5)) == pytest.approx(
        (2.0 / 1.25, 1.0, 3.0 / 1.25)
    )


def test_black_level_ablation():
    raw = np.array([[100.0, 200.0], [150.0, 250.0]])
    with_bl = apply_black_level(raw, black=50, white=250, subtract_black=True)
    without = apply_black_level(raw, black=50, white=250, subtract_black=False)
    assert with_bl[0, 0] == pytest.approx(0.25)
    assert without[0, 0] == pytest.approx(100 / 250)


def test_defective_replacement():
    mosaic = np.ones((8, 8), dtype=float)
    mosaic[2, 2] = 999.0
    mask = np.zeros_like(mosaic, dtype=bool)
    mask[2, 2] = True
    out = correct_defective(mosaic, mask)
    assert out[2, 2] == pytest.approx(1.0)


def test_white_balance_preserves_green():
    mosaic = np.ones((4, 4), dtype=float)
    out = white_balance_mosaic(mosaic, (2.0, 1.0, 3.0))
    assert out[0, 1] == pytest.approx(1.0)  # Gr
    assert out[0, 0] == pytest.approx(1.0)  # R clipped


def test_run_isp_synthetic_smoke():
    """Full chain on a tiny mosaic with maps disabled via empty masks."""
    cal = Calibration(
        black_level_dn=0.0,
        white_level_dn=4000.0,
        wb_gains=(1.5, 1.0, 2.0),
        shading_mosaic=np.ones((64, 64)),
        defective_mask=np.zeros((64, 64), dtype=bool),
    )
    raw = _synthetic_rggb(64, 64, value=2000.0)
    rgb = run_isp(
        raw,
        cal=cal,
        config=PipelineConfig(
            demosaic="bilinear",
            denoise="none",
            sharpen_amount=0.0,
        ),
    )
    assert rgb.shape == (64, 64, 3)
    assert np.isfinite(rgb).all()
    assert 0.0 <= rgb.min() <= rgb.max() <= 1.0


def test_quarter_remosaic_round_trip():
    from isp.burst import quarter_rgb, remosaic_rggb

    mosaic = _synthetic_rggb(32, 32, value=0.4)
    mosaic = mosaic / mosaic.max()
    ref = quarter_rgb(mosaic)
    back = remosaic_rggb(ref)
    # Measured sites of the remosaic must match the quarter-res channels.
    assert np.allclose(back[0::2, 0::2], ref[0::2, 0::2, 0])
    assert np.allclose(back[1::2, 1::2], ref[1::2, 1::2, 2])


def test_mosaic_to_linear_rgb_honors_origin():
    from isp.linear_rgb import mosaic_to_linear_rgb

    h, w = 64, 64
    shading = np.ones((h, w), dtype=float)
    shading[:, w // 2 :] = 2.0  # right half darker after correction
    cal = Calibration(
        black_level_dn=0.0,
        white_level_dn=4000.0,
        wb_gains=(1.0, 1.0, 1.0),
        shading_mosaic=shading,
        defective_mask=np.zeros((h, w), dtype=bool),
    )
    raw = np.full((32, 32), 2000.0)
    left = mosaic_to_linear_rgb(raw, cal, origin=(0, 0), demosaic=lambda x: np.stack([x, x, x], -1))
    right = mosaic_to_linear_rgb(raw, cal, origin=(0, 32), demosaic=lambda x: np.stack([x, x, x], -1))
    assert left.mean() > 1.5 * right.mean()


def test_synthetic_train_pair_shapes_and_chroma():
    from isp.learned import synthetic_train_pair

    h, w = 96, 96
    cal = Calibration(
        black_level_dn=0.0,
        white_level_dn=4000.0,
        wb_gains=(1.5, 1.0, 2.5),
        conversion_gain_dn_per_e=0.5,
        read_noise_e=2.0,
        shading_mosaic=np.ones((h, w)),
        defective_mask=np.zeros((h, w), dtype=bool),
    )
    mosaic = np.full((h, w), 1000.0)
    noisy, clean = synthetic_train_pair(
        mosaic, cal, iso=1600, r0=2, c0=4, patch=32, rng=np.random.default_rng(0)
    )
    assert noisy.shape == clean.shape == (32, 32, 3)
    assert np.isfinite(noisy).all() and np.isfinite(clean).all()
    # Shared ISP: clean is deterministic; noisy should differ and show more B energy.
    assert not np.allclose(noisy, clean)
    assert noisy[..., 2].std() > clean[..., 2].std()
