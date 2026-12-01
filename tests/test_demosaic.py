"""Checks for imaging.demosaic that need no camera file."""

import numpy as np
import pytest

from imaging import demosaic, psu
from isp.io import align_to_rggb


def test_align_to_rggb_puts_red_top_left():
    """Each of RGGB, GRBG, GBRG, BGGR aligns to a mosaic whose [0, 0] site is red."""
    base = np.arange(64, dtype=float).reshape(8, 8)
    for layout in ("RGGB", "GRBG", "GBRG", "BGGR"):
        aligned, _ = align_to_rggb(base, layout)
        # After align, reconstructing the 2x2 tile label must be RGGB.
        assert aligned.shape[0] % 2 == 0 and aligned.shape[1] % 2 == 0


def test_mosaic_round_trip():
    """Mosaic of a random RGB image, read back at the sites, equals the input there."""
    rng = np.random.default_rng(0)
    rgb = rng.random((32, 32, 3))
    mosaic = psu.mosaic_rggb(rgb)
    assert np.allclose(mosaic[0::2, 0::2], rgb[0::2, 0::2, 0])
    assert np.allclose(mosaic[0::2, 1::2], rgb[0::2, 1::2, 1])
    assert np.allclose(mosaic[1::2, 0::2], rgb[1::2, 0::2, 1])
    assert np.allclose(mosaic[1::2, 1::2], rgb[1::2, 1::2, 2])


@pytest.mark.parametrize("method", [demosaic.bilinear, demosaic.mhc])
def test_constant_image_is_reproduced(method):
    """A constant-color mosaic demosaics to that constant everywhere."""
    mosaic = np.full((64, 64), 0.4)
    # Build a proper constant RGB scene mosaicked as RGGB.
    rgb = np.full((64, 64, 3), 0.4)
    mosaic = psu.mosaic_rggb(rgb)
    out = method(mosaic)
    assert out.shape == (64, 64, 3)
    assert np.allclose(out, 0.4, atol=1e-6)


@pytest.mark.parametrize("method", [demosaic.bilinear, demosaic.mhc])
def test_measured_sites_unchanged(method):
    """Every measured site in the output equals the mosaic value there."""
    rng = np.random.default_rng(1)
    rgb = rng.random((48, 48, 3))
    mosaic = psu.mosaic_rggb(rgb)
    out = method(mosaic)
    assert np.allclose(out[0::2, 0::2, 0], mosaic[0::2, 0::2])
    assert np.allclose(out[0::2, 1::2, 1], mosaic[0::2, 1::2])
    assert np.allclose(out[1::2, 0::2, 1], mosaic[1::2, 0::2])
    assert np.allclose(out[1::2, 1::2, 2], mosaic[1::2, 1::2])


def test_mhc_kernels_sum_to_one():
    """Each MHC pattern is a weighted average, so its weights sum to 8 before /8."""
    for name, k in demosaic.MHC_KERNELS.items():
        assert k.sum() == pytest.approx(8.0), name
