"""Checks for imaging.demosaic that need no camera file.

Synthetic inputs with a known answer: a constant image must come back constant,
measured sites must come back untouched, and mosaicking a full-color image then
reading its sites must return the original values.
"""

import numpy as np
import pytest

from imaging import demosaic, psu


def test_align_to_rggb_puts_red_top_left():
    """Each of RGGB, GRBG, GBRG, BGGR aligns to a mosaic whose [0, 0] site is red."""
    pytest.skip("not written yet")


def test_mosaic_round_trip():
    """Item 3: mosaic_rggb of a random RGB image, read back at the sites, equals the input there."""
    pytest.skip("not written yet")


@pytest.mark.parametrize("method", [demosaic.bilinear, demosaic.mhc])
def test_constant_image_is_reproduced(method):
    """A constant-color mosaic demosaics to that constant everywhere, border included."""
    pytest.skip("not written yet")


@pytest.mark.parametrize("method", [demosaic.bilinear, demosaic.mhc])
def test_measured_sites_unchanged(method):
    """Item 12: every measured site in the output equals the mosaic value there."""
    pytest.skip("not written yet")


def test_mhc_kernels_sum_to_one():
    """Each MHC pattern is a weighted average, so its weights sum to 1."""
    pytest.skip("not written yet")
