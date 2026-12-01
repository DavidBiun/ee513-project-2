"""Slanted-edge MTF measurement (ISO 12233 style), shared by Part 3 (validation) and Part 4.

Steps: locate the edge in every row by its half-amplitude crossing, fit a straight line through
those locations with outliers rejected, project every pixel onto the edge normal, average the projected values in
bins of a quarter pixel to get a supersampled edge spread function (ESF), differentiate it to get
the line spread function (LSF), apply a Hamming window centred on the LSF peak, and take the
magnitude of its Fourier transform, normalised to 1 at zero frequency.

The binning (a boxcar of one bin) and the central difference (a two-bin derivative) each act as a
filter on the result; with correct=True their known transfer functions are divided out.

Frequencies are in cycles per pixel of the array passed in. For a Bayer green plane that pixel is
the green-plane sample spacing, 2p.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

OVERSAMPLE = 4  # bins per pixel


@dataclass
class EdgeResult:
    angle_deg: float      # edge tilt from the column direction
    esf_x: np.ndarray     # bin centres, pixels along the edge normal
    esf: np.ndarray
    lsf: np.ndarray       # windowed, normalised to unit area
    freq: np.ndarray      # cycles per pixel
    mtf: np.ndarray
    mtf50: float          # cycles per pixel

    def mtf_at(self, f):
        return float(np.interp(f, self.freq, self.mtf))


def _row_edge_positions(roi):
    """Sub-pixel edge position in each row: where the lightly smoothed row crosses halfway
    between its dark and bright levels. A derivative centroid would be pulled toward the middle
    of the region by noise summed over every pixel of the row."""
    sm = gaussian_filter1d(roi, 1.0, axis=1)
    lo = np.percentile(sm, 10, axis=1, keepdims=True)
    hi = np.percentile(sm, 90, axis=1, keepdims=True)
    s = sm - (lo + hi) / 2
    grad = np.abs(np.gradient(sm, axis=1))
    pos = np.full(roi.shape[0], np.nan)
    for r in range(roi.shape[0]):
        i = np.flatnonzero(np.sign(s[r, :-1]) != np.sign(s[r, 1:]))
        if len(i) == 0:
            continue
        i = i[np.argmax(grad[r, i])]  # the crossing on the steepest part, if noise adds others
        pos[r] = i + s[r, i] / (s[r, i] - s[r, i + 1])
    return pos


def _fit_edge(pos):
    """Straight line through the row positions, refitted once without outliers beyond 3 MAD."""
    y = np.arange(len(pos))
    ok = np.isfinite(pos)
    slope, intercept = np.polyfit(y[ok], pos[ok], 1)
    resid = pos - (slope * y + intercept)
    mad = np.nanmedian(np.abs(resid[ok] - np.nanmedian(resid[ok])))
    ok &= np.abs(resid) <= 3 * 1.4826 * max(mad, 1e-6)
    return np.polyfit(y[ok], pos[ok], 1)


def measure(roi, correct=True, window=True):
    """MTF of a near-vertical edge in roi (2-D, linear data). Transpose a near-horizontal edge first."""
    roi = np.asarray(roi, float)
    rows, cols = roi.shape
    y = np.arange(rows)

    slope, intercept = _fit_edge(_row_edge_positions(roi))

    # Signed perpendicular distance of every pixel centre from the fitted edge.
    cos_t = 1 / np.sqrt(1 + slope ** 2)
    xx, yy = np.meshgrid(np.arange(cols), y)
    dist = (xx - (slope * yy + intercept)) * cos_t

    bins = np.round(dist * OVERSAMPLE).astype(int).ravel()
    bins -= bins.min()
    counts = np.bincount(bins)
    sums = np.bincount(bins, weights=roi.ravel())
    filled = counts > 0
    idx = np.arange(len(counts))
    esf = np.interp(idx, idx[filled], sums[filled] / counts[filled])
    # Drop the sparsely populated ends, where a bin holds only a few samples.
    keep = np.flatnonzero(counts >= max(1, 0.5 * np.median(counts[filled])))
    esf = esf[keep[0]:keep[-1] + 1]
    esf_x = (np.arange(len(esf)) + keep[0] + (dist.min() * OVERSAMPLE).round()) / OVERSAMPLE

    lsf = np.gradient(esf)  # central difference in the interior
    if lsf.sum() < 0:
        lsf = -lsf
    if window:
        n = len(lsf)
        centre = np.argmax(np.abs(lsf))
        # Hamming window as wide as the data allows, centred on the peak.
        half = max(centre, n - 1 - centre)
        k = np.arange(n) - centre
        lsf = lsf * (0.54 + 0.46 * np.cos(np.pi * k / half))
    lsf = lsf / lsf.sum()

    n = len(lsf)
    spectrum = np.abs(np.fft.rfft(lsf))
    freq = np.fft.rfftfreq(n, d=1 / OVERSAMPLE)  # cycles per pixel
    mtf = spectrum / spectrum[0]
    if correct:
        h = 1 / OVERSAMPLE
        # Binning: boxcar of width h. Central difference: transfer sin(2 pi f h) / (2 pi f h).
        mtf = mtf / (np.sinc(freq * h) * np.sinc(2 * freq * h))

    below = np.flatnonzero(mtf < 0.5)
    if len(below) == 0:
        mtf50 = np.nan
    else:
        i = below[0]
        f0, f1, m0, m1 = freq[i - 1], freq[i], mtf[i - 1], mtf[i]
        mtf50 = f0 + (0.5 - m0) * (f1 - f0) / (m1 - m0)

    angle = np.degrees(np.arctan(slope))
    return EdgeResult(angle, esf_x, esf, lsf, freq, mtf, float(mtf50))
