"""Predicted MTF (diffraction and photodiode aperture) and the edge regions of a dark-square target.

Every frequency in the predictions is in cycles per micrometre.
"""

import cv2
import numpy as np

WAVELENGTH_UM = 0.55
EDGE_FRACTION = 0.6   # central part of each edge used, away from the square's corners
HALF_WIDTH = 40       # pixels either side of the edge


def mtf_diffraction(nu, cutoff):
    """Diffraction-limited MTF of a circular aperture; cutoff = 1 / (lambda N)."""
    s = np.clip(np.asarray(nu, float) / cutoff, 0, 1)
    return (2 / np.pi) * (np.arccos(s) - s * np.sqrt(1 - s ** 2))


def mtf_pixel(nu, pitch):
    """MTF of a square photodiode aperture of width pitch."""
    return np.abs(np.sinc(np.asarray(nu, float) * pitch))  # np.sinc(x) = sin(pi x) / (pi x)


def central_square(plane):
    """Corners (4 x 2, x/y in plane pixels) of the dark square nearest the image centre."""
    small = cv2.GaussianBlur(plane, (0, 0), 2)
    lo, hi = np.percentile(small, [2, 98])
    # A quarter of the way up rather than half: the paper is unevenly lit, and its dim side
    # falls below the midpoint and joins the squares into one region.
    dark = (small < lo + 0.25 * (hi - lo)).astype(np.uint8)
    contours, _ = cv2.findContours(dark, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    h, w = plane.shape
    centre = np.array([w / 2, h / 2])
    best = None
    for c in contours:
        area = cv2.contourArea(c)
        if area < 0.01 * h * w:
            continue
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) != 4:
            continue
        d = np.linalg.norm(approx.reshape(-1, 2).mean(axis=0) - centre)
        if best is None or d < best[0]:
            best = (d, approx.reshape(-1, 2).astype(float))
    if best is None:
        raise SystemExit("central square not found")
    return best[1]


def edge_rois(corners, edge_fraction=EDGE_FRACTION, half_width=HALF_WIDTH):
    """Four (name, row slice, col slice, transpose) regions centred on the square's edges."""
    rois = []
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        mid = (a + b) / 2
        length = np.linalg.norm(b - a)
        half_len = edge_fraction * length / 2
        vertical = abs(b[1] - a[1]) > abs(b[0] - a[0])
        if vertical:
            rows = slice(int(mid[1] - half_len), int(mid[1] + half_len))
            cols = slice(int(mid[0] - half_width), int(mid[0] + half_width))
            name = "left" if mid[0] < corners[:, 0].mean() else "right"
        else:
            rows = slice(int(mid[1] - half_width), int(mid[1] + half_width))
            cols = slice(int(mid[0] - half_len), int(mid[0] + half_len))
            name = "top" if mid[1] < corners[:, 1].mean() else "bottom"
        rois.append((name, rows, cols, not vertical))
    order = {"left": 0, "right": 1, "top": 2, "bottom": 3}
    return sorted(rois, key=lambda r: order[r[0]])
