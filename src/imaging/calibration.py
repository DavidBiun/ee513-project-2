"""Checkerboard corner detection and board geometry for cv2.calibrateCamera."""

import cv2
import numpy as np

from imaging.raw import load_bgr

PATTERN = (9, 6)
SQUARE_MM = 20.0
DETECT_FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
# Half-width of the cornerSubPix search; it has to grow with the square size in pixels
# (200-360 px on the D5200), or blurred corners on steep views refine to the wrong spot.
SUBPIX_WIN = (21, 21)
SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
INTRINSIC_NAMES = ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"]


def board_points(pattern, square):
    """3D corner positions on the flat board (z = 0), in millimetres."""
    obj = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    obj[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square
    return obj


def line_residuals(pts):
    """Signed perpendicular distance of each point from the total-least-squares line through them."""
    vx, vy, x0, y0 = cv2.fitLine(pts.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    return (pts[:, 0] - x0) * vy - (pts[:, 1] - y0) * vx, (vx, vy, x0, y0)


def detect(paths):
    """(path, (w, h), found, corners) per capture, corners refined with cornerSubPix."""
    results = []
    for path in paths:
        gray = cv2.cvtColor(load_bgr(path), cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, PATTERN, DETECT_FLAGS)
        if found:
            corners = cv2.cornerSubPix(gray, corners, SUBPIX_WIN, (-1, -1), SUBPIX_CRITERIA)
        results.append((path, gray.shape[::-1], found, corners))
        print(f"  {'found ' if found else 'FAILED'}  {path.name}  {gray.shape[1]} x {gray.shape[0]}")
    return results


def draw_example(path, corners, out_path):
    """Save a 1600 px wide JPEG of the capture with its detected corners drawn on it."""
    img = load_bgr(path)
    scale = 1600 / max(img.shape[:2])
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.drawChessboardCorners(small, PATTERN, corners * scale, True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), small, [cv2.IMWRITE_JPEG_QUALITY, 92])
