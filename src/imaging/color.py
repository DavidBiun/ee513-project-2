"""ColorChecker 24 measurement: find and sample the chart, white balance, fit a 3x3 matrix, score Delta E.

Patch order is the X-Rite order: dark skin at index 0, white at 18, black at 23.
Images are linear RGB, for example from imaging.raw.linear_rgb.
"""

import colour
import cv2
import numpy as np

from imaging import psu

REF_NAME = "ColorChecker24 - After November 2014"
WHITE_INDEX = 18          # patch 19, white
MIDGRAY_INDEX = 21        # patch 22, neutral 5, the mid gray
NEUTRAL_SLICE = slice(18, 24)


def to_display(rgb, scale=None, percentile=99.0):
    """Linear RGB scaled so the given percentile is white, then sRGB encoded."""
    if scale is None:
        scale = np.percentile(rgb, percentile)
    encoded = psu.linear_to_srgb(np.clip(rgb / max(float(scale), 1e-8), 0, 1))
    return np.clip(encoded, 0, 1)


def normalize_flat(flat):
    """Each channel divided by its own center, so the center is 1."""
    h, w, _ = flat.shape
    y0, y1 = int(0.45 * h), int(0.55 * h)
    x0, x1 = int(0.45 * w), int(0.55 * w)
    center = flat[y0:y1, x0:x1].mean(axis=(0, 1))
    return flat / np.maximum(center, 1e-8), center


def region_mean(image, box):
    y0, y1, x0, x1 = box
    return image[y0:y1, x0:x1].mean(axis=(0, 1))


def corner_and_center(image):
    """Mean of a small top-left corner window and of the same-size center window."""
    h, w, _ = image.shape
    side_y, side_x = int(0.06 * h), int(0.06 * w)
    inset_y, inset_x = int(0.04 * h), int(0.04 * w)
    corner = (inset_y, inset_y + side_y, inset_x, inset_x + side_x)
    cy, cx = h // 2, w // 2
    center = (cy - side_y // 2, cy + side_y // 2, cx - side_x // 2, cx + side_x // 2)
    return region_mean(image, corner), region_mean(image, center)


def center_profile(image, band=30):
    """Column profile averaged over a horizontal band through the center."""
    h, w, _ = image.shape
    y0, y1 = h // 2 - band, h // 2 + band
    return image[y0:y1].mean(axis=0)


def find_center_chart(rgb):
    """4 by 6 patch centers of the chart nearest the middle of the frame.

    Frames may contain neighboring charts as well; the lattice closest to the
    image center is the one returned. Returns (row centers, column centers,
    patch width), all in the pixels of rgb.
    """
    small = cv2.resize(rgb, (rgb.shape[1] // 4, rgb.shape[0] // 4), interpolation=cv2.INTER_AREA)
    scale = np.array([rgb.shape[1] / small.shape[1], rgb.shape[0] / small.shape[0]])
    gray = small.mean(axis=-1)
    board = np.percentile(gray, 20)
    hi = np.percentile(gray, 99)
    mask = (gray > board + 0.22 * (hi - board)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
    areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] > 40]
    if not areas:
        raise RuntimeError("no patches")
    median_area = float(np.median(areas))
    points = []
    for i in range(1, count):
        x, y, w, h, area = [float(v) for v in stats[i]]
        if area < 0.35 * median_area or area > 2.2 * median_area:
            continue
        if not 0.6 <= w / max(h, 1) <= 1.7:
            continue
        points.append([centroids[i][0], centroids[i][1], w, h])
    points = np.array(points)
    patch_width = float(np.median(points[:, 2]))

    def cluster(values):
        values = np.sort(values)
        groups = [[values[0]]]
        for value in values[1:]:
            if value - groups[-1][-1] > 0.7 * patch_width:
                groups.append([value])
            else:
                groups[-1].append(value)
        return [float(np.mean(group)) for group in groups]

    rows = cluster(points[:, 1])
    cols = cluster(points[:, 0])
    gaps = np.diff(rows)
    pitch = float(np.median(gaps[gaps < np.median(gaps) * 1.5])) if len(gaps) else patch_width

    def runs(centers):
        groups = [[centers[0]]]
        for value in centers[1:]:
            if value - groups[-1][-1] > 1.7 * pitch:
                groups.append([value])
            else:
                groups[-1].append(value)
        return groups

    height, width = gray.shape
    best = None
    for row_run in runs(rows):
        if len(row_run) < 4:
            continue
        for col_run in runs(cols):
            if len(col_run) < 6:
                continue
            row_run = row_run[:4] if len(row_run) > 4 else row_run
            col_run = _six_columns(col_run, pitch)
            if len(row_run) != 4 or len(col_run) != 6:
                continue
            center_y, center_x = np.mean(row_run), np.mean(col_run)
            distance = (center_y - height / 2) ** 2 + (center_x - width / 2) ** 2
            if best is None or distance < best[0]:
                best = (distance, row_run, col_run, patch_width)
    if best is None:
        raise RuntimeError("no 4 by 6 chart")
    _, row_run, col_run, patch_width = best
    rows_q = np.array(row_run) * scale[1]
    cols_q = np.array(col_run) * scale[0]
    return rows_q, cols_q, patch_width * float(scale.mean())


def _six_columns(cols, pitch):
    cols = list(cols)
    while len(cols) > 6:
        # Drop the column farthest from the median gap, at an end.
        gaps = np.diff(cols)
        if gaps[0] > gaps[-1]:
            cols = cols[1:]
        else:
            cols = cols[:-1]
    return cols


def sample_windows(rgb, windows):
    means = np.zeros((len(windows), 3))
    for index, (y0, y1, x0, x1) in enumerate(windows):
        means[index] = rgb[y0:y1, x0:x1].mean(axis=(0, 1))
    return means


def assert_hue(balanced, where):
    """Dark skin is redder than it is blue, and blue sky is the other way."""
    skin, sky = balanced[0], balanced[2]
    if not (skin[0] > skin[2] and sky[2] > sky[0]):
        raise SystemExit(f"patch order failed the hue check at {where}: "
                         f"dark skin {np.round(skin, 4)}, blue sky {np.round(sky, 4)}")


def sample_grid(rgb, rows, cols, patch_width):
    """Mean of the middle half of each patch. rows, cols are patch centers."""
    half = 0.25 * patch_width
    means = np.zeros((len(rows), len(cols), 3))
    windows = []
    for i, y in enumerate(rows):
        for j, x in enumerate(cols):
            y0 = int(np.clip(round(y - half), 0, rgb.shape[0] - 1))
            y1 = int(np.clip(round(y + half), y0 + 1, rgb.shape[0]))
            x0 = int(np.clip(round(x - half), 0, rgb.shape[1] - 1))
            x1 = int(np.clip(round(x + half), x0 + 1, rgb.shape[1]))
            means[i, j] = rgb[y0:y1, x0:x1].mean(axis=(0, 1))
            windows.append((y0, y1, x0, x1))
    return means, windows


def orient_chart(means, windows):
    """Put dark skin at index 0 and white at index 18.

    The gray row is the one whose luminance is monotonic. A chart upside down in
    the frame is rotated 180 degrees. A neutral is not gray in camera RGB until it
    is white balanced, so the test is the shape of the ramp, not the chroma.
    """
    grid = means.reshape(4, 6, 3)
    boxes = np.array(windows).reshape(4, 6, 4)
    luminance = grid.mean(axis=-1)
    scores = []
    for row in luminance:
        correlation = np.corrcoef(np.arange(6), row)[0, 1]
        scores.append(abs(correlation) * (row.max() - row.min()))
    neutral = int(np.argmax(scores))
    if neutral == 0:
        grid = grid[::-1, ::-1]
        boxes = boxes[::-1, ::-1]
        turned = "rotated 180 degrees to put the gray ramp along the bottom"
    elif neutral == 3:
        turned = "already upright, gray ramp along the bottom"
    else:
        raise RuntimeError(f"gray ramp is row {neutral}, not an edge row")
    if grid.mean(-1)[3, 0] < grid.mean(-1)[3, -1]:
        grid = grid[:, ::-1]
        boxes = boxes[:, ::-1]
        turned += ", columns flipped so white is on the left"
    order = grid.mean(-1)[3]
    if not np.all(np.diff(order) < 0):
        raise RuntimeError("bottom row is not a white-to-black ramp")
    return grid.reshape(24, 3), [tuple(v) for v in boxes.reshape(24, 4)], turned


def reference_xyz():
    """Patch names and published XYZ of the ColorChecker named by REF_NAME."""
    checker = colour.CCS_COLOURCHECKERS[REF_NAME]
    names = list(checker.data)
    xyY = np.array([checker.data[name] for name in names], dtype=float)
    xyz = np.asarray(colour.xyY_to_XYZ(xyY), dtype=float)
    return names, xyz


def white_balance(patches, gray_index=MIDGRAY_INDEX):
    """Gains that make the mid gray equal RGB, normalized so green is 1."""
    gray = patches[gray_index]
    gains = gray[1] / gray
    return gains, patches * gains


def fit_matrix(balanced, target):
    """Least squares M with target = balanced @ M.T, over the rows given."""
    solved, _, _, _ = np.linalg.lstsq(balanced, target, rcond=None)
    return solved.T


def exposure_scale(mapped_white, published_white):
    """Y only. Scaling on all of XYZ would let the white's chromaticity error set the exposure."""
    return float(published_white[1] / mapped_white[1])


def delta_e(camera_xyz, reference, white_index=WHITE_INDEX):
    """CIEDE2000 per patch, both sets converted to Lab against the camera's white patch."""
    white = camera_xyz[white_index]
    lab_camera = psu.xyz_to_lab(camera_xyz, white)
    lab_reference = psu.xyz_to_lab(reference, white)
    return np.asarray(colour.delta_E(lab_camera, lab_reference, method="CIE 2000"), dtype=float)


def srgb_xyz(balanced):
    return psu.linear_rgb_to_xyz(balanced)


def scaled_xyz(mapped, reference, white_index=WHITE_INDEX):
    scale = exposure_scale(mapped[white_index], reference[white_index])
    return mapped * scale, scale


def evaluate(balanced, matrix, reference):
    """Delta E before the matrix (the sRGB matrix) and after it, each at its own exposure scale."""
    before, scale_before = scaled_xyz(srgb_xyz(balanced), reference)
    after_raw = balanced @ matrix.T
    after, scale_after = scaled_xyz(after_raw, reference)
    return {
        "before": delta_e(before, reference),
        "after": delta_e(after, reference),
        "scale_before": scale_before,
        "scale_after": scale_after,
    }


def known_answer_check(reference, tolerance=1e-6):
    """A perfect camera: the reference XYZ converted to linear sRGB, at an arbitrary exposure.

    That stands in for the patch means and the matrix fit. Every Delta E must
    come back 0, before the matrix and after it.
    """
    perfect = 0.37 * np.linalg.solve(psu.SRGB_TO_XYZ, reference.T).T
    result = evaluate(perfect, fit_matrix(perfect, reference), reference)
    worst = float(max(result["before"].max(), result["after"].max()))
    if worst > tolerance:
        raise SystemExit(f"known-answer check failed: worst Delta E {worst:.2e}, expected 0")
    return worst


def bradford_d65_to_d50(xyz):
    """Von Kries adaptation with the Bradford matrix, D65 to D50."""
    observer = "CIE 1931 2 Degree Standard Observer"
    d65 = colour.xy_to_XYZ(colour.CCS_ILLUMINANTS[observer]["D65"])
    d50 = colour.xy_to_XYZ(colour.CCS_ILLUMINANTS[observer]["D50"])
    matrix = colour.adaptation.matrix_chromatic_adaptation_VonKries(d65, d50, transform="Bradford")
    return np.asarray(xyz, dtype=float) @ np.asarray(matrix, dtype=float).T


def column_angles(a, b):
    """Angle in degrees between matching columns of two matrices."""
    angles = []
    for column in range(3):
        left, right = a[:, column], b[:, column]
        cosine = np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right))
        angles.append(float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))))
    return angles
