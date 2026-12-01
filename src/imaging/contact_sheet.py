"""Contact sheets: a letter-size page of JPEG thumbnails, or a strip of raw renderings."""

import math

import cv2
import matplotlib.pyplot as plt
import numpy as np
import rawpy
from PIL import Image, ImageDraw, ImageFont, ImageOps

DPI = 200
PAGE = (int(8.5 * DPI), int(11 * DPI))
MARGIN = int(0.4 * DPI)
GAP = int(0.08 * DPI)
EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def thumbnail(path, box):
    im = Image.open(path)
    im.draft("RGB", box)
    im = ImageOps.exif_transpose(im).convert("RGB")
    im.thumbnail(box, Image.LANCZOS)
    return im


def contact_sheet(paths, title, cols):
    """A PIL page (letter size at DPI) with every image labelled by number and file name."""
    rows = math.ceil(len(paths) / cols)
    title_font, label_font = font(int(0.16 * DPI)), font(int(0.075 * DPI))
    title_h = int(0.35 * DPI)
    label_h = int(0.12 * DPI)

    cell_w = (PAGE[0] - 2 * MARGIN - (cols - 1) * GAP) // cols
    cell_h = (PAGE[1] - 2 * MARGIN - title_h - (rows - 1) * GAP) // rows
    box = (cell_w, cell_h - label_h)

    page = Image.new("RGB", PAGE, "white")
    draw = ImageDraw.Draw(page)
    draw.text((PAGE[0] // 2, MARGIN), title, fill="black", font=title_font, anchor="mt")

    for k, path in enumerate(paths):
        r, c = divmod(k, cols)
        x0 = MARGIN + c * (cell_w + GAP)
        y0 = MARGIN + title_h + r * (cell_h + GAP)
        im = thumbnail(path, box)
        page.paste(im, (x0 + (cell_w - im.width) // 2, y0 + (box[1] - im.height) // 2))
        draw.text((x0 + cell_w // 2, y0 + box[1] + label_h // 2), f"{k + 1:02d}  {path.name}",
                  fill="black", font=label_font, anchor="mm")
    return page


def raw_strip(paths, out):
    """One row of half-size LibRaw renderings with file names, saved as a figure."""
    thumbs = []
    for p in paths:
        with rawpy.imread(str(p)) as raw:
            rgb = raw.postprocess(use_camera_wb=True, half_size=True, output_bps=8)
        thumbs.append(cv2.resize(rgb, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA))
    fig, axes = plt.subplots(1, len(thumbs), figsize=(3.2 * len(thumbs), 2.6))
    for ax, im, p in zip(np.atleast_1d(axes), thumbs, paths):
        ax.imshow(im)
        ax.set_title(p.name, fontsize=9)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
