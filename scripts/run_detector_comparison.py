"""Part C detector study: phone JPEG vs full ISP vs minimal raw path.

Bins the Bayer mosaic so ISP runs near DET_LONG_SIDE (fast enough for 33
scenes), then runs torchvision Faster R-CNN at confidence 0.5.

    uv run python project_2/scripts/run_detector_comparison.py
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from isp import PipelineConfig, ensure_maps, load_calibration, load_rggb, run_isp  # noqa: E402

DET_DIR = ROOT / "images" / "detector"
OUT_DIR = ROOT / "calibration" / "detector"
RESULTS = ROOT / "results2.json"
DETAIL = ROOT / "calibration" / "part_c_detector.json"

CONF_THRESH = 0.5
IOU_THRESH = 0.5
# ISP working resolution (long side of the binned mosaic). Detector input matches.
ISP_LONG_SIDE = 1200


def list_scenes() -> list[tuple[Path, Path]]:
    nefs = sorted(DET_DIR.glob("detector_ISO*.NEF"))
    pairs = []
    for nef in nefs:
        jpg = nef.with_suffix(".JPG")
        if not jpg.is_file():
            jpg = nef.with_suffix(".jpg")
        if not jpg.is_file():
            raise FileNotFoundError(f"missing JPEG for {nef.name}")
        pairs.append((nef, jpg))
    return pairs


def bin_rggb(mosaic: np.ndarray, long_side: int = ISP_LONG_SIDE) -> np.ndarray:
    """Box-bin each Bayer plane so the mosaicked long side is ~long_side.

    Preserves RGGB structure: each plane is resized with AREA, then re-interleaved.
    """
    m = np.asarray(mosaic, dtype=np.float32)
    h, w = m.shape
    scale = long_side / max(h, w)
    if scale >= 1.0:
        return m
    # Plane size is half the mosaic; target mosaic long side => plane long side / 2.
    th, tw = int(round(h * scale)), int(round(w * scale))
    th, tw = th - th % 2, tw - tw % 2
    ph, pw = th // 2, tw // 2
    planes = [
        cv2.resize(m[0::2, 0::2], (pw, ph), interpolation=cv2.INTER_AREA),
        cv2.resize(m[0::2, 1::2], (pw, ph), interpolation=cv2.INTER_AREA),
        cv2.resize(m[1::2, 0::2], (pw, ph), interpolation=cv2.INTER_AREA),
        cv2.resize(m[1::2, 1::2], (pw, ph), interpolation=cv2.INTER_AREA),
    ]
    out = np.empty((th, tw), dtype=np.float32)
    out[0::2, 0::2] = planes[0]
    out[0::2, 1::2] = planes[1]
    out[1::2, 0::2] = planes[2]
    out[1::2, 1::2] = planes[3]
    return out


def bin_maps(cal, src_shape, dst_shape):
    """Resize shading / defective maps to the binned mosaic shape."""
    sh = None
    if cal.shading_mosaic is not None:
        sh = bin_rggb_to_shape(
            cal.shading_mosaic[: src_shape[0], : src_shape[1]], dst_shape,
        )
    mask = None
    if cal.defective_mask is not None:
        m = cal.defective_mask[: src_shape[0], : src_shape[1]].astype(np.float32)
        mask = bin_rggb_to_shape(m, dst_shape) > 0.25
    return replace(cal, shading_mosaic=sh, defective_mask=mask)


def bin_rggb_to_shape(mosaic: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    th, tw = shape
    th, tw = th - th % 2, tw - tw % 2
    ph, pw = th // 2, tw // 2
    m = np.asarray(mosaic, dtype=np.float32)
    planes = [
        cv2.resize(m[0::2, 0::2], (pw, ph), interpolation=cv2.INTER_AREA),
        cv2.resize(m[0::2, 1::2], (pw, ph), interpolation=cv2.INTER_AREA),
        cv2.resize(m[1::2, 0::2], (pw, ph), interpolation=cv2.INTER_AREA),
        cv2.resize(m[1::2, 1::2], (pw, ph), interpolation=cv2.INTER_AREA),
    ]
    out = np.empty((th, tw), dtype=np.float32)
    out[0::2, 0::2] = planes[0]
    out[0::2, 1::2] = planes[1]
    out[1::2, 0::2] = planes[2]
    out[1::2, 1::2] = planes[3]
    return out


def to_uint8_rgb(img: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(img, dtype=float), 0.0, 1.0)
    return np.round(x * 255.0).astype(np.uint8)


def load_phone_jpeg(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"failed to read {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # Match ISP working resolution for a fair detector input size.
    h, w = rgb.shape[:2]
    scale = ISP_LONG_SIDE / max(h, w)
    if scale < 1.0:
        rgb = cv2.resize(
            rgb,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return rgb


def render_my_isp(mosaic: np.ndarray, cal) -> np.ndarray:
    cfg = PipelineConfig(demosaic="mhc", denoise="bilateral", sharpen_amount=0.4)
    return run_isp(mosaic, cal=cal, config=cfg)


def render_minimal(mosaic: np.ndarray, cal) -> np.ndarray:
    from imaging.psu import linear_to_srgb

    cfg = PipelineConfig(
        demosaic="mhc",
        denoise="none",
        apply_denoise=False,
        apply_ccm=False,
        apply_tone=False,
        apply_sharpen=False,
    )
    return linear_to_srgb(run_isp(mosaic, cal=cal, config=cfg))


def load_detector(device):
    import torch
    import torchvision
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights

    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=weights)
    model.to(device).eval()
    return model, weights.meta["categories"]


def detect(model, rgb_u8: np.ndarray, device, score_thresh: float = CONF_THRESH):
    import torch

    t = torch.from_numpy(rgb_u8).float().permute(2, 0, 1) / 255.0
    with torch.no_grad():
        out = model([t.to(device)])[0]
    scores = out["scores"].detach().cpu().numpy()
    boxes = out["boxes"].detach().cpu().numpy()
    labels = out["labels"].detach().cpu().numpy().astype(int)
    keep = scores >= score_thresh
    return {
        "boxes": boxes[keep],
        "labels": labels[keep],
        "scores": scores[keep],
        "image_shape": rgb_u8.shape[:2],
    }


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def agreement(pred: dict, ref: dict, iou_thresh: float = IOU_THRESH) -> float:
    if len(ref["labels"]) == 0:
        return 1.0 if len(pred["labels"]) == 0 else 0.0
    matched_ref = set()
    for pb, pl in zip(pred["boxes"], pred["labels"]):
        best_j, best_iou = -1, 0.0
        for j, (rb, rl) in enumerate(zip(ref["boxes"], ref["labels"])):
            if j in matched_ref or int(pl) != int(rl):
                continue
            iou = box_iou(pb, rb)
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_j >= 0 and best_iou >= iou_thresh:
            matched_ref.add(best_j)
    return float(len(matched_ref) / len(ref["labels"]))


def main() -> None:
    import torch
    from PIL import Image

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}", flush=True)
    cal = ensure_maps(load_calibration())
    model, categories = load_detector(device)
    scenes = list_scenes()
    print(f"{len(scenes)} scenes; ISP long side {ISP_LONG_SIDE}", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    totals = {
        "phone": {"n": 0, "scores": []},
        "mine": {"n": 0, "scores": []},
        "minimal": {"n": 0, "scores": []},
    }
    agree_mine, agree_min = [], []

    for i, (nef, jpg) in enumerate(scenes, start=1):
        stem = nef.stem
        t0 = time.perf_counter()
        mosaic_full, info = load_rggb(nef)
        mosaic = bin_rggb(mosaic_full, ISP_LONG_SIDE)
        cal_i = replace(
            bin_maps(cal, mosaic_full.shape, mosaic.shape),
            wb_gains=tuple(info["as_shot_wb"]),
        )

        phone = load_phone_jpeg(jpg)
        mine = to_uint8_rgb(render_my_isp(mosaic, cal_i))
        minimal = to_uint8_rgb(render_minimal(mosaic, cal_i))

        # Match spatial size to phone (small rounding differences).
        if mine.shape[:2] != phone.shape[:2]:
            mine = cv2.resize(mine, (phone.shape[1], phone.shape[0]), interpolation=cv2.INTER_AREA)
        if minimal.shape[:2] != phone.shape[:2]:
            minimal = cv2.resize(
                minimal, (phone.shape[1], phone.shape[0]), interpolation=cv2.INTER_AREA,
            )

        for name, arr in (("phone", phone), ("mine", mine), ("minimal", minimal)):
            Image.fromarray(arr).save(OUT_DIR / f"{stem}_{name}.jpg", quality=90)

        d_phone = detect(model, phone, device)
        d_mine = detect(model, mine, device)
        d_min = detect(model, minimal, device)

        a_mine = agreement(d_mine, d_phone)
        a_min = agreement(d_min, d_phone)
        agree_mine.append(a_mine)
        agree_min.append(a_min)

        for key, det in (("phone", d_phone), ("mine", d_mine), ("minimal", d_min)):
            totals[key]["n"] += int(len(det["scores"]))
            totals[key]["scores"].extend(float(s) for s in det["scores"])

        row = {
            "scene": stem,
            "iso": int(stem.split("_")[1].replace("ISO", "")),
            "n_phone": int(len(d_phone["scores"])),
            "n_mine": int(len(d_mine["scores"])),
            "n_minimal": int(len(d_min["scores"])),
            "mean_conf_phone": float(d_phone["scores"].mean()) if len(d_phone["scores"]) else None,
            "mean_conf_mine": float(d_mine["scores"].mean()) if len(d_mine["scores"]) else None,
            "mean_conf_minimal": float(d_min["scores"].mean()) if len(d_min["scores"]) else None,
            "agreement_mine": a_mine,
            "agreement_minimal": a_min,
            "phone_labels": [categories[int(x)] for x in d_phone["labels"]],
            "mine_labels": [categories[int(x)] for x in d_mine["labels"]],
            "minimal_labels": [categories[int(x)] for x in d_min["labels"]],
            "seconds": round(time.perf_counter() - t0, 2),
        }
        rows.append(row)
        print(
            f"[{i}/{len(scenes)}] {stem}: "
            f"phone={row['n_phone']} mine={row['n_mine']} min={row['n_minimal']}  "
            f"agree mine={a_mine:.2f} min={a_min:.2f}  ({row['seconds']}s)",
            flush=True,
        )

    def mean_std(vals):
        a = np.asarray([v for v in vals if v is not None], dtype=float)
        if a.size == 0:
            return [0.0, 0.0]
        if a.size == 1:
            return [round(float(a[0]), 4), 0.0]
        return [round(float(a.mean()), 4), round(float(a.std(ddof=1)), 4)]

    summary = {
        "detector_model": "torchvision fasterrcnn_resnet50_fpn (DEFAULT weights)",
        "detector_confidence_threshold": CONF_THRESH,
        "iou_threshold": IOU_THRESH,
        "isp_long_side_px": ISP_LONG_SIDE,
        "n_detector_scenes": len(scenes),
        "detections_phone_isp": totals["phone"]["n"],
        "detections_my_isp": totals["mine"]["n"],
        "detections_raw_minimal": totals["minimal"]["n"],
        "detector_mean_confidence_phone_isp": mean_std(totals["phone"]["scores"]),
        "detector_mean_confidence_my_isp": mean_std(totals["mine"]["scores"]),
        "detector_mean_confidence_raw_minimal": mean_std(totals["minimal"]["scores"]),
        "detector_agreement_my_isp_vs_phone": mean_std(agree_mine),
        "detector_agreement_raw_minimal_vs_phone": mean_std(agree_min),
        "detector_agreement_definition": (
            f"fraction of phone-JPEG detections matched at IoU>={IOU_THRESH} and same COCO class"
        ),
        "per_scene": rows,
    }
    DETAIL.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    for key in (
        "detector_model",
        "detector_confidence_threshold",
        "n_detector_scenes",
        "detections_phone_isp",
        "detections_my_isp",
        "detections_raw_minimal",
        "detector_mean_confidence_phone_isp",
        "detector_mean_confidence_my_isp",
        "detector_mean_confidence_raw_minimal",
        "detector_agreement_my_isp_vs_phone",
        "detector_agreement_raw_minimal_vs_phone",
        "detector_agreement_definition",
    ):
        payload[key] = summary[key]
    RESULTS.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {DETAIL}", flush=True)
    print(f"updated {RESULTS}", flush=True)
    print(
        f"totals phone/mine/min = "
        f"{summary['detections_phone_isp']}/"
        f"{summary['detections_my_isp']}/"
        f"{summary['detections_raw_minimal']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
