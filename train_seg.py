"""Build an individual-product segmentation dataset from aisle videos and train YOLO-Nano-Seg.

Workflow:
  1. `build`: samples sharp frames from shelf videos, detects individual retail packages
     with open-vocabulary YOLO-World, refines pixel-accurate silhouettes with MobileSAM,
     and writes a train/val/test YOLO instance-segmentation dataset (`0: product`).
  2. `train`: fine-tunes `yolo11n-seg` on the dataset, evaluates on the held-out `test`
     split, and exports `models/product_seg.pt` and `models/product_seg.onnx`.
  3. `all`: runs `build` followed by `train`.

Examples:
  .venv/bin/python train_seg.py all
  .venv/bin/python train_seg.py build --videos test_videos/*.MOV --frames-per-video 16
  .venv/bin/python train_seg.py train --data seg_dataset/dataset.yaml --epochs 25
"""

from __future__ import annotations

import argparse
import glob
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

from itemfinder.models import MODELS_DIR
from itemfinder.video import open_capture

FOUNDATION_DIR = MODELS_DIR / "foundation"
DEFAULT_DATASET = Path("seg_dataset")
DEFAULT_PT = MODELS_DIR / "product_seg.pt"
DEFAULT_ONNX = MODELS_DIR / "product_seg.onnx"

# Concrete retail packaging nouns avoid open-vocabulary CLIP ambiguity (e.g. bare "can").
RETAIL_PROMPTS = [
    "tin can",
    "soup can",
    "cardboard box",
    "cracker box",
    "snack box",
    "bottle",
    "spice jar",
    "plastic jug",
    "carton",
    "plastic bucket",
    "noodle bowl",
    "food pouch",
]


def _sharpness(frame_bgr: np.ndarray) -> float:
    h, w = frame_bgr.shape[:2]
    s = 480.0 / max(h, w)
    small = cv2.resize(frame_bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def sample_sharp_frames(video_path: Path, count: int, window: int = 4) -> list[tuple[int, np.ndarray]]:
    """Sample `count` evenly spaced windows across `video_path`, keeping the sharpest frame in each."""
    cap = open_capture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []
    n = min(count, total)
    anchors = np.linspace(0, max(0, total - 1), n, dtype=int)
    picked: list[tuple[int, np.ndarray]] = []
    seen: set[int] = set()
    for anchor in anchors:
        lo = max(0, int(anchor) - window // 2)
        hi = min(total - 1, lo + window)
        cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
        best_idx = -1
        best_score = -1.0
        best_frame: np.ndarray | None = None
        for idx in range(lo, hi + 1):
            ok, frame = cap.read()
            if not ok:
                break
            if idx in seen:
                continue
            sc = _sharpness(frame)
            if sc > best_score:
                best_score, best_idx, best_frame = sc, idx, frame
        if best_frame is not None and best_idx not in seen:
            seen.add(best_idx)
            picked.append((best_idx, best_frame))
    cap.release()
    return picked


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / max(ua, 1e-6))


def _filter_product_boxes(boxes: np.ndarray, h: int, w: int) -> np.ndarray:
    """Keep single-product boxes; drop price tags, shelf strips, and multi-product union boxes."""
    if len(boxes) == 0:
        return boxes
    bw = boxes[:, 2] - boxes[:, 0]
    bh = boxes[:, 3] - boxes[:, 1]
    areas = bw * bh
    frame_area = float(h * w)
    keep = (
        (areas >= 0.0008 * frame_area)
        & (areas <= 0.30 * frame_area)
        & (bw / np.maximum(bh, 1.0) < 3.2)
        & (bh / np.maximum(bw, 1.0) < 5.0)
    )
    boxes = boxes[keep]
    if len(boxes) <= 1:
        return boxes

    # Drop composite boxes that enclose >= 2 distinct smaller product boxes.
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order = np.argsort(areas)
    boxes = boxes[order]
    areas = areas[order]
    single = np.ones(len(boxes), dtype=bool)
    for i in range(len(boxes)):
        bi, ai = boxes[i], areas[i]
        inside: list[np.ndarray] = []
        for j in range(i):
            if not single[j] or areas[j] > 0.68 * ai:
                continue
            bj = boxes[j]
            ix1, iy1 = max(bi[0], bj[0]), max(bi[1], bj[1])
            ix2, iy2 = min(bi[2], bj[2]), min(bi[3], bj[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter / max(areas[j], 1e-6) >= 0.80:
                if all(_box_iou(bj, prev) < 0.25 for prev in inside):
                    inside.append(bj)
                    if len(inside) >= 2:
                        single[i] = False
                        break
    return boxes[single]


def _clean_instance_masks(masks: np.ndarray, h: int, w: int) -> list[np.ndarray]:
    """Clean, filter, and deduplicate binary `(H, W)` product masks."""
    frame_area = float(h * w)
    cleaned: list[tuple[int, np.ndarray]] = []
    for raw in masks:
        m = (raw > 0.5).astype(np.uint8)
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        area = int(m.sum())
        if area < max(160, int(0.0007 * frame_area)) or area > int(0.30 * frame_area):
            continue
        # Keep largest connected component so stray speckles don't corrupt polygon contours.
        n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n_comp <= 1:
            continue
        best_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        comp_area = int(stats[best_lbl, cv2.CC_STAT_AREA])
        bw = stats[best_lbl, cv2.CC_STAT_WIDTH]
        bh = stats[best_lbl, cv2.CC_STAT_HEIGHT]
        if comp_area < max(160, int(0.0007 * frame_area)):
            continue
        if comp_area / max(1, bw * bh) < 0.36:
            continue
        cleaned.append((comp_area, labels == best_lbl))

    # Smaller / tighter masks claim pixels first so union leaks don't swallow neighbours.
    cleaned.sort(key=lambda item: item[0])
    claimed = np.zeros((h, w), dtype=bool)
    kept: list[np.ndarray] = []
    for orig_area, m_bool in cleaned:
        unclaimed = m_bool & ~claimed
        rem_area = int(unclaimed.sum())
        if rem_area < 0.60 * orig_area:
            continue
        claimed |= unclaimed
        kept.append(unclaimed)
    return kept


def _mask_to_yolo_line(mask_bool: np.ndarray) -> str | None:
    h, w = mask_bool.shape
    cnts, _ = cv2.findContours(mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 120:
        return None
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.0025 * peri, True).reshape(-1, 2)
    if len(approx) < 3:
        approx = c.reshape(-1, 2)
    if len(approx) < 3:
        return None
    xs = np.clip(approx[:, 0] / w, 0.0, 1.0)
    ys = np.clip(approx[:, 1] / h, 0.0, 1.0)
    coords = " ".join(f"{x:.5f} {y:.5f}" for x, y in zip(xs, ys))
    return f"0 {coords}"


def _write_sample(img_dir: Path, lbl_dir: Path, stem: str, image: np.ndarray, masks: list[np.ndarray]) -> int:
    lines = [ln for m in masks if (ln := _mask_to_yolo_line(m)) is not None]
    if not lines:
        return 0
    cv2.imwrite(str(img_dir / f"{stem}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n")
    return len(lines)


