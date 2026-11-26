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


