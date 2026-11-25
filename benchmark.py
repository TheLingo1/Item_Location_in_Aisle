"""Run every manifest product against every test video.

Without annotations: a product should be detected in the videos the manifest lists
for it (hit rate = frames with any detection) and nowhere else (FP rate).

With annotations (annotate.py -> benchmark/annotations/<video>.json), labeled frames
are also scored for localization: a detection is correct when its centre falls
inside a ground-truth box of that product. Videos not listed for a product count
as fully labeled with the product absent.

Frame features are extracted once per frame and shared by all products.

  python benchmark.py --step 2 --save-best benchmark/out
  python benchmark.py --set reference_max_side=360 geometry.min_inliers=10
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from itemfinder import Detection, FinderConfig, ItemFinder
from itemfinder.annotations import Box, boxes_at, center_error, contains, load_keyframes
from itemfinder.draw import draw_detections
from itemfinder.tracker import SearchSession, TrackerParams
from itemfinder.video import iter_frames, open_capture

PRODUCTS_DIR = Path("products")
VIDEO_SUFFIXES = {".mov", ".mp4", ".m4v", ".avi"}


@dataclass
class Tally:
    frames: int = 0
    hits: int = 0  # frames with any detection
    inliers: list[int] = field(default_factory=list)
    best: tuple[int, int, list[Detection]] | None = None  # (inliers, frame index, detections)
    best_frame: np.ndarray | None = None
    # Scored on labeled frames only.
    labeled: int = 0
    visible: int = 0  # labeled frames showing the product
    top_correct: int = 0  # ... where the strongest detection is on it
    detections: int = 0
    correct: int = 0
    center_errors: list[float] = field(default_factory=list)

    def add(self, index: int, dets: list[Detection], frame: np.ndarray, keep_frame: bool, gt: list[Box] | None) -> None:
        self.frames += 1
        if dets:
            self.hits += 1
            self.inliers.append(dets[0].inliers)
            if self.best is None or dets[0].inliers > self.best[0]:
                self.best = (dets[0].inliers, index, dets)
                if keep_frame:
                    self.best_frame = frame.copy()
        if gt is None:
            return
        self.labeled += 1
        self.visible += bool(gt)
        self.detections += len(dets)
        for rank, det in enumerate(dets):
            hit = [b for b in gt if contains(b, det.center)]
            if hit:
                self.correct += 1
                if rank == 0:
                    self.top_correct += 1
                    self.center_errors.append(min(center_error(b, det.center) for b in hit))

    def summary(self) -> dict:
        return {
            "frames": self.frames,
            "hits": self.hits,
            "mean_inliers": float(np.mean(self.inliers)) if self.inliers else 0.0,
            "best_frame": self.best[1] if self.best else None,
            "best_center": [round(v) for v in self.best[2][0].center] if self.best else None,
            "labeled": self.labeled,
            "visible": self.visible,
            "top_correct": self.top_correct,
            "detections": self.detections,
            "correct": self.correct,
        }


def apply_overrides(config: FinderConfig, assignments: list[str]) -> FinderConfig:
    """Apply `dotted.field=value` overrides to the nested frozen config dataclasses."""
    for assignment in assignments:
        path, _, raw = assignment.partition("=")
        if not raw:
            raise SystemExit(f"--set expects field=value, got {assignment!r}")
        config = _set(config, path.split("."), raw)
    return config


def _set(obj, path: list[str], raw: str):
    names = {f.name for f in dataclasses.fields(obj)}
    if path[0] not in names:
        raise SystemExit(f"unknown config field {path[0]!r}; choose from {sorted(names)}")
    current = getattr(obj, path[0])
    if len(path) > 1:
        value = _set(current, path[1:], raw)
    elif isinstance(current, bool):
        value = raw.lower() in ("1", "true", "yes", "on")
    else:
        value = type(current)(raw)
    return dataclasses.replace(obj, **{path[0]: value})


def _rate(num: int, den: int) -> str:
    return f"{num / den:.0%}" if den else "-"


