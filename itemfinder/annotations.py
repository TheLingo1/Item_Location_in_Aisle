"""Ground-truth product boxes for evaluation.

One JSON file per video, `benchmark/annotations/<video stem>.json`:

    {"products": {"<slug>": {"<frame>": [[x1, y1, x2, y2], ...], ...}}}

Frames listed are keyframes; an empty list means "checked, not visible". Frames
between two keyframes with the same number of boxes are linearly interpolated
(boxes paired in listed order); other frames are unlabeled and not scored.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ANNOTATIONS_DIR = Path("benchmark/annotations")

Box = tuple[float, float, float, float]


def annotation_path(video: str | Path) -> Path:
    return ANNOTATIONS_DIR / f"{Path(video).stem}.json"


def load_keyframes(video: str | Path) -> dict[str, dict[int, list[Box]]]:
    path = annotation_path(video)
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text())["products"]
    return {slug: {int(k): [tuple(b) for b in boxes] for k, boxes in frames.items()} for slug, frames in raw.items()}


def save_keyframes(video: str | Path, keyframes: dict[str, dict[int, list[Box]]]) -> Path:
    path = annotation_path(video)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "products": {
            slug: {str(k): [[round(v) for v in b] for b in frames[k]] for k in sorted(frames)}
            for slug, frames in sorted(keyframes.items())
            if frames
        }
    }
    path.write_text(json.dumps(data, indent=1) + "\n")
    return path


def boxes_at(keyframes: dict[int, list[Box]], frame: int) -> list[Box] | None:
    """Ground-truth boxes at `frame`, or None if the frame is unlabeled."""
    if frame in keyframes:
        return keyframes[frame]
    before = [k for k in keyframes if k < frame]
    after = [k for k in keyframes if k > frame]
    if not before or not after:
        return None
    k0, k1 = max(before), min(after)
    b0, b1 = keyframes[k0], keyframes[k1]
    if len(b0) != len(b1):
        return None
    t = (frame - k0) / (k1 - k0)
    return [tuple((1 - t) * np.asarray(a) + t * np.asarray(b)) for a, b in zip(b0, b1)]


def contains(box: Box, point: tuple[float, float]) -> bool:
    x1, y1, x2, y2 = box
    return x1 <= point[0] <= x2 and y1 <= point[1] <= y2


def center_error(box: Box, point: tuple[float, float]) -> float:
    """Distance from `point` to the box centre, in units of the box diagonal."""
    x1, y1, x2, y2 = box
    return float(np.hypot(point[0] - (x1 + x2) / 2, point[1] - (y1 + y2) / 2) / np.hypot(x2 - x1, y2 - y1))
