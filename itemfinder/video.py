"""Video input/output. A source is a file path or a camera index ("0") for live capture."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np


def open_capture(source: str) -> cv2.VideoCapture:
    if source.isdigit():
        cap = cv2.VideoCapture(int(source))
    else:
        if not Path(source).is_file():
            raise FileNotFoundError(f"video not found: {source}")
        # Phone videos carry a rotation tag; FFmpeg backend applies it (on by default, made explicit).
        cap = cv2.VideoCapture(source)
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video source: {source}")
    return cap


def iter_frames(cap: cv2.VideoCapture, step: int = 1) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame_index, frame) for every `step`-th frame."""
    index = 0
    while True:
        if index % step == 0:
            ok, frame = cap.read()
            if not ok:
                return
            yield index, frame
        elif not cap.grab():
            return
        index += 1


def capture_fps(cap: cv2.VideoCapture, default: float = 30.0) -> float:
    fps = cap.get(cv2.CAP_PROP_FPS)
    return fps if fps and fps > 0 else default


def open_writer(path: str | Path, fps: float, frame_size: tuple[int, int]) -> cv2.VideoWriter:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, frame_size)
    if not writer.isOpened():
        raise RuntimeError(f"cannot open video writer: {path}")
    return writer
