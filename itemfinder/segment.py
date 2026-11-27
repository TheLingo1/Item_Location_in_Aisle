"""YOLO-Nano product instance segmentation and detection-to-mask association.

Segments individual products on a shelf using an exported `yolo11n-seg` ONNX model
(`models/product_seg.onnx`, accelerated via CoreML / ONNX Runtime when available) and
matches each geometric `Detection` to its segmented product silhouette.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .geometry import Detection
from .models import MODELS_DIR

DEFAULT_SEG_MODEL = MODELS_DIR / "product_seg.onnx"


@dataclass(frozen=True)
class SegmentParams:
    conf_threshold: float = 0.22
    iou_threshold: float = 0.50
    # When detections are compact and fit inside a local shelf neighbourhood, crop around
    # them at native 1080p resolution so small jars/cans get ~3x finer mask prototypes.
    zoom_below_px: float = 340.0
    zoom_window: int = 704
    fallback_to_quad: bool = True


@dataclass
class SegmentedProduct:
    box: np.ndarray  # (4,) float32: x1, y1, x2, y2 in frame coordinates
    score: float
    mask: np.ndarray  # (mh, mw) uint8 (0 or 255) inside `(origin[0]..origin[0]+mw, origin[1]..origin[1]+mh)`
    origin: tuple[int, int]  # (x0, y0) in frame pixels

    @property
    def area(self) -> int:
        return int(np.count_nonzero(self.mask))

    def contains(self, x: float, y: float) -> bool:
        x0, y0 = self.origin
        mh, mw = self.mask.shape
        ix, iy = int(round(x)) - x0, int(round(y)) - y0
        return 0 <= ix < mw and 0 <= iy < mh and self.mask[iy, ix] > 0


class ProductSegmenter:
    """Runs `yolo11n-seg` ONNX to segment individual shelf products and attach masks to detections."""

    def __init__(self, model_path: str | Path = DEFAULT_SEG_MODEL, params: SegmentParams = SegmentParams()):
        import onnxruntime as ort

        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Segmentation model not found at {self.model_path}. "
                "Run `.venv/bin/python train_seg.py all` to build the dataset and train it."
            )
        self.params = params
        opts = ort.SessionOptions()
        opts.log_severity_level = 3  # suppress CoreML partition info chatter
        avail = ort.get_available_providers()
        providers = [p for p in ("CoreMLExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        self._session = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=providers or None)
        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        shape = inp.shape
        self.imgsz = int(shape[2]) if isinstance(shape[2], int) else 640
        # Reusable letterbox canvas avoids allocating a 640x640x3 buffer every call.
        self._canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        self.last_segments: list[SegmentedProduct] = []

    def segment_frame(self, frame_bgr: np.ndarray) -> list[SegmentedProduct]:
        """Segment all visible individual shelf products across the entire frame."""
        h, w = frame_bgr.shape[:2]
        boxes, scores, coeffs, protos, r, pad_x, pad_y = self._infer_raw(frame_bgr)
        segs = [
            seg
            for i in range(len(boxes))
            if (seg := self._decode_one(boxes[i], float(scores[i]), coeffs[i], protos, r, pad_x, pad_y, (0, 0), (w, h)))
            is not None
        ]
        self.last_segments = segs
        return segs

