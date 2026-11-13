"""XFeat (Potje et al., CVPR 2024) features, via OpenCV's built-in DNN wrapper.

XFeat is a small CNN built for real-time matching on CPUs and mobile devices. It
differs from ORB in ways the pipeline has to absorb:

- The ONNX graph takes exactly 640x640 input, so frames are covered with
  overlapping 640x640 tiles at native (or chosen) resolution; squeezing a whole
  1080x1920 frame into one input would shrink products 3x.
- Keypoints carry no scale and no orientation. Scale comes from matching against a
  pyramid of pre-rendered reference sizes: each level's keypoints get a `size` equal
  to 1/level_scale so geometry's vote (frame size / reference size) recovers the
  product's scale. All angles are 0: upright only.
- Descriptors are 64-d float, L2-normalised, matched with L2 distance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .features import Features
from .models import XFEAT, ensure

_INPUT = 640  # fixed network input size


@dataclass(frozen=True)
class XFeatParams:
    max_keypoints: int = 4096  # per 640x640 tile
    score_threshold: float = 0.0
    tile_overlap: int = 64  # minimum overlap between neighbouring tiles, pixels


class XFeatExtractor:
    def __init__(self, params: XFeatParams = XFeatParams()):
        self.params = params
        self._net = cv2.XFeat_create(
            str(ensure(XFEAT)), params.max_keypoints, params.score_threshold, (_INPUT, _INPUT)
        )

    def extract(self, image_bgr: np.ndarray, mask: np.ndarray | None = None) -> Features:
        """Features over the whole image, tiled; each point is kept from one tile only."""
        h, w = image_bgr.shape[:2]
        if h < _INPUT or w < _INPUT:
            canvas = np.full((max(h, _INPUT), max(w, _INPUT), 3), 255, np.uint8)
            canvas[:h, :w] = image_bgr
            feats = self._tile(canvas, 0, 0)
            keep = (feats.points[:, 0] < w) & (feats.points[:, 1] < h)
            return _masked(feats.subset(keep), mask)
        xs, ys = _starts(w, self.params.tile_overlap), _starts(h, self.params.tile_overlap)
        parts = []
        for i, y in enumerate(ys):
            for j, x in enumerate(xs):
                feats = self._tile(image_bgr[y : y + _INPUT, x : x + _INPUT], x, y)
                # Own the region up to the midpoint of each overlap, so overlaps aren't counted twice.
                x0 = 0 if j == 0 else (x + xs[j - 1] + _INPUT) / 2
                x1 = w if j == len(xs) - 1 else (xs[j + 1] + x + _INPUT) / 2
                y0 = 0 if i == 0 else (y + ys[i - 1] + _INPUT) / 2
                y1 = h if i == len(ys) - 1 else (ys[i + 1] + y + _INPUT) / 2
                p = feats.points
                parts.append(feats.subset((p[:, 0] >= x0) & (p[:, 0] < x1) & (p[:, 1] >= y0) & (p[:, 1] < y1)))
        return _masked(Features.concat(parts), mask)

    def _tile(self, tile: np.ndarray, x: int, y: int) -> Features:
        keypoints, descriptors = self._net.detectAndCompute(np.ascontiguousarray(tile), None)
        if descriptors is None or len(keypoints) == 0:
            return Features.empty(64, np.float32)
        points = cv2.KeyPoint_convert(keypoints).astype(np.float32).reshape(-1, 2) + np.float32([x, y])
        n = len(points)
        return Features(points, np.ones(n, np.float32), np.zeros(n, np.float32), descriptors.astype(np.float32))


def reference_pyramid(
    extractor: XFeatExtractor, image_bgr: np.ndarray, mask: np.ndarray, sizes: tuple[int, ...]
) -> Features:
    """XFeat features of a reference rendered at several sizes, in the reference's own coordinates.

    `image_bgr`/`mask` are the reference at its canonical size; each level is resized
    so its longest side is one of `sizes`. Points are mapped back to canonical
    coordinates and `sizes` set to canonical/level scale, so a frame keypoint (size 1)
    matched to a level-s keypoint votes for a product scale of s.
    """
    h, w = mask.shape
    parts = []
    for side in sizes:
        s = side / max(h, w)
        dsize = (max(8, round(w * s)), max(8, round(h * s)))
        img = cv2.resize(image_bgr, dsize, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        m = cv2.resize(mask, dsize, interpolation=cv2.INTER_NEAREST)
        feats = extractor.extract(img, m)
        feats.points /= s
        feats.sizes[:] = 1.0 / s
        parts.append(feats)
    return Features.concat(parts)


def _starts(length: int, overlap: int) -> list[int]:
    if length <= _INPUT:
        return [0]
    n = math.ceil((length - overlap) / (_INPUT - overlap))
    return [round(v) for v in np.linspace(0, length - _INPUT, n)]


def _masked(feats: Features, mask: np.ndarray | None) -> Features:
    if mask is None or len(feats) == 0:
        return feats
    xy = feats.points.astype(int)
    xy[:, 0] = xy[:, 0].clip(0, mask.shape[1] - 1)
    xy[:, 1] = xy[:, 1].clip(0, mask.shape[0] - 1)
    return feats.subset(mask[xy[:, 1], xy[:, 0]] > 0)
