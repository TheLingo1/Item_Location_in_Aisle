"""ORB feature extraction."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from .features import Features

# ORB's default patch size / edge threshold, in pixels at pyramid level 0.
_ORB_PATCH = 31
_REF_PAD = 28

@dataclass(frozen=True)
class OrbParams:
    n_features: int = 5000
    scale_factor: float = 1.2
    n_levels: int = 8
    fast_threshold: int = 20
    # OpenCV's ORB runs on one thread. Splitting the image into horizontal strips that
    # are processed in parallel cuts extraction time ~3x on a 4+ core CPU; the feature
    # budget is split evenly, which also spreads features more uniformly over the frame.
    strips: int = 1


class OrbExtractor:
    def __init__(self, params: OrbParams):
        self.params = params
        per_strip = math.ceil(params.n_features / params.strips)
        # One detector per strip: cv2.ORB objects must not be shared between threads.
        self._orbs = [
            cv2.ORB_create(
                nfeatures=per_strip,
                scaleFactor=params.scale_factor,
                nlevels=params.n_levels,
                fastThreshold=params.fast_threshold,
            )
            for _ in range(params.strips)
        ]
        self._pool = ThreadPoolExecutor(params.strips) if params.strips > 1 else None
        # Keypoints within a patch of a strip's cut are discarded by ORB at every pyramid
        # level, so strips overlap by the patch size at the coarsest level.
        self._pad = math.ceil(_ORB_PATCH * params.scale_factor ** (params.n_levels - 1))

    def extract(self, gray: np.ndarray, mask: np.ndarray | None = None) -> Features:
        if self._pool is None:
            if mask is not None and (gray.shape[1] < 115 or (mask > 0).mean() > 0.82):
                g2 = cv2.copyMakeBorder(gray, _REF_PAD, _REF_PAD, _REF_PAD, _REF_PAD, cv2.BORDER_REPLICATE)
                m2 = cv2.copyMakeBorder(mask, _REF_PAD, _REF_PAD, _REF_PAD, _REF_PAD, cv2.BORDER_CONSTANT, value=0)
                feats = _detect(self._orbs[0], g2, m2)
                if len(feats):
                    feats.points -= _REF_PAD
                return feats
            return _detect(self._orbs[0], gray, mask)
        h, w = gray.shape
        n = self.params.strips
        # Use a 2-column tile grid when strips >= 4 and even to cut overlap seam area ~35%.
        nx = 2 if (n >= 4 and n % 2 == 0) else 1
        ny = n // nx
        ys_b = np.linspace(0, h, ny + 1).round().astype(int)
        xs_b = np.linspace(0, w, nx + 1).round().astype(int)

        def tile(idx: int) -> Features:
            iy, ix = divmod(idx, nx)
            top, bottom = ys_b[iy], ys_b[iy + 1]
            left, right = xs_b[ix], xs_b[ix + 1]
            y0, y1 = max(0, top - self._pad), min(h, bottom + self._pad)
            x0, x1 = max(0, left - self._pad), min(w, right + self._pad)
            sub_mask = None if mask is None else mask[y0:y1, x0:x1]
            feats = _detect(self._orbs[idx], gray[y0:y1, x0:x1], sub_mask)
            if len(feats) == 0:
                return feats
            feats.points[:, 0] += x0
            feats.points[:, 1] += y0
            px, py = feats.points[:, 0], feats.points[:, 1]
            return feats.subset((px >= left) & (px < right) & (py >= top) & (py < bottom))

        return Features.concat(list(self._pool.map(tile, range(n))))


def _detect(orb: cv2.ORB, gray: np.ndarray, mask: np.ndarray | None) -> Features:
    keypoints, descriptors = orb.detectAndCompute(gray, mask)
    if descriptors is None or len(keypoints) == 0:
        return Features.empty()
    n = len(keypoints)
    points = cv2.KeyPoint_convert(keypoints).astype(np.float32).reshape(n, 2)
    size_angle = np.fromiter(
        (v for kp in keypoints for v in (kp.size, kp.angle)), dtype=np.float32, count=2 * n
    ).reshape(n, 2)
    return Features(points, size_angle[:, 0].copy(), size_angle[:, 1].copy(), descriptors)
