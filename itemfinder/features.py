"""Keypoint sets and ratio-test matching shared by the ORB and XFeat backends."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

# Minimum reference-space separation (pixels) for the second-best match in Lowe's ratio test,
# so multi-octave / synthetic-view descriptors of the same corner don't cancel each other out.
_DISTINCT_RADIUS_SQ = 36.0


@dataclass
class Features:
    points: np.ndarray  # (N, 2) float32 keypoint coordinates
    sizes: np.ndarray  # (N,) float32 keypoint scale; only ratios between matched keypoints matter
    angles: np.ndarray  # (N,) float32 keypoint orientation in degrees
    descriptors: np.ndarray  # (N, D): uint8 binary (ORB) or float32 (XFeat)
    _query_bins: dict[float, list[tuple[np.ndarray, np.ndarray]]] = field(default_factory=dict, repr=False, compare=False)
    _train_bins: dict[float, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = field(
        default_factory=dict, repr=False, compare=False
    )
    def __len__(self) -> int:
        return len(self.points)

    @staticmethod
    def empty(dim: int = 32, dtype: type = np.uint8) -> Features:
        return Features(np.empty((0, 2), np.float32), np.empty(0, np.float32), np.empty(0, np.float32), np.empty((0, dim), dtype))

    @staticmethod
    def concat(parts: list[Features]) -> Features:
        nonempty = [p for p in parts if len(p)]
        if not nonempty:
            return parts[0] if parts else Features.empty()
        return Features(
            np.concatenate([p.points for p in nonempty]),
            np.concatenate([p.sizes for p in nonempty]),
            np.concatenate([p.angles for p in nonempty]),
            np.concatenate([p.descriptors for p in nonempty]),
        )

    def subset(self, keep: np.ndarray) -> Features:
        return Features(self.points[keep], self.sizes[keep], self.angles[keep], self.descriptors[keep])

    def _cell_keys(self, cell_px: float, scale_step: float, bin_deg: float) -> np.ndarray:
        n_ab = max(1, round(360.0 / bin_deg))
        sb = np.round(np.log(np.maximum(self.sizes, 1e-3)) / math.log(scale_step)).astype(np.int64)
        ab = (self.angles // bin_deg).astype(np.int64) % n_ab
        xb = np.floor(self.points[:, 0] / cell_px).astype(np.int64)
        yb = np.floor(self.points[:, 1] / cell_px).astype(np.int64)
        return ((xb + 16384) << 42) | ((yb + 16384) << 24) | (((sb + 64) & 0xFF) << 12) | (ab & 0xFFF)

    def deduplicate(self, cell_px: float = 3.0, scale_step: float = 1.44, bin_deg: float = 30.0) -> Features:
        """Keep at most one descriptor per (x, y, scale, orientation) cell, preserving order."""
        if len(self) <= 1:
            return self
        _, first = np.unique(self._cell_keys(cell_px, scale_step, bin_deg), return_index=True)
        first.sort()
        return self.subset(first)

    def extend_novel(
        self, extra: Features, cell_px: float = 4.2, scale_step: float = 1.44, bin_deg: float = 30.0
    ) -> Features:
        """Append descriptors from `extra` whose (x, y, scale, angle) cell is unoccupied in `self`."""
        if len(extra) == 0:
            return self
        dedup_extra = extra.deduplicate(cell_px, scale_step, bin_deg)
        if len(self) == 0:
            return dedup_extra
        base_keys = self._cell_keys(cell_px, scale_step, bin_deg)
        cand_keys = dedup_extra._cell_keys(cell_px, scale_step, bin_deg)
        keep = ~np.isin(cand_keys, base_keys)
        return Features.concat([self, dedup_extra.subset(keep)])

    def query_bins(self, bin_deg: float) -> list[tuple[np.ndarray, np.ndarray]]:
        cached = self._query_bins.get(bin_deg)
        if cached is None:
            n_bins = math.ceil(360 / bin_deg)
            q_bin = (self.angles // bin_deg).astype(np.int64) % n_bins
            cached = []
            for b in range(n_bins):
                sel = np.flatnonzero(q_bin == b).astype(np.int32)
                cached.append((sel, self.descriptors[sel]))
            self._query_bins[bin_deg] = cached
        return cached

    def train_bins(self, bin_deg: float) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        cached = self._train_bins.get(bin_deg)
        if cached is None:
            n_bins = math.ceil(360 / bin_deg)
            t_bin = (self.angles // bin_deg).astype(np.int64) % n_bins
            cached = []
            for b in range(n_bins):
                sel = np.flatnonzero((t_bin == b) | (t_bin == (b - 1) % n_bins) | (t_bin == (b + 1) % n_bins)).astype(
                    np.int32
                )
                cached.append((sel, self.descriptors[sel], self.points[sel]))
            self._train_bins[bin_deg] = cached
        return cached


