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


class RatioMatcher:
    """Brute-force 2-NN matcher with Lowe's ratio test.

    Match frame descriptors (query) against reference descriptors (train), not the
    other way round: a shelf shows many identical facings of the same product, so a
    reference feature's two nearest neighbours in the frame are often equally good
    and the ratio test would reject exactly the matches we want.

    With `bin_deg` set, a frame keypoint is only compared with reference keypoints of
    similar orientation (within one angle bin of it). Matches rotated beyond that are
    discarded downstream anyway, and the search shrinks to ~3 of 360/bin_deg bins:
    4x less work at 30 degrees. The ratio test then compares against the second-best
    reference feature of similar orientation.
    """

    def __init__(self, norm: int, ratio: float, max_distance: float, bin_deg: float | None = None):
        self.norm = norm
        self.ratio = ratio
        self.max_distance = max_distance
        self.bin_deg = bin_deg if bin_deg and bin_deg < 120 else None

    def match(self, query: Features, train: Features) -> tuple[np.ndarray, np.ndarray]:
        """Return (query_indices, train_indices) of matches that pass the spatially-distinct ratio test."""
        empty = np.empty(0, np.int32)
        if len(query) == 0 or len(train) < 2:
            return empty, empty
        if self.bin_deg is None:
            q, t = self._match(query.descriptors, train.descriptors, train.points)
            return q.astype(np.int32), t.astype(np.int32)
        q_bins = query.query_bins(self.bin_deg)
        t_bins = train.train_bins(self.bin_deg)
        q_out, t_out = [], []
        for (q_sel, q_desc), (t_sel, t_desc, t_pts) in zip(q_bins, t_bins):
            if len(q_sel) == 0 or len(t_sel) < 2:
                continue
            qi, ti = self._match(q_desc, t_desc, t_pts)
            if len(qi):
                q_out.append(q_sel[qi])
                t_out.append(t_sel[ti])
        if not q_out:
            return empty, empty
        return np.concatenate(q_out).astype(np.int32), np.concatenate(t_out).astype(np.int32)

    def _match(self, query: np.ndarray, train: np.ndarray, train_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dtype = cv2.CV_32S if self.norm == cv2.NORM_HAMMING else cv2.CV_32F
        k_nn = min(4, len(train))
        dist, nn = cv2.batchDistance(query, train, dtype, normType=self.norm, K=k_nn)
        if k_nn == 2:
            sec = dist[:, 1]
        else:
            p0 = train_pts[nn[:, 0]]
            sec = dist[:, -1].astype(np.float32)
            found = np.zeros(len(query), bool)
            for k in range(1, k_nn):
                far = ((train_pts[nn[:, k]] - p0) ** 2).sum(axis=1) > _DISTINCT_RADIUS_SQ
                take = (~found) & far
                sec[take] = dist[take, k]
                found |= far
        ok = (dist[:, 0] <= self.max_distance) & (dist[:, 0] < self.ratio * sec)
        q_idx = np.flatnonzero(ok)
        return q_idx, nn[q_idx, 0]
