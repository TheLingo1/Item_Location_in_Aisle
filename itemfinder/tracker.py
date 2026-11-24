"""Detect-then-track: carry ORB detections across frames with Lucas-Kanade optical flow.

Full ORB detection is expensive (dense features, brute-force matching) and fails on
motion-blurred frames. Once a product is found, following its pixels with pyramidal
LK flow is cheap and survives blur much better, so detection only needs to run every
few frames to confirm tracks, correct drift and pick up new instances.
"""

from __future__ import annotations

import dataclasses
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from .detector import FrameFeatures, ItemFinder, Product
from .geometry import Detection, plausible_quad, quad_iou
from .segment import ProductSegmenter, SegmentedProduct, warp_detection
_LK = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


@dataclass(frozen=True)
class TrackerParams:
    scale: float = 0.5  # optical flow runs on a frame downscaled by this factor
    max_points: int = 150
    min_points: int = 12
    fb_error: float = 1.0  # max forward-backward flow disagreement, tracking-resolution pixels
    redetect_every: int = 5  # run full detection every N frames while something is tracked
    max_age: int = 30  # drop a track that detection hasn't re-confirmed for this many frames


@dataclass
class _Track:
    det: Detection  # original-frame coordinates
    points: np.ndarray  # (N, 1, 2) float32, tracking-resolution coordinates
    age: int = 0  # frames since detection last confirmed it


class SearchSession:
    """Search one product through consecutive frames of a video or camera stream."""

    def __init__(
        self,
        finder: ItemFinder,
        product: Product,
        params: TrackerParams = TrackerParams(),
        segmenter: ProductSegmenter | None = None,
        decode_all_segments: bool = False,
    ):
        self.finder = finder
        self.product = product
        self.params = params
        self.segmenter = segmenter
        self.decode_all_segments = decode_all_segments
        self.last_segments: list[SegmentedProduct] = []
        self._tracks: list[_Track] = []
        self._prev: np.ndarray | None = None
        self._frame = -1
    def needs_detection(self) -> bool:
        """Whether the next process() call will run ORB detection (and so needs features)."""
        nxt = self._frame + 1
        if not self._tracks:
            return nxt % min(3, self.params.redetect_every) == 0
        return nxt % self.params.redetect_every == 0

    def process(self, frame_bgr: np.ndarray, features: FrameFeatures | None = None) -> list[Detection]:
        """Advance one frame. Pass precomputed features to share them between products."""
        p = self.params
        detect = self.needs_detection()
        self._frame += 1
        if not self._tracks and not detect:
            return []
        h, w = frame_bgr.shape[:2]
        gray = self._small_gray(frame_bgr)
        had_tracks = bool(self._tracks)
        if self._prev is not None and had_tracks:
            self._tracks = [t for t in self._tracks if self._follow(t, gray, (w, h))]
        detect = detect or (had_tracks and not self._tracks)
        if detect:
            detections = self.finder.find(self.product, features if features is not None else self.finder.prepare(frame_bgr))
            if self.segmenter is not None and (detections or self.decode_all_segments):
                self.last_segments = self.segmenter.attach(frame_bgr, detections, self.decode_all_segments)
            self._confirm(detections, gray)
        for t in self._tracks:
            t.age += 1
        self._tracks = [t for t in self._tracks if t.age <= p.max_age]
        self._prev = gray
        return self._reported()

    def _reported(self) -> list[Detection]:
        return [t.det for t in sorted(self._tracks, key=lambda t: (t.det.tracked, -t.det.inliers))]

    def _confirm(self, detections: list[Detection], gray: np.ndarray) -> None:
        for det in detections:
            for t in self._tracks:
                if quad_iou(t.det.corners, det.corners) > 0.3:
                    t.det, t.points, t.age = det, self._seed(gray, det.corners), -1
                    break
            else:
                self._tracks.append(_Track(det, self._seed(gray, det.corners), -1))
        # Tracks that drifted onto each other: keep the freshest.
        kept: list[_Track] = []
        for t in sorted(self._tracks, key=lambda t: t.age):
            if all(quad_iou(t.det.corners, k.det.corners) < 0.3 for k in kept):
                kept.append(t)
        self._tracks = kept

    def _seed(self, gray: np.ndarray, corners: np.ndarray) -> np.ndarray:
        gh, gw = gray.shape
        poly = np.round(corners * self.params.scale).astype(np.int32)
        x0, y0 = max(0, int(poly[:, 0].min())), max(0, int(poly[:, 1].min()))
        x1, y1 = min(gw, int(poly[:, 0].max()) + 1), min(gh, int(poly[:, 1].max()) + 1)
        if x1 <= x0 or y1 <= y0:
            return np.empty((0, 1, 2), np.float32)
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillConvexPoly(mask, poly - np.array([x0, y0], np.int32), 255)
        pts = cv2.goodFeaturesToTrack(gray[y0:y1, x0:x1], self.params.max_points, 0.01, 4, mask=mask)
        if pts is None:
            return np.empty((0, 1, 2), np.float32)
        pts[:, 0, 0] += x0
        pts[:, 0, 1] += y0
        return pts

    def _small_gray(self, frame_bgr: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        s = self.params.scale
        small = cv2.resize(frame_bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    def _follow(self, t: _Track, gray: np.ndarray, frame_size: tuple[int, int]) -> bool:
        p = self.params
        flow = _flow_homography(self._prev, gray, t.points, p)
        if flow is None:
            return False
        H, points = flow
        inv_s = 1.0 / p.scale
        H_full = np.diag([inv_s, inv_s, 1.0]) @ H @ np.diag([p.scale, p.scale, 1.0])
        warped = warp_detection(t.det, H_full, frame_size, tracked=True)
        quad = warped.corners
        ref_size = self.product.references[t.det.reference].size
        min_area = self.finder.config.geometry.min_area_fraction * frame_size[0] * frame_size[1]
        cx, cy = quad.mean(axis=0)
        if not (0 <= cx < frame_size[0] and 0 <= cy < frame_size[1]):
            return False
        if not plausible_quad(quad, ref_size, frame_size, min_area):
            return False
        t.det = warped
        t.points = points
        if len(t.points) < 2 * p.min_points:
            t.points = self._seed(gray, t.det.corners)
        return True


