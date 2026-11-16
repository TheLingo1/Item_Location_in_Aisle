"""Turning raw descriptor matches into located product instances.

Frames are matched densely (~100k features), so for any one product well under 5% of
ratio-test survivors are correct and a global RANSAC never samples four of them.
Like Lowe's SIFT object recognition, each match first votes for where the reference
centre lands in the frame (from keypoint position, scale and orientation); RANSAC
then fits a homography inside each well-supported cluster only. Clusters also
separate the several identical facings a shelf usually has.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import cv2
import numpy as np

from .features import Features

# Corner angles must stay within 55°..125°, vertical edges within ~24° of plumb, and >=70% inside frame.
_MAX_CORNER_COS = float(np.cos(np.deg2rad(55)))
_MAX_VERTICAL_TILT = 0.56
_MIN_INSIDE_FRACTION = 0.70

@dataclass(frozen=True)
class GeometryParams:
    # Products stand upright and the phone is held roughly level.
    max_rotation_deg: float = 30.0
    # Width of a scale bin as a ratio; ORB pyramid levels are 1.2 apart, so two levels.
    scale_bin: float = 1.44
    # Location bin width as a fraction of the reference's longest side at the vote's scale.
    location_bin: float = 0.35
    min_votes: int = 5
    max_clusters: int = 12
    min_inliers: int = 18
    ransac_threshold: float = 6.0
    # Smallest accepted detection as a fraction of the frame area (~45x45 px in a 1080x1920 frame).
    min_area_fraction: float = 0.0005
    # Clusters with fewer members than this fit a 2D affine (6 DOF) instead of a homography
    # (8 DOF), which overfits a handful of points; 0 keeps homographies everywhere.
    affine_below: int = 60

@dataclass
class Detection:
    corners: np.ndarray  # (4, 2) float32 quad in frame pixels: TL, TR, BR, BL of the reference
    inliers: int
    matches: int  # matches in the cluster RANSAC ran on
    reference: int = 0  # index of the reference image that produced it
    tracked: bool = False  # carried forward by optical flow rather than matched in this frame
    one_sided: bool = False  # matches lie almost entirely on one half of a full-height reference
    mask: np.ndarray | None = None  # cropped uint8 (0/255) silhouette of the segmented product
    mask_origin: tuple[int, int] = (0, 0)  # (x0, y0) top-left of `mask` in frame pixels
    segmented: bool = False  # True when `mask` came from YOLO instance segmentation

    @property
    def center(self) -> tuple[float, float]:
        c = self.corners.mean(axis=0)
        return float(c[0]), float(c[1])

    def scaled(self, factor: float) -> Detection:
        if factor == 1.0:
            return self
        if self.mask is None:
            return dataclasses.replace(self, corners=self.corners * factor)
        mh, mw = self.mask.shape
        nw, nh = max(1, round(mw * factor)), max(1, round(mh * factor))
        ox, oy = round(self.mask_origin[0] * factor), round(self.mask_origin[1] * factor)
        smask = cv2.resize(self.mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
        return dataclasses.replace(self, corners=self.corners * factor, mask=smask, mask_origin=(ox, oy))

def quad_iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float32), b.astype(np.float32)
    inter, _ = cv2.intersectConvexConvex(a, b)
    if inter <= 0:
        return 0.0
    union = cv2.contourArea(a) + cv2.contourArea(b) - inter
    return float(inter / union) if union > 0 else 0.0


def plausible_quad(quad: np.ndarray, ref_size: tuple[int, int], frame_size: tuple[int, int], min_area: float) -> bool:
    """Reject homographies that fold, explode, leave the frame, or distort beyond a shelf view."""
    if not np.isfinite(quad).all() or not cv2.isContourConvex(quad.reshape(-1, 1, 2)):
        return False
    fw, fh = frame_size
    cx, cy = quad.mean(axis=0)
    if not (0.0 <= cx < fw and 0.0 <= cy < fh):
        return False
    area = cv2.contourArea(quad)
    if area < min_area or area > fw * fh:
        return False
    frame_quad = np.float32([[0, 0], [fw, 0], [fw, fh], [0, fh]])
    inside_area, _ = cv2.intersectConvexConvex(quad.astype(np.float32), frame_quad)
    if inside_area < _MIN_INSIDE_FRACTION * area:
        return False
    top_v, right_v, bottom_v, left_v = (
        quad[1] - quad[0],
        quad[2] - quad[1],
        quad[2] - quad[3],
        quad[3] - quad[0],
    )
    # Products stand upright: top/bottom run left-to-right, left/right run top-to-bottom near vertical.
    if top_v[0] <= 0 or bottom_v[0] <= 0 or left_v[1] <= 0 or right_v[1] <= 0:
        return False
    if abs(left_v[0]) > _MAX_VERTICAL_TILT * left_v[1] or abs(right_v[0]) > _MAX_VERTICAL_TILT * right_v[1]:
        return False
    top, right, bottom, left = (
        float(np.linalg.norm(top_v)),
        float(np.linalg.norm(right_v)),
        float(np.linalg.norm(bottom_v)),
        float(np.linalg.norm(left_v)),
    )
    if min(top, right, bottom, left) < 1:
        return False
    # Opposite sides: strong perspective is possible, a 3x foreshortening is not.
    if max(top, bottom) / min(top, bottom) > 3 or max(left, right) / min(left, right) > 3:
        return False
    # Corners: shelf perspective keeps them near 90°; slivers from bad fits are sheared.
    edges = np.roll(quad, -1, axis=0) - quad
    for i in range(4):
        a, b = -edges[i - 1], edges[i]
        cos = float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
        if abs(cos) > _MAX_CORNER_COS:
            return False
    ref_aspect = ref_size[0] / ref_size[1]
    aspect = ((top + bottom) / 2) / ((left + right) / 2)
    return 1 / 3 < aspect / ref_aspect < 3


