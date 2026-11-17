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


def vote_clusters(
    ref: Features,
    frame: Features,
    ref_idx: np.ndarray,
    frame_idx: np.ndarray,
    ref_size: tuple[int, int],
    p: GeometryParams,
    frame_size: tuple[int, int] | None = None,
) -> list[np.ndarray]:
    """Group matches that agree on the product's position and scale; returns match-index arrays."""
    d_angle = (frame.angles[frame_idx] - ref.angles[ref_idx] + 180.0) % 360.0 - 180.0
    scale = frame.sizes[frame_idx] / ref.sizes[ref_idx]
    ref_max = float(max(ref_size))
    prod_side = ref_max * scale
    max_side = 0.85 * max(frame_size) if frame_size is not None else 1e6
    upright = np.flatnonzero((np.abs(d_angle) <= p.max_rotation_deg) & (prod_side >= 32.0) & (prod_side <= max_side))
    if len(upright) < p.min_votes:
        return []
    r, f = ref_idx[upright], frame_idx[upright]
    sc = scale[upright]
    theta = np.deg2rad(d_angle[upright])
    cos, sin = np.cos(theta), np.sin(theta)
    v = np.float32(ref_size) / 2 - ref.points[r]  # keypoint -> reference centre
    centers = frame.points[f] + sc[:, None] * np.stack(
        [cos * v[:, 0] - sin * v[:, 1], sin * v[:, 0] + cos * v[:, 1]], 1
    )
    if frame_size is not None:
        fw, fh = frame_size
        margin = 0.15 * max(fw, fh)
        near_frame = (
            (centers[:, 0] >= -margin)
            & (centers[:, 0] <= fw + margin)
            & (centers[:, 1] >= -margin)
            & (centers[:, 1] <= fh + margin)
        )
        upright, sc, centers = upright[near_frame], sc[near_frame], centers[near_frame]
        if len(upright) < p.min_votes:
            return []

    log_step = float(np.log(p.scale_bin))
    scale_bin = np.round(np.log(sc) / log_step).astype(np.int64)
    bin_width = p.location_bin * ref_max * (p.scale_bin ** scale_bin.astype(np.float64))
    cx_arr = np.floor(centers[:, 0] / bin_width).astype(np.int64)
    cy_arr = np.floor(centers[:, 1] / bin_width).astype(np.int64)
    key1d = ((scale_bin + 64) << 40) | (((cx_arr + 524288) & 0xFFFFF) << 20) | ((cy_arr + 524288) & 0xFFFFF)
    uniq_k, first_idx, counts = np.unique(key1d, return_index=True, return_counts=True)

    # Large-scale bins cover far more pixel area and collect proportionally more random matches;
    # normalize by expected background density so compact true-scale clusters rank first.
    if frame_size is not None:
        frame_area = max(1.0, float(frame_size[0] * frame_size[1]))
        sb_u = scale_bin[first_idx]
        uniq_sb, sb_counts = np.unique(scale_bin, return_counts=True)
        sb_map = dict(zip(uniq_sb.tolist(), sb_counts.tolist()))
        n_sb = np.array([sb_map[int(s)] for s in sb_u], dtype=np.float64)
        w_u = p.location_bin * ref_max * (p.scale_bin ** sb_u.astype(np.float64))
        scores = counts / (1.0 + n_sb * (w_u * w_u) / frame_area)
    else:
        scores = counts.astype(np.float64)

    clusters: list[np.ndarray] = []
    used = np.zeros(len(upright), bool)
    for i in np.argsort(-scores):
        if counts[i] < p.min_votes:
            continue
        if len(clusters) >= p.max_clusters:
            break
        fi0 = first_idx[i]
        sb, cx, cy = int(scale_bin[fi0]), int(cx_arr[fi0]), int(cy_arr[fi0])
        width = p.location_bin * ref_max * (p.scale_bin ** float(sb))
        mid = (np.array([cx, cy]) + 0.5) * width
        # Bins are hard-edged; gather the neighbourhood so a cluster isn't split across a border.
        near = (np.abs(scale_bin - sb) <= 1) & (np.abs(centers - mid) <= 1.5 * width).all(axis=1)
        if used[near].mean() > 0.5:
            continue
        used |= near
        clusters.append(upright[near])
    return clusters


def find_instances(
    ref: Features,
    frame: Features,
    ref_idx: np.ndarray,
    frame_idx: np.ndarray,
    ref_size: tuple[int, int],
    frame_size: tuple[int, int],
    p: GeometryParams,
) -> list[Detection]:
    """Fit a geometric transform per vote cluster. Sizes are (width, height)."""
    w, h = ref_size
    ref_corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    min_area = p.min_area_fraction * frame_size[0] * frame_size[1]
    # A package with features in both its upper and lower halves shouldn't match on one half alone
    # (the failure mode when variants share a top brand logo and differ on the flavor label below).
    if len(ref) >= 20:
        ry = ref.points[:, 1]
        has_both_halves = float((ry < 0.46 * h).mean()) >= 0.20 and float((ry > 0.54 * h).mean()) >= 0.20
    else:
        has_both_halves = False
    mid_y = 0.5 * h
    all_ref_pts = ref.points[ref_idx]
    all_frm_pts = frame.points[frame_idx]
    thresh_sq = p.ransac_threshold * p.ransac_threshold

    detections: list[Detection] = []
    for members in vote_clusters(ref, frame, ref_idx, frame_idx, ref_size, p, frame_size):
        if len(members) < max(p.min_inliers, 4):
            continue
        src = ref.points[ref_idx[members]]
        dst = frame.points[frame_idx[members]]
        H = quad = None
        n_inliers = 0
        if p.affine_below == 0 or len(members) >= p.affine_below:
            H_cand, mask = cv2.findHomography(
                src, dst, cv2.USAC_DEFAULT, p.ransac_threshold, maxIters=1000, confidence=0.995
            )
            if H_cand is not None and int(mask.sum()) >= p.min_inliers:
                q_cand = cv2.perspectiveTransform(ref_corners, H_cand).reshape(4, 2)
                if plausible_quad(q_cand, ref_size, frame_size, min_area):
                    H, quad, n_inliers = H_cand, q_cand, int(mask.sum())
        # Narrow labels (e.g. jugs) overfit 8-DOF perspective even above affine_below; fall back to 6-DOF affine,
        # and if horizontal-only points shear 6-DOF affine, fall back to 4-DOF similarity (no shear).
        if H is None and p.affine_below > 0:
            for estimator in (cv2.estimateAffine2D, cv2.estimateAffinePartial2D):
                M, mask = estimator(
                    src,
                    dst,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=p.ransac_threshold,
                    maxIters=1000,
                    confidence=0.995,
                )
                if M is not None and int(mask.sum()) >= p.min_inliers:
                    H_cand = np.vstack([M, [0.0, 0.0, 1.0]])
                    q_cand = cv2.perspectiveTransform(ref_corners, H_cand).reshape(4, 2)
                    if plausible_quad(q_cand, ref_size, frame_size, min_area):
                        H, quad, n_inliers = H_cand, q_cand, int(mask.sum())
                        break
        if H is None or quad is None:
            continue

        one_sided = False
        if has_both_halves:
            proj = cv2.perspectiveTransform(all_ref_pts.reshape(-1, 1, 2), H).reshape(-1, 2)
            consistent_y = all_ref_pts[((proj - all_frm_pts) ** 2).sum(axis=1) < thresh_sq, 1]
            n_cons = len(consistent_y)
            n_top = int((consistent_y < mid_y).sum())
            n_bot = n_cons - n_top
            if min(n_top, n_bot) < max(2, int(0.04 * n_cons)):
                y_span = float(np.percentile(consistent_y, 90) - np.percentile(consistent_y, 10)) if n_cons >= 4 else 0.0
                if n_cons >= 55 and y_span < 0.24 * h:
                    continue
                one_sided = True
        detections.append(Detection(quad, n_inliers, len(members), one_sided=one_sided))
    return detections


def suppress_overlaps(detections: list[Detection], iou_threshold: float = 0.3) -> list[Detection]:
    """Greedy non-maximum suppression on quads, strongest (most inliers) first."""
    kept: list[Detection] = []
    for det in sorted(detections, key=lambda d: d.inliers, reverse=True):
        if all(quad_iou(det.corners, k.corners) < iou_threshold for k in kept):
            kept.append(det)
    return kept
