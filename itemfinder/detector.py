"""Product search pipeline: frame features -> matches -> vote clusters -> homographies."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .appearance import ColorLayout, ColorParams, color_layout, passes, warped_layout
from .features import Features, RatioMatcher
from .geometry import Detection, GeometryParams, find_instances, suppress_overlaps
from .orb import OrbExtractor, OrbParams
from .reference import Reference, jitter_bgr, load_reference, perspective_view
from .xfeat import XFeatExtractor, XFeatParams, reference_pyramid


@dataclass(frozen=True)
class FinderConfig:
    # "orb" or "xfeat" (learned features, see xfeat.py).
    features: str = "orb"
    # Frames are processed at native 1080p so small shelf text stays above ORB's patch size.
    frame_max_side: int = 1920
    # Dense frame features tiled across cores: a small cap lets sharp price tags crowd out
    # blurry packaging; a 6-level pyramid covers shelf scales with minimal tile overlap.
    frame_orb: OrbParams = OrbParams(n_features=70_000, n_levels=6, fast_threshold=5, strips=8)
    # References are rendered small with a deep pyramid: shelf products are usually
    # 60-300 px tall, far smaller than the listing photo.
    reference_max_side: int = 240
    reference_orb: OrbParams = OrbParams(n_features=1250, n_levels=10, fast_threshold=10)
    ratio: float = 0.85
    max_distance: int = 64
    # Only compare descriptors of similarly oriented keypoints (see RatioMatcher); ~4x faster.
    angle_binned_matching: bool = True
    # XFeat: dense neighbouring descriptors are near-duplicates, which defeats the ratio
    # test, so matches are accepted on absolute L2 distance (descriptors are unit length).
    xfeat: XFeatParams = XFeatParams()
    xfeat_ratio: float = 1.0
    xfeat_max_distance: float = 0.7
    # Product sizes (longest side, processed-frame pixels) the reference is rendered at.
    xfeat_reference_sizes: tuple[int, ...] = (48, 64, 85, 113, 150, 200, 266, 355)
    max_instances: int = 3
    geometry: GeometryParams = GeometryParams()
    color: ColorParams = ColorParams()
    # Resolution of the color image kept for the color check, relative to the original frame.
    color_scale: float = 1.0
    # Synthetic shelf views: the listing photo is also rendered turned by ±view_yaw_deg about its
    # vertical axis (shelves are mostly seen at an angle). ORB keypoints of each view are mapped
    # back to reference coordinates and pooled with the original's. view_blur (Gaussian sigma,
    # pixels) and view_jitter (gain/saturation fraction) bring the views closer to phone video.
    # Raised FlipSides recall@1 60% -> 88% with no new false positives; 0 disables.
    view_yaw_deg: float = 35.0
    view_blur: float = 1.0
    view_jitter: float = 0.2


@dataclass
class Product:
    name: str
    references: list[Reference]
    features: list[Features] = field(repr=False)
    layouts: list[ColorLayout] = field(repr=False)


@dataclass
class FrameFeatures:
    features: Features
    scale: float  # processed-frame pixels per original-frame pixel
    size: tuple[int, int]  # processed (width, height)
    color: np.ndarray = field(repr=False)  # BGR frame at FinderConfig.color_scale
    color_scale: float = 1.0


class ItemFinder:
    def __init__(self, config: FinderConfig = FinderConfig()):
        self.config = config
        if config.features == "orb":
            self._frame_orb = OrbExtractor(config.frame_orb)
            self._ref_orb = OrbExtractor(config.reference_orb)
            bin_deg = min(24.0, config.geometry.max_rotation_deg) if config.angle_binned_matching else None
            self._matcher = RatioMatcher(cv2.NORM_HAMMING, config.ratio, config.max_distance, bin_deg)
        elif config.features == "xfeat":
            self._xfeat = XFeatExtractor(config.xfeat)
            self._matcher = RatioMatcher(cv2.NORM_L2, config.xfeat_ratio, config.xfeat_max_distance)
        else:
            raise ValueError(f"unknown feature backend {config.features!r}")

    def load_product(self, paths: list[str | Path], name: str | None = None) -> Product:
        if not paths:
            raise ValueError("at least one product image is required")
        refs = [load_reference(p, self.config.reference_max_side) for p in paths]
        if self.config.features == "orb":
            feats = [self._orb_reference_features(r) for r in refs]
        else:
            sizes = self.config.xfeat_reference_sizes
            feats = [reference_pyramid(self._xfeat, r.image, r.mask, sizes) for r in refs]
        for ref, f in zip(refs, feats):
            if len(f) < self.config.geometry.min_inliers:
                raise ValueError(f"{ref.path}: only {len(f)} features; image too plain to match")
        layouts = [color_layout(r.image, r.mask) for r in refs]
        return Product(name or Path(paths[0]).parent.name, refs, feats, layouts)

    def _orb_reference_features(self, ref: Reference) -> Features:
        """ORB features of a listing photo in its own coordinates, plus its synthetic side views."""
        cfg = self.config
        parts = [self._ref_orb.extract(ref.gray, ref.mask)]
        h, w = ref.gray.shape
        yaws = (-cfg.view_yaw_deg, cfg.view_yaw_deg) if cfg.view_yaw_deg else ()
        for k, yaw in enumerate(yaws):
            image, mask, to_ref = perspective_view(ref.image, ref.mask, yaw)
            # One view brighter and more saturated, the other darker and duller.
            sign = 1.0 if k % 2 == 0 else -1.0
            image = jitter_bgr(image, 1.0 + sign * cfg.view_jitter, 1.0 - sign * cfg.view_jitter)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if cfg.view_blur > 0:
                gray = cv2.GaussianBlur(gray, (0, 0), cfg.view_blur)
            f = self._ref_orb.extract(gray, mask)
            if len(f) == 0:
                continue
            canon = cv2.perspectiveTransform(f.points.reshape(-1, 1, 2).astype(np.float64), to_ref).reshape(-1, 2)
            xi = np.clip(np.round(canon[:, 0]).astype(int), 0, w - 1)
            yi = np.clip(np.round(canon[:, 1]).astype(int), 0, h - 1)
            inside = (canon[:, 0] > -0.5) & (canon[:, 0] < w - 0.5) & (canon[:, 1] > -0.5) & (canon[:, 1] < h - 0.5)
            keep = inside & (ref.mask[yi, xi] > 0)
            parts.append(Features(canon.astype(np.float32), f.sizes, f.angles, f.descriptors).subset(keep))
        pooled = parts[0].extend_novel(Features.concat(parts[1:]), 4.5) if len(parts) > 1 else parts[0]
        if cfg.angle_binned_matching and self._matcher.bin_deg is not None:
            pooled.train_bins(self._matcher.bin_deg)
        return pooled
    def prepare(self, frame_bgr: np.ndarray) -> FrameFeatures:
        """Extract frame features once; reuse them for every product searched in this frame."""
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, self.config.frame_max_side / max(h, w))
        size = (round(w * scale), round(h * scale))
        if self.config.features == "orb":
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            if scale < 1.0:
                gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
            feats = self._frame_orb.extract(gray)
            if self.config.angle_binned_matching and self._matcher.bin_deg is not None:
                feats.query_bins(self._matcher.bin_deg)
        else:
            small = cv2.resize(frame_bgr, size, interpolation=cv2.INTER_AREA) if scale < 1.0 else frame_bgr
            feats = self._xfeat.extract(small)
        cs = self.config.color_scale
        color = frame_bgr if cs >= 1.0 else cv2.resize(frame_bgr, (round(w * cs), round(h * cs)), interpolation=cv2.INTER_AREA)
        return FrameFeatures(feats, scale, size, color, 1.0 if cs >= 1.0 else cs)

    def find(self, product: Product, frame: FrameFeatures) -> list[Detection]:
        """Locate product instances; corners are in original-frame pixels, strongest first."""
        cfg = self.config
        detections: list[Detection] = []
        for i, (ref, ref_feats) in enumerate(zip(product.references, product.features)):
            frame_idx, ref_idx = self._matcher.match(frame.features, ref_feats)
            if len(frame_idx) < cfg.geometry.min_inliers:
                continue
            found = find_instances(ref_feats, frame.features, ref_idx, frame_idx, ref.size, frame.size, cfg.geometry)
            to_color = frame.color_scale / frame.scale
            for det in found:
                det.reference = i
                layout = warped_layout(frame.color, det.corners * to_color, ref.mask)
                if passes(product.layouts[i], layout, cfg.color, det.one_sided, det.inliers):
                    detections.append(det)
        kept = suppress_overlaps(detections)[: cfg.max_instances]
        return [d.scaled(1.0 / frame.scale) for d in kept]

    def detect(self, product: Product, frame_bgr: np.ndarray) -> list[Detection]:
        return self.find(product, self.prepare(frame_bgr))
