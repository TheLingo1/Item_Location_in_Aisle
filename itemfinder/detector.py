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


