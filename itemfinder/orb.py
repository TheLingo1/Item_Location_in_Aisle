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


