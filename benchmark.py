"""Run every manifest product against every test video.

Without annotations: a product should be detected in the videos the manifest lists
for it (hit rate = frames with any detection) and nowhere else (FP rate).

With annotations (annotate.py -> benchmark/annotations/<video>.json), labeled frames
are also scored for localization: a detection is correct when its centre falls
inside a ground-truth box of that product. Videos not listed for a product count
as fully labeled with the product absent.

Frame features are extracted once per frame and shared by all products.

  python benchmark.py --step 2 --save-best benchmark/out
  python benchmark.py --set reference_max_side=360 geometry.min_inliers=10
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from itemfinder import Detection, FinderConfig, ItemFinder
from itemfinder.annotations import Box, boxes_at, center_error, contains, load_keyframes
from itemfinder.draw import draw_detections
from itemfinder.tracker import SearchSession, TrackerParams
from itemfinder.video import iter_frames, open_capture

PRODUCTS_DIR = Path("products")
VIDEO_SUFFIXES = {".mov", ".mp4", ".m4v", ".avi"}


@dataclass
