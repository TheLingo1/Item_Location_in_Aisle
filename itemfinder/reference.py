"""Loading product listing images and preparing them as matching references."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# Listing photos sit on a studio backdrop (usually pure white, occasionally a solid color);
# uniform regions touching the image border are treated as backdrop, not product.
_WHITE_LEVEL = 235
_BG_TOLERANCE = 22
# Keep keypoints this far inside the product silhouette so descriptors don't encode
# the backdrop or overlaid corner badges, which never appear on a real shelf.
_MASK_ERODE_PX = 6

@dataclass
class Reference:
    path: Path
    image: np.ndarray  # BGR, cropped to the product and resized
    gray: np.ndarray
    mask: np.ndarray  # uint8, 255 where keypoints may be detected

    @property
    def size(self) -> tuple[int, int]:
        h, w = self.gray.shape
        return w, h


def foreground_mask(image: np.ndarray) -> np.ndarray:
    """Boolean mask of product pixels, stripping studio backdrops and promo callout banners."""
    h, w = image.shape[:2]
    near_white = image.min(axis=2) >= _WHITE_LEVEL
    border_px = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]], axis=0)
    bg_med = np.median(border_px, axis=0)
    if (np.abs(border_px.astype(np.int16) - bg_med).max(axis=1) <= _BG_TOLERANCE).mean() >= 0.5:
        near_bg = np.abs(image.astype(np.int16) - bg_med).max(axis=2) <= _BG_TOLERANCE
        backdrop_cand = (near_white | near_bg).astype(np.uint8)
    else:
        backdrop_cand = near_white.astype(np.uint8)

    _, labels = cv2.connectedComponents(backdrop_cand, connectivity=4)
    border = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    backdrop_labels = np.setdiff1d(np.unique(border), [0])
    fg = ~np.isin(labels, backdrop_labels)

    # Keep only the main product body; floating nutrition/weight badges are separate components.
    n_comp, comp, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    if n_comp <= 1:
        return fg
    fg = comp == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))

    # Trim partial-height lateral promo banners (Walmart "mobile-ready hero" callouts sticking
    # out beside or behind a can/jug, far shorter than the product and detached from top & base).
    ys, xs = np.nonzero(fg)
    if len(xs):
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        span_h = y1 - y0
        col_any = fg.any(axis=0)
        col_top = np.where(col_any, fg.argmax(axis=0), y1)
        col_bot = np.where(col_any, h - 1 - fg[::-1].argmax(axis=0), y0)
        col_span = np.where(col_any, col_bot - col_top + 1, 0)
        banner = col_any & (col_span < 0.65 * span_h) & (col_top > y0 + 0.10 * span_h) & (col_bot < y1 - 0.10 * span_h)
        if banner.sum() > 0.05 * (int(xs.max()) - int(xs.min()) + 1):
            fg = fg.copy()
            fg[:, banner] = False
            n_c2, comp2, stats2, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
            if n_c2 > 1:
                fg = comp2 == (1 + int(np.argmax(stats2[1:, cv2.CC_STAT_AREA])))
    return fg


