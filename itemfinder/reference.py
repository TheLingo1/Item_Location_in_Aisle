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


def load_reference(path: str | Path, max_side: int) -> Reference:
    path = Path(path)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot read image: {path}")

    fg = foreground_mask(image)
    ys, xs = np.nonzero(fg)
    if len(xs):
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        image, fg = image[y0:y1, x0:x1], fg[y0:y1, x0:x1]
    else:
        fg = np.ones(image.shape[:2], bool)

    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    min_short = round(0.48 * max_side)
    if min(h, w) * scale < min_short:
        scale = min(1.35 * max_side / max(h, w), min_short / min(h, w))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    mask = cv2.resize(fg.astype(np.uint8) * 255, size, interpolation=cv2.INTER_NEAREST)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * _MASK_ERODE_PX + 1,) * 2)
    mask = cv2.erode(mask, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return Reference(path, image, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), mask)


# Camera distance for synthetic views, in units of the reference's longest side.
_VIEW_DISTANCE = 3.0


def jitter_bgr(image: np.ndarray, gain: float, saturation: float) -> np.ndarray:
    """Scale brightness/contrast gain and saturation of a BGR image (lighting variation)."""
    if gain == 1.0 and saturation == 1.0:
        return image
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv[..., 1] = np.clip(hsv[..., 1].astype(np.float32) * saturation, 0, 255).astype(np.uint8)
    out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).astype(np.float32) * gain
    return np.clip(out, 0, 255).astype(np.uint8)


def perspective_view(image: np.ndarray, mask: np.ndarray, yaw_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render the reference as a pinhole camera sees it turned by yaw_deg about its vertical axis.

    Returns (view image, view mask, homography mapping view pixels back to reference pixels).
    A planar package under a pinhole camera is exactly a homography, so the four corner
    correspondences determine the warp.
    """
    h, w = image.shape[:2]
    d = _VIEW_DISTANCE * max(w, h)
    yaw = np.deg2rad(yaw_deg)
    ry = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
    # Corners TL, TR, BR, BL about the reference centre, rotated, then projected (focal = distance).
    corners = np.array([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0], [w / 2, h / 2, 0], [-w / 2, h / 2, 0]]) @ ry.T
    z = d + corners[:, 2]
    quad = np.stack([d * corners[:, 0] / z, d * corners[:, 1] / z], 1)
    quad -= quad.min(axis=0)
    size = (int(np.ceil(quad[:, 0].max())) + 1, int(np.ceil(quad[:, 1].max())) + 1)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    H = cv2.getPerspectiveTransform(src, quad.astype(np.float32))
    view = cv2.warpPerspective(image, H, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    view_mask = cv2.warpPerspective(mask, H, size, flags=cv2.INTER_NEAREST)
    return view, view_mask, np.linalg.inv(H)
