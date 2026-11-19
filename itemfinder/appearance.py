"""Color-layout verification of a geometric match.

Variants of one product line share a logo, so ORB happily matches a Campbell's Chunky
Sirloin Burger can or a SunnyD Smooth blue jug to a Split Pea or Tangy reference; what
differs is the color of the label, flavor banner and graphics around the logo.

The detected quad is warped back onto the reference and both are summarised as an 8x6
grid of mean CIE Lab colors (signed a*/b* chroma plus L* lightness):

1. Bounded-gain chroma consistency checks every reference — including near-uniform red,
   orange or black packages — after fitting a positive camera saturation scale and small
   white-balance offset, rejecting global or horizontal-band hue swaps.
2. Spatial pattern correlation across (L*, a*, b*) rejects look-alike variants whose
   chroma or lightness layout disagrees with the reference.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

_ROWS = 8
_COLS = 6
_MIN_CELL_COVERAGE = 0.5  # fraction of a cell that must be product (and inside the frame)
_MIN_CELLS = 12
_LIGHTNESS_WEIGHT = 0.5  # L* scale relative to a*/b* in 3D Lab pattern correlation

@dataclass(frozen=True)
class ColorParams:
    # Reference chroma spread (Lab a*b* RMS over 8x6 grid) for strict chroma-pattern correlation.
    min_reference_spread: float = 24.0
    # Minimum pattern correlation for multi-color / high-contrast references.
    min_correlation: float = 0.65
    # Maximum mean per-cell chroma residual (Lab units) after bounded camera gain/white-balance fit.
    max_chroma_error: float = 26.5
    # Maximum second-worst row mean chroma residual (tolerates one glare/rack-occluded edge row).
    max_band_error: float = 38.0
    # Minimum hue cosine on cool (green/blue) and warm (red/orange/yellow) accent cells.
    min_quadrant_cos: float = 0.25
@dataclass
class ColorLayout:
    cells: np.ndarray  # (ROWS*COLS, 3) mean signed Lab (L*, a*-128, b*-128) per cell, NaN where unusable
    spread: float  # RMS a*b* deviation of usable cells from their mean
    lightness_spread: float  # std of L* across usable cells


def color_layout(image_bgr: np.ndarray, mask: np.ndarray) -> ColorLayout:
    h, w = mask.shape
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 1:] -= 128.0
    cells = np.full((_ROWS * _COLS, 3), np.nan, np.float32)
    for i in range(_ROWS):
        ys = slice(i * h // _ROWS, (i + 1) * h // _ROWS)
        for j in range(_COLS):
            xs = slice(j * w // _COLS, (j + 1) * w // _COLS)
            m = mask[ys, xs] > 0
            if m.mean() >= _MIN_CELL_COVERAGE:
                cells[i * _COLS + j] = lab[ys, xs][m].mean(axis=0)
    ok = ~np.isnan(cells[:, 0])
    if ok.sum() >= 2:
        ab = cells[ok, 1:]
        spread = float(np.sqrt(((ab - ab.mean(axis=0)) ** 2).sum(axis=1).mean()))
        l_spread = float(cells[ok, 0].std())
    else:
        spread = l_spread = 0.0
    return ColorLayout(cells, spread, l_spread)

def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    denom = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / denom) if denom > 1e-6 else None


def chroma_correlation(a: ColorLayout, b: ColorLayout) -> float | None:
    """Pearson correlation of the a*b* pattern over cells usable in both; None if too few."""
    ok = ~np.isnan(a.cells[:, 0]) & ~np.isnan(b.cells[:, 0])
    if ok.sum() < _MIN_CELLS:
        return None
    ra, rb = a.cells[ok, 1:], b.cells[ok, 1:]
    return _pearson(ra - ra.mean(axis=0), rb - rb.mean(axis=0))


def warped_layout(frame_bgr: np.ndarray, corners: np.ndarray, ref_mask: np.ndarray) -> ColorLayout:
    """Color layout of the frame region inside `corners` (frame_bgr pixels), seen in reference coordinates."""
    h, w = ref_mask.shape
    fh, fw = frame_bgr.shape[:2]
    pts = corners.astype(np.float32)
    x0 = max(0, int(np.floor(pts[:, 0].min())) - 1)
    y0 = max(0, int(np.floor(pts[:, 1].min())) - 1)
    x1 = min(fw, int(np.ceil(pts[:, 0].max())) + 2)
    y1 = min(fh, int(np.ceil(pts[:, 1].max())) + 2)
    if x1 <= x0 or y1 <= y0:
        return ColorLayout(np.full((_ROWS * _COLS, 3), np.nan, np.float32), 0.0, 0.0)
    roi = frame_bgr[y0:y1, x0:x1]
    shifted = pts - np.float32([x0, y0])
    target = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    M = cv2.getPerspectiveTransform(shifted, target)
    warped = cv2.warpPerspective(roi, M, (w, h), flags=cv2.INTER_LINEAR)
    if (pts[:, 0] >= 0).all() and (pts[:, 0] < fw).all() and (pts[:, 1] >= 0).all() and (pts[:, 1] < fh).all():
        mask = ref_mask
    else:
        inside = cv2.warpPerspective(np.full(roi.shape[:2], 255, np.uint8), M, (w, h), flags=cv2.INTER_NEAREST)
        mask = cv2.bitwise_and(ref_mask, inside)
    return color_layout(warped, mask)
