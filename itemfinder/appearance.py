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
def passes(
    reference: ColorLayout,
    detection: ColorLayout,
    p: ColorParams,
    one_sided: bool = False,
    inliers: int = 0,
) -> bool:
    ref_cells = reference.cells
    det_cells = detection.cells
    # Strong two-half geometric matches (>=110 inliers) occasionally hit a Walmart hero-image
    # top/bottom promo banner absent on the physical box; allow dropping one extreme border row.
    if inliers >= 90 and not one_sided:
        rc = ref_cells.reshape(_ROWS, _COLS, 3).copy()
        dc = det_cells.reshape(_ROWS, _COLS, 3)
        for edge_r in (0, _ROWS - 1):
            v = ~np.isnan(rc[edge_r, :, 0]) & ~np.isnan(dc[edge_r, :, 0])
            if v.sum() >= 2 and float(np.linalg.norm(rc[edge_r, v, 1:] - dc[edge_r, v, 1:], axis=1).mean()) > 32.0:
                rc[edge_r] = np.nan
                ref_cells = rc.reshape(_ROWS * _COLS, 3)
                break

    ok = ~np.isnan(ref_cells[:, 0]) & ~np.isnan(det_cells[:, 0])
    if ok.sum() < _MIN_CELLS:
        return True
    r = ref_cells[ok]
    d = det_cells[ok]
    rab, dab = r[:, 1:], d[:, 1:]

    # 1. Absolute chroma consistency under bounded positive saturation scale + white-balance shift.
    denom = float((rab * rab).sum())
    gamma = float(np.clip((rab * dab).sum() / denom, 0.45, 1.35)) if denom > 1.0 else 1.0
    wb = np.clip((dab - gamma * rab).mean(axis=0), -12.0, 12.0)
    diff_ab = dab - (gamma * rab + wb)
    cell_err = np.linalg.norm(diff_ab, axis=1)
    mean_err = float(cell_err.mean())
    if mean_err > p.max_chroma_error:
        return False

    # Row-wise band check: if >=2 rows disagree strongly, a flavor band / label region changed color.
    full_err = np.full(_ROWS * _COLS, np.nan, np.float32)
    full_err[ok] = cell_err
    row_means = sorted(
        (float(row[~np.isnan(row)].mean()) for row in full_err.reshape(_ROWS, _COLS) if (~np.isnan(row)).sum() >= 2),
        reverse=True,
    )
    if len(row_means) >= 2 and row_means[1] > p.max_band_error:
        return False

    # Cool (green/blue) and warm (red/orange/yellow) accent regions cannot flip hue quadrant:
    # separates individual spice jars (Blue Montreal Steak vs Maroon Smokehouse Maple),
    # Morton salt boxes (Green vs Red vs White), and SunnyD Smooth vs Tangy.
    cool = (rab[:, 0] <= -8.0) | (rab[:, 1] <= -8.0)
    if int(cool.sum()) >= 2:
        c_cos = _pearson(rab[cool], dab[cool])
        if c_cos is not None and c_cos < p.min_quadrant_cos:
            return False
    warm = (rab[:, 0] >= 16.0) | (rab[:, 1] >= 20.0)
    if int(warm.sum()) >= 3:
        w_cos = _pearson(rab[warm], dab[warm])
        if w_cos is not None and w_cos < p.min_quadrant_cos:
            return False

    # Strongly colored packages (e.g. all-red Ritz, all-orange SunnyD) must keep their dominant hue.
    mean_chroma = float(np.linalg.norm(rab.mean(axis=0)))
    if mean_chroma >= 15.0:
        cos_ab = _pearson(rab, dab)
        min_cos = 0.76 if mean_chroma >= 30.0 else 0.65
        if cos_ab is not None and cos_ab < min_cos:
            return False

    # 2. Spatial pattern correlation across chroma and lightness.
    rx_ab, dx_ab = rab - rab.mean(axis=0), dab - dab.mean(axis=0)
    rx_l, dx_l = r[:, 0] - r[:, 0].mean(), d[:, 0] - d[:, 0].mean()
    corr_ab = _pearson(rx_ab, dx_ab)
    corr_l = _pearson(rx_l, dx_l)
    r_3d = np.column_stack([_LIGHTNESS_WEIGHT * rx_l, rx_ab])
    d_3d = np.column_stack([_LIGHTNESS_WEIGHT * dx_l, dx_ab])
    corr_3d = _pearson(r_3d, d_3d)

    if reference.spread >= p.min_reference_spread:
        if inliers >= 90 and not one_sided and mean_err <= 22.0:
            return corr_ab is None or corr_ab >= 0.42
        req = max(p.min_correlation, 0.78) if one_sided else p.min_correlation
        if corr_ab is not None and corr_ab < req:
            return False
        # Glossy curved cans/lids under HDR lighting can wash out L* despite a crisp chroma match.
        if corr_ab is not None and corr_ab >= 0.74 and mean_err <= 15.0:
            return (corr_l is None or corr_l >= 0.05) and (corr_3d is None or corr_3d >= 0.45)
        if corr_l is not None and corr_l < 0.22:
            return False
        return corr_3d is None or corr_3d >= p.min_correlation

    if reference.lightness_spread >= 28.0:
        req_l = 0.80 if reference.lightness_spread >= 55.0 else p.min_correlation
        if corr_l is not None and corr_l < req_l:
            return False
        if reference.spread >= 10.0:
            min_ab = 0.70 if reference.spread >= 12.0 else 0.62
            if corr_ab is not None and corr_ab < min_ab:
                return False
            if corr_3d is not None and corr_3d < 0.65:
                return False
        return True

    if reference.spread >= 18.0:
        return (corr_l is None or corr_l >= 0.20) and (corr_3d is None or corr_3d >= 0.25)

    min_3d = 0.22 if one_sided else 0.08
    return corr_3d is None or corr_3d >= min_3d
