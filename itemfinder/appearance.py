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


