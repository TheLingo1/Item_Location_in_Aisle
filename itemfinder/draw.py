"""Overlay rendering for detections and segmented purple-glow highlights."""

from __future__ import annotations

import cv2
import numpy as np

from .geometry import Detection
from .segment import SegmentedProduct

_BEST_WIRE = (245, 75, 215)
_OTHER_WIRE = (225, 110, 195)

_RIM_PRIMARY = (255, 220, 252)
_CONTOUR_PRIMARY = (245, 50, 195)
_RIM_SECONDARY = (250, 198, 240)
_CONTOUR_SECONDARY = (225, 80, 178)

_BADGE_BG = (85, 18, 68)
_BADGE_BORDER = (255, 130, 230)

# Non-highlighted scene luminance scale after greyscale conversion (< 1.0 dims bright white shelves slightly).
_BG_LUMA_SCALE = 0.82


def _build_glow_lut(
    outer_bgr: tuple[float, float, float],
    inner_bgr: tuple[float, float, float],
    strength: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 257-entry uint32 fixed-point (x256) blend tables: 0..255 = outer halo, 256 = interior tint."""
    t = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    outer = np.array(outer_bgr, dtype=np.float32)
    inner = np.array(inner_bgr, dtype=np.float32)

    a = strength * t
    keep_out = np.round(256.0 * (1.0 - 0.60 * a)).astype(np.uint32)
    glow_rgb = (1.0 - t[:, None]) * outer[None, :] + t[:, None] * inner[None, :]
    add_out = np.round(256.0 * (0.96 * a[:, None]) * glow_rgb).astype(np.uint32)

    in_alpha = 0.16 * strength
    keep_in = np.array([round(256.0 * (1.0 - in_alpha))], dtype=np.uint32)
    add_in = np.round(256.0 * in_alpha * inner)[None, :].astype(np.uint32)
    return np.concatenate([keep_out, keep_in]), np.vstack([add_out, add_in])


_LUT_PRIMARY = _build_glow_lut((245.0, 38.0, 180.0), (255.0, 130.0, 242.0), 1.0)
_LUT_SECONDARY = _build_glow_lut((225.0, 62.0, 160.0), (245.0, 138.0, 220.0), 0.82)


def desaturate_background(frame: np.ndarray, detections: list[Detection]) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """Convert `frame` in place to dimmed greyscale while saving vivid original crops for `detections`."""
    fh, fw = frame.shape[:2]
    saved: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    for det in detections:
        if det.mask is not None and det.mask.size > 0:
            x0, y0 = det.mask_origin
            mh, mw = det.mask.shape
            cx0, cy0 = max(0, x0), max(0, y0)
            cx1, cy1 = min(fw, x0 + mw), min(fh, y0 + mh)
            if cx1 > cx0 and cy1 > cy0:
                crop = frame[cy0:cy1, cx0:cx1].copy()
                mcrop = det.mask[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0]
                saved.append((cx0, cy0, crop, mcrop))
        else:
            quad = det.corners.round().astype(np.int32)
            cx0, cy0 = max(0, int(quad[:, 0].min())), max(0, int(quad[:, 1].min()))
            cx1, cy1 = min(fw, int(quad[:, 0].max()) + 1), min(fh, int(quad[:, 1].max()) + 1)
            if cx1 > cx0 and cy1 > cy0:
                crop = frame[cy0:cy1, cx0:cx1].copy()
                mcrop = np.zeros((cy1 - cy0, cx1 - cx0), dtype=np.uint8)
                cv2.fillConvexPoly(mcrop, quad - np.array([[cx0, cy0]], dtype=np.int32), 255)
                saved.append((cx0, cy0, crop, mcrop))

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cv2.convertScaleAbs(gray, dst=gray, alpha=_BG_LUMA_SCALE)
    cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR, dst=frame)
    return saved


def _restore_foreground(frame: np.ndarray, saved: list[tuple[int, int, np.ndarray, np.ndarray]]) -> None:
    for cx0, cy0, crop, mcrop in saved:
        ch, cw = crop.shape[:2]
        cv2.copyTo(crop, mcrop, frame[cy0 : cy0 + ch, cx0 : cx0 + cw])


def draw_detections(
    frame: np.ndarray,
    detections: list[Detection],
    label: str,
    *,
    desaturate: bool = True,
    shelf_segments: list[SegmentedProduct] | None = None,
) -> None:
    """Desaturate non-target regions and highlight each detection with a purple segmentation glow."""
    saved = desaturate_background(frame, detections) if desaturate else []
    if shelf_segments:
        draw_all_segments(frame, shelf_segments)
    if saved:
        _restore_foreground(frame, saved)

    thickness = max(2, frame.shape[1] // 320)
    # Render secondary glows first so the strongest match's glow sits cleanly on top.
    for i in range(len(detections) - 1, -1, -1):
        det = detections[i]
        primary = i == 0
        if det.mask is not None and det.mask.size > 0:
            _draw_purple_glow(frame, det, primary, thickness)
        else:
            color = _BEST_WIRE if primary else _OTHER_WIRE
            quad = det.corners.round().astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(frame, [quad], True, color, thickness + 1, cv2.LINE_AA)

    # Draw badges strongest-first, skipping overlapping duplicate badges on adjacent facings.
    placed: list[tuple[int, int, int, int]] = []
    for i, det in enumerate(detections):
        tag = "tracked" if det.tracked else str(det.inliers)
        if det.mask is not None and det.mask.size > 0:
            x0, y0 = det.mask_origin
            _badge(frame, f"{label} [{tag}]", (max(8, x0), max(26, y0 - 12)), placed, force=i == 0)
        else:
            x0, y0 = det.corners.min(axis=0).astype(int)
            _badge(frame, f"{label} [{tag}]", (max(8, x0), max(26, y0 - 10)), placed, force=i == 0)


def draw_all_segments(frame: np.ndarray, segments: list[SegmentedProduct]) -> None:
    """Subtly outline all YOLO-segmented shelf products (optional diagnostic overlay)."""
    fh, fw = frame.shape[:2]
    for seg in segments:
        x0, y0 = seg.origin
        mh, mw = seg.mask.shape
        if x0 >= fw or y0 >= fh or x0 + mw <= 0 or y0 + mh <= 0:
            continue
        cnts, _ = cv2.findContours(seg.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        shifted = [c + np.array([[[x0, y0]]], dtype=np.int32) for c in cnts]
        cv2.drawContours(frame, shifted, -1, (145, 130, 150), 1, cv2.LINE_AA)


def _draw_purple_glow(frame: np.ndarray, det: Detection, primary: bool, thickness: int) -> None:
    assert det.mask is not None
    fh, fw = frame.shape[:2]
    x0, y0 = det.mask_origin
    mh, mw = det.mask.shape
    glow_r = max(28, round(max(fh, fw) / 32))

    rx0 = max(0, x0 - glow_r)
    ry0 = max(0, y0 - glow_r)
    rx1 = min(fw, x0 + mw + glow_r)
    ry1 = min(fh, y0 + mh + glow_r)
    rw, rh = rx1 - rx0, ry1 - ry0
    if rw < 4 or rh < 4:
        return

    sx0, sy0 = max(0, rx0 - x0), max(0, ry0 - y0)
    sx1, sy1 = min(mw, rx1 - x0), min(mh, ry1 - y0)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    dx0, dy0 = max(0, x0 - rx0), max(0, y0 - ry0)
    padded = np.zeros((rh, rw), dtype=np.uint8)
    padded[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = det.mask[sy0:sy1, sx0:sx1]

    # Third-resolution two-scale Gaussian bloom (3*sigma < glow_r so halo decays to 0 inside ROI).
    hw, hh = max(2, rw // 3), max(2, rh // 3)
    small = cv2.resize(padded, (hw, hh), interpolation=cv2.INTER_AREA).astype(np.float32) * (1.0 / 255.0)
    b_tight = cv2.GaussianBlur(small, (0, 0), max(0.9, 0.05 * glow_r))
    b_wide = cv2.GaussianBlur(small, (0, 0), max(1.8, 0.105 * glow_r))
    raw = np.clip((0.88 * b_tight + 1.08 * b_wide - 0.03) / 0.97, 0.0, 1.0)
    halo_small = np.round(255.0 * (raw**0.70)).astype(np.uint8)
    halo_u8 = cv2.resize(halo_small, (rw, rh), interpolation=cv2.INTER_LINEAR)

    lut_keep, lut_add = _LUT_PRIMARY if primary else _LUT_SECONDARY
    idx = np.where(padded > 0, np.uint32(256), halo_u8.astype(np.uint32))
    roi = frame[ry0:ry1, rx0:rx1]
    blended = (roi.astype(np.uint32) * lut_keep[idx][..., None] + lut_add[idx]) >> 8
    frame[ry0:ry1, rx0:rx1] = np.minimum(blended, 255).astype(np.uint8)

    cnts, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        offset = np.array([[[rx0, ry0]]], dtype=np.int32)
        shifted = [c + offset for c in cnts]
        c_outer = _CONTOUR_PRIMARY if primary else _CONTOUR_SECONDARY
        c_inner = _RIM_PRIMARY if primary else _RIM_SECONDARY
        cv2.drawContours(frame, shifted, -1, c_outer, thickness + 3, cv2.LINE_AA)
        cv2.drawContours(frame, shifted, -1, c_inner, max(2, thickness - 1), cv2.LINE_AA)


def draw_status(frame: np.ndarray, text: str) -> None:
    _text(frame, text, (12, 36), (255, 255, 255))


def _badge(
    frame: np.ndarray,
    text: str,
    org: tuple[int, int],
    placed: list[tuple[int, int, int, int]],
    force: bool = True,
) -> None:
    fh, fw = frame.shape[:2]
    scale = max(0.45, fw / 1350)
    thick = max(1, round(1.8 * scale))
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    pad_x, pad_y = round(8 * scale), round(6 * scale)
    x = min(max(6, org[0]), max(6, fw - tw - 2 * pad_x - 6))
    y = min(max(th + pad_y + 6, org[1]), fh - base - pad_y - 6)
    x0, y0 = x - pad_x, y - th - pad_y
    x1, y1 = min(fw - 1, x + tw + pad_x), min(fh - 1, y + base + pad_y)
    if not force and any(
        not (x1 < px0 - 6 or x0 > px1 + 6 or y1 < py0 - 4 or y0 > py1 + 4) for px0, py0, px1, py1 in placed
    ):
        return
    placed.append((x0, y0, x1, y1))
    sub = frame[y0:y1, x0:x1]
    if sub.size > 0:
        bg = np.empty_like(sub)
        bg[:] = _BADGE_BG
        cv2.addWeighted(sub, 0.22, bg, 0.78, 0.0, dst=sub)
    cv2.rectangle(frame, (x0, y0), (x1, y1), _BADGE_BORDER, max(1, thick), cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 245, 255), thick, cv2.LINE_AA)


def _text(frame: np.ndarray, text: str, org: tuple[int, int], color: tuple[int, int, int]) -> None:
    scale = frame.shape[1] / 1200
    thickness = max(1, round(2 * scale))
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
