"""Overlay rendering for detections."""

from __future__ import annotations

import cv2
import numpy as np

from .geometry import Detection

_BEST_WIRE = (245, 75, 215)
_OTHER_WIRE = (225, 110, 195)

# Non-highlighted scene luminance scale after greyscale conversion (< 1.0 dims bright white shelves slightly).
_BG_LUMA_SCALE = 0.82


def desaturate_background(frame: np.ndarray, detections: list[Detection]) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """Convert `frame` in place to dimmed greyscale while saving vivid original crops for `detections`."""
    fh, fw = frame.shape[:2]
    saved: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    for det in detections:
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
) -> None:
    """Desaturate non-target regions and outline each detection."""
    saved = desaturate_background(frame, detections) if desaturate else []
    if saved:
        _restore_foreground(frame, saved)

    thickness = max(2, frame.shape[1] // 320)
    for i, det in enumerate(detections):
        color = _BEST_WIRE if i == 0 else _OTHER_WIRE
        quad = det.corners.round().astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(frame, [quad], True, color, thickness + 1, cv2.LINE_AA)

    placed: list[tuple[int, int, int, int]] = []
    for i, det in enumerate(detections):
        x0, y0 = det.corners.min(axis=0)
        _badge(frame, f"{label} [{det.inliers}]", (max(8, int(x0)), max(26, int(y0) - 12)), placed, force=i == 0)


def draw_status(frame: np.ndarray, text: str) -> None:
    _text(frame, text, (12, 36), (255, 255, 255))


def _badge(
    frame: np.ndarray,
    text: str,
    org: tuple[int, int],
    placed: list[tuple[int, int, int, int]],
    force: bool = False,
) -> None:
    fh, fw = frame.shape[:2]
    scale = max(0.5, fw / 1600)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x, y = org
    box = (x, y - th - 8, x + tw + 12, y + 6)
    if not force:
        for bx0, by0, bx1, by1 in placed:
            if x < bx1 and box[2] > bx0 and y - th - 8 < by1 and box[3] > by0:
                return
    placed.append(box)
    cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (40, 40, 40), -1)
    cv2.putText(frame, text, (x + 6, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)


def _text(frame: np.ndarray, text: str, org: tuple[int, int], color: tuple[int, int, int]) -> None:
    scale = frame.shape[1] / 1200
    thick = max(2, int(3 * scale))
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
