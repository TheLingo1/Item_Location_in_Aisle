"""YOLO-Nano product instance segmentation and detection-to-mask association.

Segments individual products on a shelf using an exported `yolo11n-seg` ONNX model
(`models/product_seg.onnx`, accelerated via CoreML / ONNX Runtime when available) and
matches each geometric `Detection` to its segmented product silhouette.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .geometry import Detection
from .models import MODELS_DIR

DEFAULT_SEG_MODEL = MODELS_DIR / "product_seg.onnx"


@dataclass(frozen=True)
class SegmentParams:
    conf_threshold: float = 0.22
    iou_threshold: float = 0.50
    # When detections are compact and fit inside a local shelf neighbourhood, crop around
    # them at native 1080p resolution so small jars/cans get ~3x finer mask prototypes.
    zoom_below_px: float = 340.0
    zoom_window: int = 704
    fallback_to_quad: bool = True


@dataclass
class SegmentedProduct:
    box: np.ndarray  # (4,) float32: x1, y1, x2, y2 in frame coordinates
    score: float
    mask: np.ndarray  # (mh, mw) uint8 (0 or 255) inside `(origin[0]..origin[0]+mw, origin[1]..origin[1]+mh)`
    origin: tuple[int, int]  # (x0, y0) in frame pixels

    @property
    def area(self) -> int:
        return int(np.count_nonzero(self.mask))

    def contains(self, x: float, y: float) -> bool:
        x0, y0 = self.origin
        mh, mw = self.mask.shape
        ix, iy = int(round(x)) - x0, int(round(y)) - y0
        return 0 <= ix < mw and 0 <= iy < mh and self.mask[iy, ix] > 0


class ProductSegmenter:
    """Runs `yolo11n-seg` ONNX to segment individual shelf products and attach masks to detections."""

    def __init__(self, model_path: str | Path = DEFAULT_SEG_MODEL, params: SegmentParams = SegmentParams()):
        import onnxruntime as ort

        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Segmentation model not found at {self.model_path}. "
                "Run `.venv/bin/python train_seg.py all` to build the dataset and train it."
            )
        self.params = params
        opts = ort.SessionOptions()
        opts.log_severity_level = 3  # suppress CoreML partition info chatter
        avail = ort.get_available_providers()
        providers = [p for p in ("CoreMLExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        self._session = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=providers or None)
        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        shape = inp.shape
        self.imgsz = int(shape[2]) if isinstance(shape[2], int) else 640
        # Reusable letterbox canvas avoids allocating a 640x640x3 buffer every call.
        self._canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        self.last_segments: list[SegmentedProduct] = []

    def segment_frame(self, frame_bgr: np.ndarray) -> list[SegmentedProduct]:
        """Segment all visible individual shelf products across the entire frame."""
        h, w = frame_bgr.shape[:2]
        boxes, scores, coeffs, protos, r, pad_x, pad_y = self._infer_raw(frame_bgr)
        segs = [
            seg
            for i in range(len(boxes))
            if (seg := self._decode_one(boxes[i], float(scores[i]), coeffs[i], protos, r, pad_x, pad_y, (0, 0), (w, h)))
            is not None
        ]
        self.last_segments = segs
        return segs

    def attach(
        self, frame_bgr: np.ndarray, detections: list[Detection], decode_all: bool = False
    ) -> list[SegmentedProduct]:
        """Segment shelf products and attach the best matching product mask to each `Detection`."""
        if not detections and not decode_all:
            self.last_segments = []
            return []

        fh, fw = frame_bgr.shape[:2]
        roi_offset = (0, 0)
        source = frame_bgr

        # If detections are small (e.g. spice bottles or distant boxes) and sit within one shelf
        # neighbourhood, run YOLO-seg on that high-res window so neighboring items are segmented
        # at ~2.5-3x finer resolution for the exact same single forward-pass cost.
        if detections and not decode_all:
            all_pts = np.concatenate([d.corners for d in detections], axis=0)
            dx0, dy0 = all_pts.min(axis=0)
            dx1, dy1 = all_pts.max(axis=0)
            max_det_side = max(
                max(float(np.ptp(d.corners[:, 0])), float(np.ptp(d.corners[:, 1]))) for d in detections
            )
            win = self.params.zoom_window
            if (
                max_det_side < self.params.zoom_below_px
                and (dx1 - dx0) <= 0.72 * win
                and (dy1 - dy0) <= 0.72 * win
                and max(fw, fh) > win
            ):
                win_w, win_h = min(fw, win), min(fh, win)
                cx, cy = 0.5 * (dx0 + dx1), 0.5 * (dy0 + dy1)
                rx0 = int(np.clip(round(cx - 0.5 * win_w), 0, fw - win_w))
                ry0 = int(np.clip(round(cy - 0.5 * win_h), 0, fh - win_h))
                source = frame_bgr[ry0 : ry0 + win_h, rx0 : rx0 + win_w]
                roi_offset = (rx0, ry0)

        boxes, scores, coeffs, protos, r, pad_x, pad_y = self._infer_raw(source)
        if len(boxes) == 0:
            self.last_segments = []
            if self.params.fallback_to_quad:
                for det in detections:
                    _apply_quad_fallback(det, (fw, fh))
            return []

        # Map predicted boxes to full-frame coordinates first so we only decode masks near detections.
        ox, oy = roi_offset
        fboxes = np.empty_like(boxes)
        fboxes[:, 0] = np.clip((boxes[:, 0] - pad_x) / r + ox, 0, fw)
        fboxes[:, 1] = np.clip((boxes[:, 1] - pad_y) / r + oy, 0, fh)
        fboxes[:, 2] = np.clip((boxes[:, 2] - pad_x) / r + ox, 0, fw)
        fboxes[:, 3] = np.clip((boxes[:, 3] - pad_y) / r + oy, 0, fh)

        if decode_all:
            need = np.ones(len(boxes), dtype=bool)
        else:
            need = np.zeros(len(boxes), dtype=bool)
            for det in detections:
                qx0, qy0 = det.corners.min(axis=0)
                qx1, qy1 = det.corners.max(axis=0)
                mx, my = 0.35 * (qx1 - qx0) + 12.0, 0.35 * (qy1 - qy0) + 12.0
                hit = (
                    (fboxes[:, 2] >= qx0 - mx)
                    & (fboxes[:, 0] <= qx1 + mx)
                    & (fboxes[:, 3] >= qy0 - my)
                    & (fboxes[:, 1] <= qy1 + my)
                )
                need |= hit

        candidates: list[SegmentedProduct] = []
        for i in np.flatnonzero(need):
            seg = self._decode_one(
                boxes[i], float(scores[i]), coeffs[i], protos, r, pad_x, pad_y, roi_offset, (fw, fh)
            )
            if seg is not None:
                candidates.append(seg)

        self.last_segments = candidates
        associate_detections(detections, candidates, (fw, fh), self.params.fallback_to_quad)
        return candidates

    def _infer_raw(
        self, image_bgr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int, int]:
        h, w = image_bgr.shape[:2]
        s = self.imgsz
        r = min(s / h, s / w)
        nw, nh = max(1, round(w * r)), max(1, round(h * r))
        pad_x, pad_y = (s - nw) // 2, (s - nh) // 2

        self._canvas.fill(114)
        resized = image_bgr if (nw == w and nh == h) else cv2.resize(image_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        self._canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
        blob = cv2.dnn.blobFromImage(self._canvas, 1.0 / 255.0, (s, s), swapRB=True, crop=False)
        outs = self._session.run(None, {self._input_name: blob})

        pred_out = outs[0] if outs[0].ndim == 3 else outs[1]
        proto_out = outs[1] if outs[0].ndim == 3 else outs[0]
        pred = pred_out[0]  # (4 + nc + 32, N)
        protos = proto_out[0]  # (32, proto_h, proto_w)

        nc = pred.shape[0] - 36
        scores = pred[4] if nc == 1 else pred[4 : 4 + nc].max(axis=0)
        keep = scores >= self.params.conf_threshold
        if not np.any(keep):
            empty = np.empty((0, 4), np.float32)
            return empty, np.empty(0, np.float32), np.empty((0, 32), np.float32), protos, r, pad_x, pad_y

        sub = pred[:, keep]
        sc = scores[keep].astype(np.float32)
        cx, cy, bw, bh = sub[0], sub[1], sub[2], sub[3]
        x1 = cx - 0.5 * bw
        y1 = cy - 0.5 * bh
        xywh = np.column_stack([x1, y1, bw, bh]).tolist()
        nms_idx = cv2.dnn.NMSBoxes(xywh, sc.tolist(), self.params.conf_threshold, self.params.iou_threshold)
        if len(nms_idx) == 0:
            empty = np.empty((0, 4), np.float32)
            return empty, np.empty(0, np.float32), np.empty((0, 32), np.float32), protos, r, pad_x, pad_y

        sel = np.asarray(nms_idx, dtype=np.int32).ravel()
        boxes = np.column_stack([x1[sel], y1[sel], (cx + 0.5 * bw)[sel], (cy + 0.5 * bh)[sel]]).astype(np.float32)
        coeffs = sub[4 + nc :, sel].T.astype(np.float32)
        return boxes, sc[sel], coeffs, protos, r, pad_x, pad_y

    def _decode_one(
        self,
        lbox: np.ndarray,
        score: float,
        coeff: np.ndarray,
        protos: np.ndarray,
        r: float,
        pad_x: int,
        pad_y: int,
        roi_offset: tuple[int, int],
        frame_size: tuple[int, int],
    ) -> SegmentedProduct | None:
        fw, fh = frame_size
        ox, oy = roi_offset
        fx0 = max(0, int(np.floor((float(lbox[0]) - pad_x) / r)) + ox)
        fy0 = max(0, int(np.floor((float(lbox[1]) - pad_y) / r)) + oy)
        fx1 = min(fw, int(np.ceil((float(lbox[2]) - pad_x) / r)) + ox)
        fy1 = min(fh, int(np.ceil((float(lbox[3]) - pad_y) / r)) + oy)
        mw, mh = fx1 - fx0, fy1 - fy0
        if mw < 8 or mh < 8:
            return None

        ph, pw = protos.shape[1:]
        sp = pw / float(self.imgsz)
        px0 = max(0, int(np.floor(float(lbox[0]) * sp)) - 2)
        py0 = max(0, int(np.floor(float(lbox[1]) * sp)) - 2)
        px1 = min(pw, int(np.ceil(float(lbox[2]) * sp)) + 2)
        py1 = min(ph, int(np.ceil(float(lbox[3]) * sp)) + 2)
        if px1 <= px0 or py1 <= py0:
            return None

        sub_proto = protos[:, py0:py1, px0:px1]
        logits = (coeff @ sub_proto.reshape(32, -1)).reshape(py1 - py0, px1 - px0)

        # Bilinearly sample continuous logits at exact frame pixel locations before thresholding (> 0 == sigmoid > 0.5).
        a = r * sp
        tx = ((fx0 - ox) * r + pad_x + 0.5) * sp - 0.5 - px0
        ty = ((fy0 - oy) * r + pad_y + 0.5) * sp - 0.5 - py0
        m_inv = np.array([[a, 0.0, tx], [0.0, a, ty]], dtype=np.float32)
        up = cv2.warpAffine(
            logits, m_inv, (mw, mh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=-10.0
        )
        raw_mask = (up > 0.0).astype(np.uint8) * 255
        if np.count_nonzero(raw_mask) < 48:
            return None

        # Keep main connected component so neighbouring shelf bleed at box corners is stripped cleanly.
        n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(raw_mask, connectivity=8)
        if n_comp > 2:
            best_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            raw_mask = np.where(labels == best_lbl, np.uint8(255), np.uint8(0))

        ys, xs = np.nonzero(raw_mask)
        if len(xs) < 32:
            return None
        tx0, ty0, tx1, ty1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        tight = raw_mask[ty0:ty1, tx0:tx1]
        fbox = np.array([fx0 + tx0, fy0 + ty0, fx0 + tx1, fy0 + ty1], dtype=np.float32)
        return SegmentedProduct(fbox, score, tight, (fx0 + tx0, fy0 + ty0))


def associate_detections(
    detections: list[Detection],
    segments: list[SegmentedProduct],
    frame_size: tuple[int, int],
    fallback_to_quad: bool = True,
) -> None:
    """Match each geometric `Detection` to its best segmented shelf product instance in place."""
    fw, fh = frame_size
    used: set[int] = set()

    for det in detections:
        pts = det.corners
        qx0 = max(0, int(np.floor(pts[:, 0].min())))
        qy0 = max(0, int(np.floor(pts[:, 1].min())))
        qx1 = min(fw, int(np.ceil(pts[:, 0].max())))
        qy1 = min(fh, int(np.ceil(pts[:, 1].max())))
        qw, qh = qx1 - qx0, qy1 - qy0
        if qw < 4 or qh < 4:
            continue

        q_mask = np.zeros((qh, qw), dtype=np.uint8)
        cv2.fillConvexPoly(q_mask, np.round(pts - np.array([qx0, qy0], np.float32)).astype(np.int32), 255)
        q_area = float(np.count_nonzero(q_mask))
        if q_area < 16.0:
            continue
        cx, cy = det.center

        best_idx = -1
        best_score = -1.0
        for idx, seg in enumerate(segments):
            if idx in used:
                continue
            sx0, sy0 = seg.origin
            sh, sw = seg.mask.shape
            sx1, sy1 = sx0 + sw, sy0 + sh

            # Bounding-box overlap precheck.
            ix0, iy0 = max(qx0, sx0), max(qy0, sy0)
            ix1, iy1 = min(qx1, sx1), min(qy1, sy1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue

            # Guard against picking merged multi-product blobs or tiny price-tag fragments.
            s_area = float(seg.area)
            if s_area < 0.25 * q_area or s_area > 3.2 * q_area:
                continue
            if sw > 1.80 * qw or sh > 2.35 * qh:
                continue

            q_sub = q_mask[iy0 - qy0 : iy1 - qy0, ix0 - qx0 : ix1 - qx0]
            s_sub = seg.mask[iy0 - sy0 : iy1 - sy0, ix0 - sx0 : ix1 - sx0]
            inter = float(np.count_nonzero(q_sub & s_sub))
            if inter <= 0.0:
                continue

            iou = inter / max(q_area + s_area - inter, 1.0)
            det_cov = inter / q_area
            seg_cov = inter / s_area
            if iou < 0.22 and not (det_cov >= 0.55 and seg_cov >= 0.30):
                continue

            score = (
                0.55 * iou
                + 0.35 * det_cov
                + 0.10 * seg_cov
                + (0.12 if seg.contains(cx, cy) else 0.0)
                + 0.04 * seg.score
            )
            if score > best_score:
                best_score, best_idx = score, idx

        if best_idx >= 0:
            used.add(best_idx)
            chosen = segments[best_idx]
            det.mask = chosen.mask
            det.mask_origin = chosen.origin
            det.segmented = True
        elif fallback_to_quad:
            _apply_quad_fallback(det, frame_size)


def _apply_quad_fallback(det: Detection, frame_size: tuple[int, int]) -> None:
    fw, fh = frame_size
    pts = det.corners
    x0 = max(0, int(np.floor(pts[:, 0].min())))
    y0 = max(0, int(np.floor(pts[:, 1].min())))
    x1 = min(fw, int(np.ceil(pts[:, 0].max())))
    y1 = min(fh, int(np.ceil(pts[:, 1].max())))
    if x1 <= x0 or y1 <= y0:
        return
    m = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillConvexPoly(m, np.round(pts - np.array([x0, y0], np.float32)).astype(np.int32), 255)
    det.mask = m
    det.mask_origin = (x0, y0)
    det.segmented = False


def warp_detection(det: Detection, H: np.ndarray, frame_size: tuple[int, int], tracked: bool | None = None) -> Detection:
    """Warp `det.corners` and cropped `det.mask` by full-frame 3x3 homography `H`."""
    corners = cv2.perspectiveTransform(det.corners.reshape(-1, 1, 2).astype(np.float64), H).reshape(4, 2).astype(np.float32)
    new_tracked = det.tracked if tracked is None else tracked
    if det.mask is None:
        return dataclasses.replace(det, corners=corners, tracked=new_tracked)

    fw, fh = frame_size
    x0, y0 = det.mask_origin
    mh, mw = det.mask.shape
    box_pts = np.float64([[x0, y0], [x0 + mw, y0], [x0 + mw, y0 + mh], [x0, y0 + mh]]).reshape(-1, 1, 2)
    dst_pts = cv2.perspectiveTransform(box_pts, H).reshape(4, 2)
    if not np.isfinite(dst_pts).all():
        return dataclasses.replace(det, corners=corners, tracked=new_tracked, mask=None)

    nx0 = max(0, int(np.floor(dst_pts[:, 0].min())))
    ny0 = max(0, int(np.floor(dst_pts[:, 1].min())))
    nx1 = min(fw, int(np.ceil(dst_pts[:, 0].max())))
    ny1 = min(fh, int(np.ceil(dst_pts[:, 1].max())))
    nw, nh = nx1 - nx0, ny1 - ny0
    if nw < 4 or nh < 4 or nw > fw or nh > fh:
        return dataclasses.replace(det, corners=corners, tracked=new_tracked, mask=None)

    t_src = np.array([[1.0, 0.0, float(x0)], [0.0, 1.0, float(y0)], [0.0, 0.0, 1.0]])
    t_dst = np.array([[1.0, 0.0, -float(nx0)], [0.0, 1.0, -float(ny0)], [0.0, 0.0, 1.0]])
    m_local = t_dst @ H @ t_src
    warped = cv2.warpPerspective(det.mask, m_local, (nw, nh), flags=cv2.INTER_LINEAR)
    mask_bin = np.where(warped >= 127, np.uint8(255), np.uint8(0))
    return dataclasses.replace(det, corners=corners, tracked=new_tracked, mask=mask_bin, mask_origin=(nx0, ny0))
