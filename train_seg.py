"""Build an individual-product segmentation dataset from aisle videos and train YOLO-Nano-Seg.

Workflow:
  1. `build`: samples sharp frames from shelf videos, detects individual retail packages
     with open-vocabulary YOLO-World, refines pixel-accurate silhouettes with MobileSAM,
     and writes a train/val/test YOLO instance-segmentation dataset (`0: product`).
  2. `train`: fine-tunes `yolo11n-seg` on the dataset, evaluates on the held-out `test`
     split, and exports `models/product_seg.pt` and `models/product_seg.onnx`.
  3. `all`: runs `build` followed by `train`.

Examples:
  .venv/bin/python train_seg.py all
  .venv/bin/python train_seg.py build --videos test_videos/*.MOV --frames-per-video 16
  .venv/bin/python train_seg.py train --data seg_dataset/dataset.yaml --epochs 25
"""

from __future__ import annotations

import argparse
import glob
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

from itemfinder.models import MODELS_DIR
from itemfinder.video import open_capture

FOUNDATION_DIR = MODELS_DIR / "foundation"
DEFAULT_DATASET = Path("seg_dataset")
DEFAULT_PT = MODELS_DIR / "product_seg.pt"
DEFAULT_ONNX = MODELS_DIR / "product_seg.onnx"

# Concrete retail packaging nouns avoid open-vocabulary CLIP ambiguity (e.g. bare "can").
RETAIL_PROMPTS = [
    "tin can",
    "soup can",
    "cardboard box",
    "cracker box",
    "snack box",
    "bottle",
    "spice jar",
    "plastic jug",
    "carton",
    "plastic bucket",
    "noodle bowl",
    "food pouch",
]


def _sharpness(frame_bgr: np.ndarray) -> float:
    h, w = frame_bgr.shape[:2]
    s = 480.0 / max(h, w)
    small = cv2.resize(frame_bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def sample_sharp_frames(video_path: Path, count: int, window: int = 4) -> list[tuple[int, np.ndarray]]:
    """Sample `count` evenly spaced windows across `video_path`, keeping the sharpest frame in each."""
    cap = open_capture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []
    n = min(count, total)
    anchors = np.linspace(0, max(0, total - 1), n, dtype=int)
    picked: list[tuple[int, np.ndarray]] = []
    seen: set[int] = set()
    for anchor in anchors:
        lo = max(0, int(anchor) - window // 2)
        hi = min(total - 1, lo + window)
        cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
        best_idx = -1
        best_score = -1.0
        best_frame: np.ndarray | None = None
        for idx in range(lo, hi + 1):
            ok, frame = cap.read()
            if not ok:
                break
            if idx in seen:
                continue
            sc = _sharpness(frame)
            if sc > best_score:
                best_score, best_idx, best_frame = sc, idx, frame
        if best_frame is not None and best_idx not in seen:
            seen.add(best_idx)
            picked.append((best_idx, best_frame))
    cap.release()
    return picked


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / max(ua, 1e-6))


def _filter_product_boxes(boxes: np.ndarray, h: int, w: int) -> np.ndarray:
    """Keep single-product boxes; drop price tags, shelf strips, and multi-product union boxes."""
    if len(boxes) == 0:
        return boxes
    bw = boxes[:, 2] - boxes[:, 0]
    bh = boxes[:, 3] - boxes[:, 1]
    areas = bw * bh
    frame_area = float(h * w)
    keep = (
        (areas >= 0.0008 * frame_area)
        & (areas <= 0.30 * frame_area)
        & (bw / np.maximum(bh, 1.0) < 3.2)
        & (bh / np.maximum(bw, 1.0) < 5.0)
    )
    boxes = boxes[keep]
    if len(boxes) <= 1:
        return boxes

    # Drop composite boxes that enclose >= 2 distinct smaller product boxes.
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order = np.argsort(areas)
    boxes = boxes[order]
    areas = areas[order]
    single = np.ones(len(boxes), dtype=bool)
    for i in range(len(boxes)):
        bi, ai = boxes[i], areas[i]
        inside: list[np.ndarray] = []
        for j in range(i):
            if not single[j] or areas[j] > 0.68 * ai:
                continue
            bj = boxes[j]
            ix1, iy1 = max(bi[0], bj[0]), max(bi[1], bj[1])
            ix2, iy2 = min(bi[2], bj[2]), min(bi[3], bj[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter / max(areas[j], 1e-6) >= 0.80:
                if all(_box_iou(bj, prev) < 0.25 for prev in inside):
                    inside.append(bj)
                    if len(inside) >= 2:
                        single[i] = False
                        break
    return boxes[single]


def _clean_instance_masks(masks: np.ndarray, h: int, w: int) -> list[np.ndarray]:
    """Clean, filter, and deduplicate binary `(H, W)` product masks."""
    frame_area = float(h * w)
    cleaned: list[tuple[int, np.ndarray]] = []
    for raw in masks:
        m = (raw > 0.5).astype(np.uint8)
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        area = int(m.sum())
        if area < max(160, int(0.0007 * frame_area)) or area > int(0.30 * frame_area):
            continue
        # Keep largest connected component so stray speckles don't corrupt polygon contours.
        n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n_comp <= 1:
            continue
        best_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        comp_area = int(stats[best_lbl, cv2.CC_STAT_AREA])
        bw = stats[best_lbl, cv2.CC_STAT_WIDTH]
        bh = stats[best_lbl, cv2.CC_STAT_HEIGHT]
        if comp_area < max(160, int(0.0007 * frame_area)):
            continue
        if comp_area / max(1, bw * bh) < 0.36:
            continue
        cleaned.append((comp_area, labels == best_lbl))

    # Smaller / tighter masks claim pixels first so union leaks don't swallow neighbours.
    cleaned.sort(key=lambda item: item[0])
    claimed = np.zeros((h, w), dtype=bool)
    kept: list[np.ndarray] = []
    for orig_area, m_bool in cleaned:
        unclaimed = m_bool & ~claimed
        rem_area = int(unclaimed.sum())
        if rem_area < 0.60 * orig_area:
            continue
        claimed |= unclaimed
        kept.append(unclaimed)
    return kept


def _mask_to_yolo_line(mask_bool: np.ndarray) -> str | None:
    h, w = mask_bool.shape
    cnts, _ = cv2.findContours(mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 120:
        return None
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.0025 * peri, True).reshape(-1, 2)
    if len(approx) < 3:
        approx = c.reshape(-1, 2)
    if len(approx) < 3:
        return None
    xs = np.clip(approx[:, 0] / w, 0.0, 1.0)
    ys = np.clip(approx[:, 1] / h, 0.0, 1.0)
    coords = " ".join(f"{x:.5f} {y:.5f}" for x, y in zip(xs, ys))
    return f"0 {coords}"


def _write_sample(img_dir: Path, lbl_dir: Path, stem: str, image: np.ndarray, masks: list[np.ndarray]) -> int:
    lines = [ln for m in masks if (ln := _mask_to_yolo_line(m)) is not None]
    if not lines:
        return 0
    cv2.imwrite(str(img_dir / f"{stem}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n")
    return len(lines)


def _make_zoom_crop(
    image: np.ndarray, masks: list[np.ndarray], rng: np.random.Generator, crop_size: int = 640
) -> tuple[np.ndarray, list[np.ndarray]] | None:
    """Create a native-resolution shelf crop so YOLO-nano learns small/close-up items too."""
    h, w = image.shape[:2]
    if min(h, w) <= crop_size or len(masks) < 4:
        return None
    # Center crop on a random product instance so every crop has dense shelf supervision.
    target = masks[int(rng.integers(0, len(masks)))]
    ys, xs = np.nonzero(target)
    cy, cx = int(ys.mean()), int(xs.mean())
    x0 = int(np.clip(cx - crop_size // 2 + int(rng.integers(-80, 81)), 0, w - crop_size))
    y0 = int(np.clip(cy - crop_size // 2 + int(rng.integers(-80, 81)), 0, h - crop_size))
    x1, y1 = x0 + crop_size, y0 + crop_size
    crop_img = image[y0:y1, x0:x1]
    crop_masks: list[np.ndarray] = []
    for m in masks:
        sub = m[y0:y1, x0:x1]
        sub_area = int(sub.sum())
        if sub_area >= 160 and sub_area >= 0.45 * int(m.sum()):
            crop_masks.append(sub)
    if len(crop_masks) < 2:
        return None
    return crop_img, crop_masks


def _render_preview(image: np.ndarray, masks: list[np.ndarray], seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vis = image.copy()
    for m in masks:
        color = rng.integers(65, 255, size=3, dtype=np.uint8)
        vis[m] = (0.45 * image[m] + 0.55 * color).astype(np.uint8)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, color.tolist(), 2, cv2.LINE_AA)
    h, w = vis.shape[:2]
    s = 720.0 / h
    return cv2.resize(vis, (round(w * s), 720))


def build_dataset(video_paths: list[Path], out_dir: Path, frames_per_video: int = 16) -> Path:
    from ultralytics import SAM, YOLOWorld

    FOUNDATION_DIR.mkdir(parents=True, exist_ok=True)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for split in ("train", "val", "test"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)

    det_model = YOLOWorld(str(FOUNDATION_DIR / "yolov8m-worldv2.pt"))
    det_model.set_classes(RETAIL_PROMPTS)
    sam_model = SAM(str(FOUNDATION_DIR / "mobile_sam.pt"))

    rng = np.random.default_rng(42)
    stats = {"train": [0, 0], "val": [0, 0], "test": [0, 0]}

    for vpath in sorted(video_paths):
        sampled = sample_sharp_frames(vpath, frames_per_video)
        n = len(sampled)
        if n == 0:
            continue
        # Contiguous temporal split per video (70% train, 15% val, 15% test) avoids adjacent-frame leakage.
        n_val = max(1, round(0.15 * n)) if n >= 3 else 0
        n_test = max(1, round(0.15 * n)) if n >= 4 else 0
        n_train = n - n_val - n_test

        vstem = vpath.stem
        v_instances = 0
        for i, (fidx, frame) in enumerate(sampled):
            split = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
            h, w = frame.shape[:2]
            res = det_model.predict(
                frame, imgsz=1280, conf=0.03, iou=0.45, agnostic_nms=True, max_det=180, device="cpu", verbose=False
            )[0]
            boxes = _filter_product_boxes(res.boxes.xyxy.cpu().numpy(), h, w)
            if len(boxes) == 0:
                continue
            sam_res = sam_model.predict(frame, bboxes=boxes.tolist(), device="cpu", verbose=False)[0]
            if sam_res.masks is None:
                continue
            masks = _clean_instance_masks(sam_res.masks.data.cpu().numpy(), h, w)
            if not masks:
                continue

            stem = f"{vstem}_f{fidx:04d}"
            written = _write_sample(out_dir / "images" / split, out_dir / "labels" / split, stem, frame, masks)
            if written:
                stats[split][0] += 1
                stats[split][1] += written
                v_instances += written
                if i in (0, n // 2):
                    cv2.imwrite(
                        str(preview_dir / f"{stem}__{split}.jpg"),
                        _render_preview(frame, masks, seed=fidx),
                        [cv2.IMWRITE_JPEG_QUALITY, 88],
                    )
            if split == "train":
                zoom = _make_zoom_crop(frame, masks, rng, crop_size=640)
                if zoom is not None:
                    z_written = _write_sample(
                        out_dir / "images" / "train", out_dir / "labels" / "train", f"{stem}_zoom", zoom[0], zoom[1]
                    )
                    if z_written:
                        stats["train"][0] += 1
                        stats["train"][1] += z_written
        print(f"{vpath.name}: {n} frames -> {v_instances} segmented product instances")

    yaml_path = out_dir / "dataset.yaml"
    cfg = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "product"},
    }
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    (out_dir / "stats.json").write_text(
        json.dumps(
            {k: {"images": v[0], "instances": v[1]} for k, v in stats.items()},
            indent=2,
        )
        + "\n"
    )
    print(
        f"Dataset ready at {yaml_path}: "
        + ", ".join(f"{k}={v[0]} imgs ({v[1]} products)" for k, v in stats.items())
    )
    return yaml_path


def train_model(
    data_yaml: Path,
    epochs: int = 20,
    imgsz: int = 640,
    batch: int = 4,
    device: str | None = None,
    resume: bool = False,
) -> tuple[Path, Path]:
    import torch
    from ultralytics import YOLO

    FOUNDATION_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else ("0" if torch.cuda.is_available() else "cpu")

    last_ckpt = Path("runs/segment/product_yolo11n_seg/weights/last.pt")
    if resume and last_ckpt.is_file():
        model = YOLO(str(last_ckpt))
        results = model.train(resume=True)
    else:
        base_weights = FOUNDATION_DIR / "yolo11n-seg.pt"
        model = YOLO(str(base_weights))
        results = model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=device,
            workers=0,
            deterministic=False,
            single_cls=True,
            overlap_mask=True,
            mask_ratio=4,
            mosaic=0.0,
            scale=0.5,
            project=str(Path("runs/segment").resolve()),
            name="product_yolo11n_seg",
            exist_ok=True,
            verbose=True,
        )

    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.is_file():
        best_pt = save_dir / "weights" / "last.pt"
    shutil.copy2(best_pt, DEFAULT_PT)

    # Evaluate on held-out test split (Project Proposal Section 4).
    best_model = YOLO(str(DEFAULT_PT))
    metrics = best_model.val(data=str(data_yaml), split="test", imgsz=imgsz, device=device, verbose=False)
    summary = {
        "box_precision": round(float(metrics.box.mp), 4),
        "box_recall": round(float(metrics.box.mr), 4),
        "box_mAP50": round(float(metrics.box.map50), 4),
        "box_mAP50_95": round(float(metrics.box.map), 4),
        "mask_precision": round(float(metrics.seg.mp), 4),
        "mask_recall": round(float(metrics.seg.mr), 4),
        "mask_mAP50": round(float(metrics.seg.map50), 4),
        "mask_mAP50_95": round(float(metrics.seg.map), 4),
    }
    (MODELS_DIR / "product_seg_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Held-out test split metrics:", json.dumps(summary))

    exported = Path(best_model.export(format="onnx", imgsz=imgsz, simplify=False))
    if exported.resolve() != DEFAULT_ONNX.resolve():
        shutil.move(str(exported), str(DEFAULT_ONNX))
    print(f"Saved weights: {DEFAULT_PT} and {DEFAULT_ONNX}")
    return DEFAULT_PT, DEFAULT_ONNX


def _resolve_videos(patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pat in patterns:
        expanded = [Path(p) for p in glob.glob(pat)] if any(ch in pat for ch in "*?[") else [Path(pat)]
        for p in expanded:
            if p.is_dir():
                paths.extend(sorted(v for v in p.iterdir() if v.suffix.lower() in {".mov", ".mp4", ".avi", ".mkv"}))
            elif p.is_file():
                paths.append(p)
    return sorted(dict.fromkeys(paths))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="auto-segment individual products in aisle videos into a YOLO-seg dataset")
    b.add_argument("--videos", nargs="+", default=["test_videos"], help="video files, globs, or directories")
    b.add_argument("--out", type=Path, default=DEFAULT_DATASET, help="output dataset directory")
    b.add_argument("--frames-per-video", type=int, default=16, help="sharp frames sampled per video")

    t = sub.add_parser("train", help="fine-tune yolo11n-seg and export models/product_seg.{pt,onnx}")
    t.add_argument("--data", type=Path, default=DEFAULT_DATASET / "dataset.yaml")
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--imgsz", type=int, default=640)
    t.add_argument("--batch", type=int, default=4)
    t.add_argument("--device", default=None)
    t.add_argument("--resume", action="store_true", help="resume interrupted training from last.pt")

    a = sub.add_parser("all", help="build dataset from videos, train yolo11n-seg, evaluate test split, export ONNX")
    a.add_argument("--videos", nargs="+", default=["test_videos"])
    a.add_argument("--out", type=Path, default=DEFAULT_DATASET)
    a.add_argument("--frames-per-video", type=int, default=16)
    a.add_argument("--epochs", type=int, default=20)
    a.add_argument("--imgsz", type=int, default=640)
    a.add_argument("--batch", type=int, default=4)
    a.add_argument("--device", default=None)

    args = ap.parse_args()
    if args.cmd in ("build", "all"):
        videos = _resolve_videos(args.videos)
        if not videos:
            raise SystemExit(f"No video files found for: {args.videos}")
        yaml_path = build_dataset(videos, args.out, args.frames_per_video)
        if args.cmd == "build":
            return
        train_model(yaml_path, args.epochs, args.imgsz, args.batch, args.device)
    elif args.cmd == "train":
        train_model(args.data, args.epochs, args.imgsz, args.batch, args.device, args.resume)


if __name__ == "__main__":
    main()
