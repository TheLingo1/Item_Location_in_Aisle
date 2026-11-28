"""Find a product in a video (or live camera) from one or more listing images.

  python find_item.py --product products/sunnyd_tangy_original/0.jpg --video test_videos/IMG_4842.MOV --show
  python find_item.py --product a.jpg --product b.jpg --video 0          # camera 0, live
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace

import cv2

from itemfinder import DEFAULT_SEG_MODEL, FinderConfig, ItemFinder, ProductSegmenter
from itemfinder.draw import draw_detections, draw_status
from itemfinder.tracker import LiveSession, SearchSession, TrackerParams
from itemfinder.video import capture_fps, iter_frames, open_capture, open_writer

_PREVIEW_HEIGHT = 960


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--product", action="append", required=True, help="product image; repeat for extra views")
    ap.add_argument("--video", required=True, help="video file, or camera index for live capture")
    ap.add_argument("--name", help="label to draw (default: product image folder name)")
    ap.add_argument("--out", help="write annotated video here (.mp4)")
    ap.add_argument("--show", action="store_true", help="preview in a window (q to quit)")
    ap.add_argument("--step", type=int, default=1, help="process every Nth frame (ignored with --track)")
    ap.add_argument(
        "--track",
        type=int,
        default=None,
        metavar="N",
        help="track found products with optical flow, running full detection every N frames "
        "(default: 1 for files, 5 live; 0 = per-frame detection only, no tracking)",
    )
    ap.add_argument(
        "--live",
        action="store_true",
        help="run detection on a background thread while tracking keeps up (default for cameras); "
        "video files are paced at their frame rate to mimic a camera",
    )
    defaults = FinderConfig()
    ap.add_argument("--min-inliers", type=int, default=defaults.geometry.min_inliers)
    ap.add_argument("--max-instances", type=int, default=defaults.max_instances)
    ap.add_argument("--frame-max-side", type=int, default=defaults.frame_max_side)
    ap.add_argument(
        "--segment-model",
        default=str(DEFAULT_SEG_MODEL),
        help="YOLO-seg ONNX model path for product silhouette highlighting (default: models/product_seg.onnx)",
    )
    ap.add_argument("--no-segment", action="store_true", help="disable product segmentation glow (draw wireframe only)")
    ap.add_argument(
        "--show-all-segments",
        action="store_true",
        help="also outline all segmented shelf products alongside the highlighted match",
    )
    args = ap.parse_args()

    config = replace(
        defaults,
        geometry=replace(defaults.geometry, min_inliers=args.min_inliers),
        max_instances=args.max_instances,
        frame_max_side=args.frame_max_side,
    )
    finder = ItemFinder(config)
    product = finder.load_product(args.product, args.name)
    print(f"{product.name}: {', '.join(f'{len(f)} ORB features' for f in product.features)}")

    segmenter = None
    if not args.no_segment:
        from pathlib import Path

        seg_path = Path(args.segment_model)
        if seg_path.is_file():
            segmenter = ProductSegmenter(seg_path)
            print(f"segmentation: {seg_path} (purple glow highlight enabled)")
        else:
            print(f"segmentation: {seg_path} not found, falling back to wireframe (run `train_seg.py all` to train)")

    live = args.live or args.video.isdigit()
    redetect = args.track if args.track is not None else (5 if live else 1)
    params = TrackerParams(redetect_every=max(1, redetect))
    if live:
        session = LiveSession(finder, product, params, segmenter=segmenter, decode_all_segments=args.show_all_segments)
    else:
        session = (
            SearchSession(finder, product, params, segmenter=segmenter, decode_all_segments=args.show_all_segments)
            if redetect
            else None
        )
    step = 1 if session else args.step
    cap = open_capture(args.video)
    fps = capture_fps(cap)
    pace = live and not args.video.isdigit()  # play files at their frame rate, like a camera would deliver them
    writer = None
    processed = hits = dropped = 0
    elapsed = 0.0
    detections = []
    clock = 0.0  # camera time consumed by processing; decode/encode of the file doesn't count
    try:
        for index, frame in iter_frames(cap, step):
            arrival = index / fps
            if pace and clock < arrival:
                time.sleep(arrival - clock)  # idle until the camera would deliver this frame
                clock = arrival
            if pace and clock > arrival + 1 / fps:
                # A camera would have moved on: skip this frame, keep showing the last result.
                dropped += 1
                dt = 0.0
            else:
                t0 = time.perf_counter()
                if session:
                    detections = session.process(frame)
                else:
                    detections = finder.detect(product, frame)
                    if segmenter is not None and (detections or args.show_all_segments):
                        segmenter.attach(frame, detections, args.show_all_segments)
                dt = time.perf_counter() - t0
                elapsed += dt
                clock += dt
                processed += 1
                hits += bool(detections)
            if detections:
                best = detections[0]
                x, y = best.center
                how = "tracked" if best.tracked else f"{best.inliers} inliers"
                print(f"frame {index:5d}: {len(detections)} found, best ({how}) at ({x:.0f}, {y:.0f})")

            if args.out or args.show:
                segs = (
                    (session.last_segments if session else (segmenter.last_segments if segmenter else []))
                    if args.show_all_segments
                    else None
                )
                draw_detections(frame, detections, product.name, shelf_segments=segs)
                draw_status(frame, f"frame {index}  {1000 * dt:.0f} ms  {'FOUND' if detections else 'searching'}")
            if args.out:
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = open_writer(args.out, fps / step, (w, h))
                writer.write(frame)
            if args.show:
                h, w = frame.shape[:2]
                preview = cv2.resize(frame, (round(w * _PREVIEW_HEIGHT / h), _PREVIEW_HEIGHT))
                cv2.imshow("itemfinder", preview)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        if isinstance(session, LiveSession):
            session.close()
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    if processed:
        print(
            f"\n{hits}/{processed} frames with a detection ({100 * hits / processed:.0f}%), "
            f"{1000 * elapsed / processed:.0f} ms/frame" + (f", {dropped} frames dropped to keep real time" if pace else "")
        )
    if args.out:
        print(f"annotated video: {args.out}")


if __name__ == "__main__":
    main()
