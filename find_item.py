"""Find a product in a video (or live camera) from one or more listing images.

  python find_item.py --product products/sunnyd_tangy_original/0.jpg --video test_videos/IMG_4842.MOV --show
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace

import cv2

from itemfinder.detector import FinderConfig, ItemFinder
from itemfinder.draw import draw_detections, draw_status
from itemfinder.video import capture_fps, iter_frames, open_capture, open_writer

_PREVIEW_HEIGHT = 960


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--product", action="append", required=True, help="product image; repeat for extra views")
    ap.add_argument("--video", required=True, help="video file, or camera index for live capture")
    ap.add_argument("--name", help="label to draw (default: product image folder name)")
    ap.add_argument("--out", help="write annotated video here (.mp4)")
    ap.add_argument("--show", action="store_true", help="preview in a window (q to quit)")
    ap.add_argument("--step", type=int, default=1, help="process every Nth frame")
    defaults = FinderConfig()
    ap.add_argument("--min-inliers", type=int, default=defaults.geometry.min_inliers)
    ap.add_argument("--max-instances", type=int, default=defaults.max_instances)
    args = ap.parse_args()

    config = replace(
        defaults,
        geometry=replace(defaults.geometry, min_inliers=args.min_inliers),
        max_instances=args.max_instances,
    )
    finder = ItemFinder(config)
    product = finder.load_product(args.product, args.name)
    print(f"{product.name}: {', '.join(f'{len(f)} ORB features' for f in product.features)}")

    cap = open_capture(args.video)
    fps = capture_fps(cap)
    writer = None
    processed = hits = 0
    elapsed = 0.0
    try:
        for index, frame in iter_frames(cap, args.step):
            t0 = time.perf_counter()
            detections = finder.detect(product, frame)
            elapsed += time.perf_counter() - t0
            processed += 1
            hits += bool(detections)
            if detections:
                x, y = detections[0].center
                print(f"frame {index:5d}: {len(detections)} found, best at ({x:.0f}, {y:.0f})")
            if args.out or args.show:
                draw_detections(frame, detections, product.name)
                draw_status(frame, f"frame {index}  {'FOUND' if detections else 'searching'}")
            if args.out:
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = open_writer(args.out, fps / args.step, (w, h))
                writer.write(frame)
            if args.show:
                h, w = frame.shape[:2]
                preview = cv2.resize(frame, (round(w * _PREVIEW_HEIGHT / h), _PREVIEW_HEIGHT))
                cv2.imshow("itemfinder", preview)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    if processed:
        print(
            f"\n{hits}/{processed} frames with a detection ({100 * hits / processed:.0f}%), "
            f"{1000 * elapsed / processed:.0f} ms/frame"
        )
    if args.out:
        print(f"annotated video: {args.out}")


if __name__ == "__main__":
    main()
