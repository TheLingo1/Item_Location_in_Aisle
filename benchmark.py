"""Run every manifest product against every test video.

Without annotations: a product should be detected in the videos the manifest lists
for it (hit rate = frames with any detection) and nowhere else (FP rate).

With annotations (annotate.py -> benchmark/annotations/<video>.json), labeled frames
are also scored for localization: a detection is correct when its centre falls
inside a ground-truth box of that product. Videos not listed for a product count
as fully labeled with the product absent.

Frame features are extracted once per frame and shared by all products.

  python benchmark.py --step 2 --save-best benchmark/out
  python benchmark.py --set reference_max_side=360 geometry.min_inliers=10
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from itemfinder import Detection, FinderConfig, ItemFinder
from itemfinder.annotations import Box, boxes_at, center_error, contains, load_keyframes
from itemfinder.draw import draw_detections
from itemfinder.tracker import SearchSession, TrackerParams
from itemfinder.video import iter_frames, open_capture

PRODUCTS_DIR = Path("products")
VIDEO_SUFFIXES = {".mov", ".mp4", ".m4v", ".avi"}


@dataclass
class Tally:
    frames: int = 0
    hits: int = 0  # frames with any detection
    inliers: list[int] = field(default_factory=list)
    best: tuple[int, int, list[Detection]] | None = None  # (inliers, frame index, detections)
    best_frame: np.ndarray | None = None
    # Scored on labeled frames only.
    labeled: int = 0
    visible: int = 0  # labeled frames showing the product
    top_correct: int = 0  # ... where the strongest detection is on it
    detections: int = 0
    correct: int = 0
    center_errors: list[float] = field(default_factory=list)

    def add(self, index: int, dets: list[Detection], frame: np.ndarray, keep_frame: bool, gt: list[Box] | None) -> None:
        self.frames += 1
        if dets:
            self.hits += 1
            self.inliers.append(dets[0].inliers)
            if self.best is None or dets[0].inliers > self.best[0]:
                self.best = (dets[0].inliers, index, dets)
                if keep_frame:
                    self.best_frame = frame.copy()
        if gt is None:
            return
        self.labeled += 1
        self.visible += bool(gt)
        self.detections += len(dets)
        for rank, det in enumerate(dets):
            hit = [b for b in gt if contains(b, det.center)]
            if hit:
                self.correct += 1
                if rank == 0:
                    self.top_correct += 1
                    self.center_errors.append(min(center_error(b, det.center) for b in hit))

    def summary(self) -> dict:
        return {
            "frames": self.frames,
            "hits": self.hits,
            "mean_inliers": float(np.mean(self.inliers)) if self.inliers else 0.0,
            "best_frame": self.best[1] if self.best else None,
            "best_center": [round(v) for v in self.best[2][0].center] if self.best else None,
            "labeled": self.labeled,
            "visible": self.visible,
            "top_correct": self.top_correct,
            "detections": self.detections,
            "correct": self.correct,
        }


def apply_overrides(config: FinderConfig, assignments: list[str]) -> FinderConfig:
    """Apply `dotted.field=value` overrides to the nested frozen config dataclasses."""
    for assignment in assignments:
        path, _, raw = assignment.partition("=")
        if not raw:
            raise SystemExit(f"--set expects field=value, got {assignment!r}")
        config = _set(config, path.split("."), raw)
    return config


def _set(obj, path: list[str], raw: str):
    names = {f.name for f in dataclasses.fields(obj)}
    if path[0] not in names:
        raise SystemExit(f"unknown config field {path[0]!r}; choose from {sorted(names)}")
    current = getattr(obj, path[0])
    if len(path) > 1:
        value = _set(current, path[1:], raw)
    elif isinstance(current, bool):
        value = raw.lower() in ("1", "true", "yes", "on")
    else:
        value = type(current)(raw)
    return dataclasses.replace(obj, **{path[0]: value})


def _rate(num: int, den: int) -> str:
    return f"{num / den:.0%}" if den else "-"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=Path("benchmark/candidates.json"))
    ap.add_argument(
        "--videos", type=Path, nargs="+", default=[Path("test_videos")], help="video files and/or directories of videos"
    )
    ap.add_argument("--step", type=int, default=2, help="process every Nth frame")
    ap.add_argument(
        "--track",
        type=int,
        default=0,
        metavar="N",
        help="detect-then-track with full detection every N frames (1 = detect every frame, flow fills misses); forces --step 1",
    )
    ap.add_argument("--only", nargs="+", metavar="SLUG", help="restrict to these products")
    ap.add_argument("--set", nargs="+", default=[], metavar="FIELD=VALUE", help="override FinderConfig fields")
    ap.add_argument("--save-best", type=Path, help="write the strongest detection frame per product/video here")
    ap.add_argument("--results", type=Path, default=Path("benchmark/results.json"))
    args = ap.parse_args()
    if args.track:
        args.step = 1

    entries = json.loads(args.manifest.read_text())["products"]
    if args.only:
        entries = [e for e in entries if e["slug"] in args.only]
    config = apply_overrides(FinderConfig(), args.set)
    finder = ItemFinder(config)
    products = {
        e["slug"]: finder.load_product([PRODUCTS_DIR / e["slug"] / r for r in e.get("references", ["0.jpg"])], e["slug"])
        for e in entries
    }
    positives = {e["slug"]: set(e["videos"]) for e in entries}
    videos = sorted(
        {f for p in args.videos for f in (p.iterdir() if p.is_dir() else [p]) if f.suffix.lower() in VIDEO_SUFFIXES}
    )
    tallies = {(slug, v.name): Tally() for slug in products for v in videos}
    prepare_s = find_s = 0.0
    n_frames = n_prepared = 0

    for video in videos:
        keyframes = load_keyframes(video)
        cap = open_capture(str(video))
        t_video = time.perf_counter()
        sessions = (
            {slug: SearchSession(finder, p, TrackerParams(redetect_every=args.track)) for slug, p in products.items()}
            if args.track
            else {}
        )
        for index, frame in iter_frames(cap, args.step):
            t0 = time.perf_counter()
            feats = None
            if not args.track or any(s.needs_detection() for s in sessions.values()):
                feats = finder.prepare(frame)
                n_prepared += 1
            t1 = time.perf_counter()
            prepare_s += t1 - t0
            for slug, product in products.items():
                if video.name not in positives[slug]:
                    gt = []
                elif slug in keyframes:
                    gt = boxes_at(keyframes[slug], index)
                else:
                    gt = None
                detections = sessions[slug].process(frame, feats) if args.track else finder.find(product, feats)
                tallies[slug, video.name].add(index, detections, frame, args.save_best is not None, gt)
            find_s += time.perf_counter() - t1
            n_frames += 1
        cap.release()
        print(f"{video.name}: {time.perf_counter() - t_video:.1f}s", flush=True)

    results: dict = {"config": dataclasses.asdict(config), "step": args.step, "track": args.track}
    print(
        f"\n{'product':36} {'own hits':>9} {'FP rate':>8} {'visible':>8} {'recall@1':>9} {'precision':>10} {'ctr err':>8}"
    )
    for slug in products:
        own = [tallies[slug, v.name] for v in videos if v.name in positives[slug]]
        other = [tallies[slug, v.name] for v in videos if v.name not in positives[slug]]
        everything = own + other
        visible = sum(t.visible for t in own)
        errors = [e for t in own for e in t.center_errors]
        print(
            f"{slug:36} {_rate(sum(t.hits for t in own), sum(t.frames for t in own)):>9}"
            f" {_rate(sum(t.hits for t in other), sum(t.frames for t in other)):>8}"
            f" {visible:>8} {_rate(sum(t.top_correct for t in own), visible):>9}"
            f" {_rate(sum(t.correct for t in everything), sum(t.detections for t in everything)):>10}"
            f" {np.mean(errors) if errors else float('nan'):>8.2f}"
        )
        results[slug] = {v.name: tallies[slug, v.name].summary() | {"positive": v.name in positives[slug]} for v in videos}
    print(
        "\nown hits: frames with any detection in the product's videos; FP rate: same, other videos.\n"
        "visible/recall@1: annotated frames showing the product / share where the top detection is on it.\n"
        "precision: detections on a labeled box, over all scored detections; ctr err: top-detection centre\n"
        "offset in box diagonals."
    )
    if n_frames:
        print(
            f"\n{n_frames} frames, {config.features} features extracted on {n_prepared}: "
            f"{1000 * prepare_s / max(1, n_prepared):.0f} ms per extraction; "
            f"match+geometry+tracking {1000 * find_s / n_frames / max(1, len(products)):.1f} ms/frame/product; "
            f"overall {1000 * (prepare_s + find_s) / n_frames:.0f} ms/frame"
        )

    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(results, indent=2) + "\n")
    print(f"results: {args.results}")

    if args.save_best:
        args.save_best.mkdir(parents=True, exist_ok=True)
        for (slug, video_name), t in tallies.items():
            if t.best is None or t.best_frame is None:
                continue
            tag = "" if video_name in positives[slug] else "FP__"
            draw_detections(t.best_frame, t.best[2], slug)
            cv2.imwrite(str(args.save_best / f"{tag}{slug}__{Path(video_name).stem}.jpg"), t.best_frame)
        print(f"best frames: {args.save_best}")


if __name__ == "__main__":
    main()
