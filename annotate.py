"""Label where a product is in a video, for benchmark.py's localization metrics.

  python annotate.py --video test_videos/IMG_4842.MOV --product sunnyd_smooth_citrus_punch_1gal --step 6

Every `step`-th frame is a keyframe; frames in between are interpolated.

Mouse: drag a rectangle to add a box to the current frame.
Keys:  n / SPACE  next keyframe        p  previous keyframe
       u  undo last box on this frame  c  clear this frame's boxes (unlabeled again)
       x  product not visible here     s  save
       q / ESC  save and quit (closing the window or Ctrl-C also saves)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

import cv2

from itemfinder.annotations import Box, load_keyframes, save_keyframes
from itemfinder.video import open_capture

_VIEW_HEIGHT = 900
_WINDOW = "annotate"
_MIN_BOX = 4  # view pixels; smaller drags are treated as clicks


@dataclass
class _Drag:
    start: tuple[int, int] | None = None
    current: tuple[int, int] = (0, 0)
    finished: list[tuple[int, int, int, int]] = field(default_factory=list)

    def on_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.start, self.current = (x, y), (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.start is not None:
            self.current = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.start is not None:
            (x0, y0), self.start = self.start, None
            if abs(x - x0) >= _MIN_BOX and abs(y - y0) >= _MIN_BOX:
                self.finished.append((min(x0, x), min(y0, y), max(x0, x), max(y0, y)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--product", required=True, help="product slug (folder under products/)")
    ap.add_argument("--step", type=int, default=6)
    args = ap.parse_args()

    cap = open_capture(args.video)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    indices = list(range(0, len(frames), args.step))
    if indices[-1] != len(frames) - 1:
        indices.append(len(frames) - 1)

    all_keyframes = load_keyframes(args.video)
    keyframes: dict[int, list[Box]] = all_keyframes.setdefault(args.product, {})
    reference = cv2.imread(f"products/{args.product}/0.jpg")
    scale = _VIEW_HEIGHT / frames[0].shape[0]
    drag = _Drag()
    cv2.namedWindow(_WINDOW)
    cv2.setMouseCallback(_WINDOW, drag.on_mouse)

    def save() -> None:
        print(f"saved {save_keyframes(args.video, all_keyframes)}")

    pos = 0
    try:
        while True:
            index = indices[pos]
            for x1, y1, x2, y2 in drag.finished:
                keyframes.setdefault(index, []).append((x1 / scale, y1 / scale, x2 / scale, y2 / scale))
            drag.finished.clear()

            view = cv2.resize(frames[index], None, fx=scale, fy=scale)
            for n, (x1, y1, x2, y2) in enumerate(keyframes.get(index, []), 1):
                p1, p2 = (round(x1 * scale), round(y1 * scale)), (round(x2 * scale), round(y2 * scale))
                cv2.rectangle(view, p1, p2, (0, 255, 0), 2)
                cv2.putText(view, str(n), (p1[0] + 3, p1[1] + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            if drag.start is not None:
                cv2.rectangle(view, drag.start, drag.current, (0, 255, 255), 1)
            if reference is not None:
                thumb = cv2.resize(reference, (120, round(120 * reference.shape[0] / reference.shape[1])))
                view[: thumb.shape[0], -thumb.shape[1] :] = thumb
            if index not in keyframes:
                state = "unlabeled"
            elif not keyframes[index]:
                state = "NOT VISIBLE"
            else:
                state = f"{len(keyframes[index])} box(es)"
            status = f"frame {index}/{len(frames) - 1}  [{pos + 1}/{len(indices)}]  {state}"
            cv2.putText(view, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(view, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow(_WINDOW, view)

            # Poll instead of blocking so the drag preview redraws and Ctrl-C gets through.
            key = cv2.waitKey(20) & 0xFF
            if cv2.getWindowProperty(_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("n"), ord(" ")):
                pos = min(pos + 1, len(indices) - 1)
            elif key == ord("p"):
                pos = max(pos - 1, 0)
            elif key == ord("u") and keyframes.get(index):
                keyframes[index].pop()
                if not keyframes[index]:
                    del keyframes[index]
            elif key == ord("c"):
                keyframes.pop(index, None)
            elif key == ord("x"):
                keyframes[index] = []
            elif key == ord("s"):
                save()
            elif key in (ord("q"), 27):  # 27 = ESC
                break
    except KeyboardInterrupt:
        pass
    finally:
        save()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
