# Item Location in Aisle with Feature Detection

Find a grocery product on a store shelf from its Walmart listing photo, using ORB
features, geometric voting and homography verification, color-layout checks, and
Lucas–Kanade tracking. A fine-tuned `yolo11n-seg` model adds per-product silhouette
masks and a purple glow highlight.

## Setup

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

OpenCV decodes 10-bit HLG HDR video differently across versions (5.0 vs 5.1 changes
results noticeably), so pin the version in `requirements.txt`.

## Usage

Download reference images from walmart.com (saved to `products/<slug>/0.jpg, 1.jpg, ...`
plus `listing.json`):

```sh
.venv/bin/python fetch_product.py search "town house flipsides"
.venv/bin/python fetch_product.py get 34311943 --slug town_house_flipsides_original_9_2oz
.venv/bin/python fetch_product.py manifest benchmark/candidates.json   # all benchmark products
```

Find a product in a video or camera stream (`--product` can be repeated to add a second
view; `--video 0` uses camera 0):

```sh
.venv/bin/python find_item.py --product products/town_house_flipsides_original_9_2oz/0.jpg \
    --video test_videos/IMG_4843.MOV --live --show
```

- `--track N` tracks found products with optical flow, running full detection every N
  frames; `--live` paces files at their frame rate and keeps the main thread fast.
- `--no-segment` skips the segmentation silhouette and draws a wireframe quad instead;
  `--show-all-segments` also outlines every segmented shelf item.

Benchmark every product in `benchmark/candidates.json` against the test videos:

```sh
.venv/bin/python benchmark.py --step 2 --save-best benchmark/out
.venv/bin/python benchmark.py --videos test_videos/IMG_4842.MOV test_videos/IMG_4843.MOV --track 5
.venv/bin/python benchmark.py --set reference_max_side=360 geometry.min_inliers=10   # try other settings
```

- **own hits / FP rate**: frames with any detection in the videos listed for the
  product / in all other videos (where it should never be found).
- **recall@1, precision, ctr err**: scored on frames with ground truth from
  `benchmark/annotations/<video>.json`; a detection is correct if its centre is inside
  a labelled box.

`--save-best` writes the strongest detection per product/video so locations can be
checked by eye (`FP__*` files are detections in videos where the product isn't
expected). Label ground truth with `annotate.py` (keyframes every N frames, linearly
interpolated):

```sh
.venv/bin/python annotate.py --video test_videos/IMG_4842.MOV --product sunnyd_smooth_citrus_punch_1gal --step 6
```

Train and export the segmentation model (`models/product_seg.onnx`) from the aisle
videos; install the training packages once while keeping
`opencv-contrib-python==5.1.0.95` intact:

```sh
.venv/bin/pip install torch torchvision onnx pyyaml tqdm scipy matplotlib pillow psutil requests polars ultralytics-thop
.venv/bin/pip install --no-deps ultralytics
.venv/bin/python train_seg.py all --videos test_videos/*.MOV --epochs 20
```

## Layout

| Path | Role |
| --- | --- |
| `itemfinder/features.py` | Keypoint set type, ratio-test 2-NN matcher (Hamming or L2) |
| `itemfinder/orb.py` | ORB extraction, strip-parallel |
| `itemfinder/xfeat.py` | XFeat extraction (640×640 tiles), multi-size reference pyramid |
| `itemfinder/models.py` | Downloads ONNX models to `models/` on first use (checksummed) |
| `itemfinder/reference.py` | Load listing photo, crop the studio backdrop, build the keypoint mask |
| `itemfinder/geometry.py` | Hough voting on keypoint scale/orientation, per-cluster USAC homography, sanity checks, NMS |
| `itemfinder/appearance.py` | Color-layout check against look-alike variants |
| `itemfinder/detector.py` | `ItemFinder`: config, backend choice, product loading, per-frame detection |
| `itemfinder/tracker.py` | `SearchSession` / `LiveSession`: detect-then-track with Lucas–Kanade optical flow |
| `itemfinder/segment.py` | `ProductSegmenter`: `yolo11n-seg` ONNX inference, detection-to-instance matching, mask warping |
| `itemfinder/annotations.py` | Ground-truth keyframes, interpolation, scoring helpers |
| `itemfinder/video.py` | Video file / camera input, output writer |
| `itemfinder/draw.py` | Greyscale background spotlight, purple-glow silhouette highlight, shelf outlines |
| `itemfinder/walmart.py` | walmart.com search and listing image download |
| `train_seg.py` | Auto-segment shelf videos (`YOLO-World + MobileSAM`) and fine-tune/export `yolo11n-seg` |

## How detection works

1. **Reference**: the listing photo is stripped of its studio backdrop (pure white or
   uniform border color) and isolated to the main product component to drop detached
   promo/weight badges; it is scaled to 240 px on its long side (narrow bottles keep
   ≥115 px width), border-padded where ORB's 31-px edge threshold would starve narrow
   labels across pyramid levels, and pooled with descriptors from synthetic ±35°
   foreshortened side views.
2. **Frame**: dense ORB (up to 70k keypoints, 6 pyramid levels) across a 2×4
   overlapping tile grid in parallel threads, so sharp price tags in one region don't
   crowd out blurry packaging elsewhere.
3. **Matching**: frame descriptors are pre-binned by orientation and matched *to* the
   reference (ratio test 0.85, 24° bins) against distinct reference locations.
4. **Voting**: matches within plausible shelf scales vote for the reference centre,
   scale and rotation; bins are normalized by expected background match density so
   coarse-scale noise bins don't drown out compact product clusters.
5. **Verification**: per-cluster USAC homography with affine and similarity fallbacks,
   a strict inlier minimum, upright in-frame quad check, two-half spatial support to
   reject sibling variants sharing a brand logo, and NMS.
6. **Color layout**: the detected ROI is warped onto an 8×6 grid of signed CIE Lab
   colors; bounded gain/white-balance checks, cool/warm hue-quadrant checks, and 3D
   pattern correlation separate look-alike flavors.
7. **Segmentation & glow**: a single-class `yolo11n-seg` model segments individual
   shelf products, each detection adopts its matching mask, optical flow warps the mask
   across tracked frames, and `draw.py` renders the purple highlight.

The optional XFeat backend (`--set features=xfeat`) runs a small CNN through OpenCV's
DNN module; it measured slower than ORB and matched look-alike packages far more
loosely, so ORB stays the default.
