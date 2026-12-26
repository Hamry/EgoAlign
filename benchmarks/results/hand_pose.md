# Stage 1 hand-pose accuracy on FreiHAND

Dataset: FreiHAND v2 evaluation split (`FreiHAND_pub_v2_eval.zip`, released
eval annotations), all 3960 images, 224×224, per-image intrinsics (principal
point centred, fx ≈ fy, as `extract.lift` assumes; the script asserts it).
Research-only licence; not in the repo. Wrists sit 0.35–1.02 m from the camera.

Path: MediaPipe Hand Landmarker (float16 v1) via `extract.HandTracker.detect`,
then `extract.lift` with horizontal FOV from each image's `K`. Each image is
detected once with a fresh tracker, so nothing is tracked across images. It is
then lifted under each hand-size setting (`hand_size_m`, the `--hand-size`
flag): MediaPipe's own size; the true palm length (wrist to middle knuckle,
from ground truth), which is the upper bound; the true length off by ±5% and
±10%, roughly a ruler's error; and a fixed 9 cm with no measurement. CPU in
WSL, 212 ms/image including tracker construction.

```bash
python benchmarks/hand_pose.py ~/data/freihand   # add --limit N for a subset
```

Detected 3592/3960 (90.7%). Errors are over detected images, as mean / median.
Shape metrics don't depend on hand size: PA-MPJPE [mm] 15.91 / 14.39.

| hand size | root-relative MPJPE [mm] | wrist [mm] | wrist xy [mm] | wrist depth [mm] | wrist depth, signed [mm] | wrist depth ratio pred/gt, IQR |
|---|---|---|---|---|---|---|
| MediaPipe size (default) | 42.76 / 35.22 | 137.74 / 106.37 | 18.31 / 15.84 | 134.94 / 105.08 | -3.05 / 5.91 | 0.85–1.15 |
| true size | 40.12 / 31.50 | 114.78 / 74.23 | 16.96 / 14.20 | 111.57 / 71.92 | 18.52 / 8.27 | 0.91–1.12 |
| true -10% | 39.07 / 31.06 | 122.52 / 93.16 | 15.01 / 12.44 | 120.21 / 91.53 | -55.13 / -64.74 | 0.82–1.00 |
| true -5% | 39.13 / 30.76 | 113.42 / 77.53 | 15.63 / 12.82 | 110.68 / 75.24 | -18.31 / -27.49 | 0.87–1.06 |
| true +5% | 41.93 / 32.96 | 126.27 / 87.24 | 18.84 / 15.96 | 123.01 / 85.49 | 55.35 / 44.68 | 0.96–1.17 |
| true +10% | 44.39 / 35.12 | 145.22 / 107.45 | 21.11 / 18.40 | 141.96 / 104.64 | 92.17 / 80.66 | 1.00–1.23 |
| fixed 9 cm | 40.34 / 32.23 | 120.16 / 82.91 | 16.71 / 13.94 | 117.27 / 81.70 | 8.41 / -4.82 | 0.89–1.12 |

Values are copied from the script's output, which prints a mean / median / IQR
table for every setting.

Findings:
- Absolute wrist error is almost all depth. xy error is about 16 mm median.
- MediaPipe's own size has no overall depth bias (ratio IQR 0.85–1.15).
  The error is spread, because one image can't tell hand size apart from
  distance.
- A palm length measured once cuts median wrist error by 30% (106 → 74 mm) and
  the mean by 17%. Within ±5% of the truth, it still beats the default
  everywhere. At +10% it is no better than the default. Measure carefully, and
  if unsure round down: −5% is better than +5%.
- A fixed 9 cm already gets most of the gain (median 83 mm). FreiHAND's hands
  vary little in size, so a measured size should matter more for hands far from
  9 cm.
- What's left (mean 112 mm even at the true size) comes from
  MediaPipe's hand shape (PA-MPJPE 15.9 mm, on a palm about 9 cm long). The depth fit
  inherits that error. Published single-image models reach about 5–6 mm
  PA-MPJPE (HaMeR, WiLoR); a model like that, or depth from the ArUco-registered
  table plane, is the next lever.
- `lift` scales from all 20 bones, not from MediaPipe's single noisy palm bone.
  It assumes the palm is `PALM_SHARE` = 0.117 of total bone length, the median
  of MediaPipe's own predictions here, not taken from ground truth. On 400
  images, scaling the single bone gave a worse mean (139 vs 117 mm) and median
  (77 vs 69 mm).

Not run: WiLoR. Installing `wilor-mini` (GitHub only) was blocked by this
machine's agent permission policy.
