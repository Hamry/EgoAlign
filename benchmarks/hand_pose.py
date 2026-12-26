"""3D hand-pose accuracy of Stage 1 on FreiHAND's evaluation split.

Runs the production tracker plus pinhole lifting (FOV taken from each image's
intrinsics) and reports root-relative MPJPE, PA-MPJPE, absolute wrist error
split into xy and depth, and the detection rate. Each image is lifted with
MediaPipe's own hand size and with a known palm length (`--hand-size`): the
true one, the true one off by ±5/10% (a ruler), and a fixed 9 cm. FreiHAND
uses MediaPipe's 21-joint order. Download the split (research-only licence)
from https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html
"""

import argparse
import json
import pathlib
import time

import cv2
import numpy as np

from egoalign import extract

WRIST = 0


def _true_size(scale):
    """Palm length from ground truth, scaled by `scale`."""
    return lambda gt: scale * extract.palm_length(gt)


# (label, ground truth -> palm length [m] given to `lift`, or None).
CONFIGS = (('MediaPipe size', lambda gt: None), ('true size', _true_size(1.0)),
           ('true -10%', _true_size(0.9)), ('true -5%', _true_size(0.95)),
           ('true +5%', _true_size(1.05)), ('true +10%', _true_size(1.1)),
           ('fixed 9 cm', lambda gt: 0.09))


def load_freihand(root, limit=None):
    """Yields (rgb, K, xyz [m]) for FreiHAND evaluation samples.

    Raises:
        FileNotFoundError: If an image is missing or unreadable.
    """
    root = pathlib.Path(root)
    ks = json.loads((root / 'evaluation_K.json').read_text())
    xyzs = json.loads((root / 'evaluation_xyz.json').read_text())
    for i in range(len(ks) if limit is None else min(limit, len(ks))):
        path = root / 'evaluation' / 'rgb' / f'{i:08d}.jpg'
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise FileNotFoundError(path)
        k = np.array(ks[i])
        xyz = np.array(xyzs[i])
        yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), k, xyz


def check_intrinsics(k, width, height):
    """Raises unless the camera is centred and square-pixel, as `lift` assumes."""
    if not (np.allclose(k[:2, 2], [width / 2, height / 2])
            and np.isclose(k[0, 0], k[1, 1], rtol=0.01)):
        raise ValueError(f'unsupported intrinsics: {k.tolist()}')


def procrustes(pred, gt):
    """Similarity-aligns (N, 3) `pred` onto `gt` (rotation, scale, shift)."""
    mp, mg = pred.mean(0), gt.mean(0)
    p, g = pred - mp, gt - mg
    u, s, vt = np.linalg.svd(p.T @ g)
    d = np.sign(np.linalg.det(u @ vt))
    s[-1] *= d
    u[:, -1] *= d
    rot = u @ vt
    scale = s.sum() / (p ** 2).sum()
    return scale * p @ rot + mg


def errors(pred, gt):
    """Per-sample errors between (21, 3) camera-frame joints [m]."""
    rel = (pred - pred[WRIST]) - (gt - gt[WRIST])
    wrist = pred[WRIST] - gt[WRIST]
    return {
        'root-relative MPJPE [mm]': 1000 * np.linalg.norm(rel, axis=1).mean(),
        'PA-MPJPE [mm]': 1000 * np.linalg.norm(procrustes(pred, gt) - gt,
                                               axis=1).mean(),
        'wrist [mm]': 1000 * np.linalg.norm(wrist),
        'wrist xy [mm]': 1000 * np.linalg.norm(wrist[:2]),
        'wrist depth [mm]': 1000 * abs(wrist[2]),
        'wrist depth, signed [mm]': 1000 * wrist[2],
        'wrist depth ratio pred/gt': pred[WRIST, 2] / gt[WRIST, 2],
    }


def summarize(label, rows, n):
    """Markdown table of each metric over detected samples."""
    lines = [f'### {label}', '', f'detected: {len(rows)}/{n}', '',
             '| metric | mean | median | IQR |', '|---|---|---|---|']
    for key in rows[0] if rows else ():
        v = np.array([r[key] for r in rows])
        q1, q3 = np.percentile(v, [25, 75])
        lines.append(f'| {key} | {v.mean():.2f} | {np.median(v):.2f} '
                     f'| {q1:.2f}–{q3:.2f} |')
    return '\n'.join(lines)


def main():
    """Runs the benchmark and prints a metric table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', help='Unzipped FreiHAND_pub_v2_eval dir.')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    rows = {label: [] for label, _ in CONFIGS}
    n, start = 0, time.perf_counter()
    for rgb, k, xyz in load_freihand(args.root, args.limit):
        n += 1
        h, w = rgb.shape[:2]
        check_intrinsics(k, w, h)
        fov = np.degrees(2 * np.arctan(w / 2 / k[0, 0]))
        # Fresh tracker per still: no tracking across unrelated images.
        with extract.HandTracker(30.0, fov) as tracker:
            found = tracker.detect(rgb)
        if found is None:
            continue
        for label, size in CONFIGS:
            pred = extract.lift(*found, w, h, fov, size(xyz))
            if not np.isnan(pred).any():
                rows[label].append(errors(pred, xyz))
    seconds = time.perf_counter() - start
    print(f'images: {n}, {1000 * seconds / max(n, 1):.0f} ms/image\n')
    print('\n\n'.join(summarize(label, rows[label], n)
                      for label, _ in CONFIGS))


if __name__ == '__main__':
    main()
