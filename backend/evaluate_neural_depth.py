"""Accuracy of the neural metric depth on KITTI Stereo 2015 (lidar-derived ground truth).

    python evaluate_neural_depth.py <KITTI_stereo_2015>/training [--limit 40]

Free download after registration: https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=stereo
Reports abs-rel error and delta<1.25 per range bin; run this BEFORE trusting the neural cue
(config REL_SIGMA in perception/depth.py should match the abs-rel you measure).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from app.perception.depth import DepthEstimator

F, B = 721.5377, 0.5372          # KITTI 2015 left camera focal length (px) and stereo baseline (m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("--limit", type=int, default=40); ap.add_argument("--json")
    a = ap.parse_args()
    root = Path(a.root)
    est = DepthEstimator(True, 518, allow_cpu=True)
    bins = [(0, 10), (10, 20), (20, 40), (40, 80)]
    rel = {b: [] for b in bins}
    d125 = {b: [] for b in bins}
    for p in sorted((root / "image_2").glob("*_10.png"))[: a.limit]:
        img = cv2.imread(str(p))
        gt = cv2.imread(str(root / "disp_occ_0" / p.name), cv2.IMREAD_UNCHANGED).astype(np.float32) / 256.0
        zt = np.where(gt > 0, F * B / np.maximum(gt, 1e-3), 0)
        h, w = min(img.shape[0], gt.shape[0]), min(img.shape[1], gt.shape[1])
        zn = est.infer(img[:h, :w]); zt = zt[:h, :w]
        for lo, hi in bins:
            m = (zt >= max(lo, 1)) & (zt < hi)
            if m.any():
                r = np.abs(zn[m] - zt[m]) / zt[m]
                rel[(lo, hi)].append(float(r.mean()))
                d125[(lo, hi)].append(float((np.maximum(zn[m] / zt[m], zt[m] / zn[m]) < 1.25).mean()))
    res = {f"{lo}-{hi}m": {"abs_rel": float(np.mean(rel[(lo, hi)])), "delta<1.25": float(np.mean(d125[(lo, hi)]))}
           for lo, hi in bins if rel[(lo, hi)]}
    print(json.dumps(res, indent=2))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=2)


if __name__ == "__main__":
    main()
