"""Cross-check the neural depth against the classical geometry on a real video (no ground truth needed).

    python compare_depth.py ../videos/udacity_project_video.mp4 [--frames 60] [--step 5]

Two independent consistency checks:
  1. Road plane: for road pixels below the horizon, the flat-road model says Z = f*h/(y - y_h).
     Median relative difference to the neural depth, per range bin (needs a good horizon/height preset).
  2. Vehicles: for each detected car/truck/bus, neural depth vs the geometric (ground + size) estimate.
This is agreement, not accuracy: for true accuracy use KITTI (evaluate_stereo.py / a KITTI depth benchmark).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from app.config import CONFIG
from app.perception.depth import DepthEstimator, box_depth_from_map
from app.perception.detector import Detector
from app.perception.geometry import MonoGeometry
from app.pipeline import load_preset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--step", type=int, default=5); ap.add_argument("--json")
    a = ap.parse_args()
    path = Path(a.video)
    cap = cv2.VideoCapture(str(path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cam = load_preset(path)
    geom = MonoGeometry(cam, w, h)
    est = DepthEstimator(True, CONFIG.depth.input_h, allow_cpu=True)
    if not est.enabled:
        raise SystemExit("depth model unavailable")
    det = Detector(CONFIG.detector)
    bins = [(5, 10), (10, 20), (20, 40), (40, 80)]
    road = {b: [] for b in bins}
    veh = {b: [] for b in bins}
    n = 0
    times = []
    for i in range(a.frames * a.step):
        ok, fr = cap.read()
        if not ok:
            break
        dets = det(fr)                      # keep the tracker fed with every frame
        if i % a.step:
            continue
        n += 1
        t0 = time.perf_counter()
        dm = est.infer(fr)
        times.append((time.perf_counter() - t0) * 1000)
        # 1) road plane (sample the centre columns below the horizon, away from vehicles)
        ys = np.arange(int(geom.horizon_y) + 8, int(h * cam.bottom_crop))
        mask = np.ones(len(ys), bool)
        cols = np.linspace(0.4 * w, 0.6 * w, 7).astype(int)
        for d in dets:
            x1, y1, x2, y2 = d.bbox
            if any(x1 <= c <= x2 for c in cols):
                mask &= ~((ys >= y1) & (ys <= y2))
        for y, m in zip(ys, mask):
            if not m:
                continue
            zg = geom.f * cam.height_m / (y - geom.horizon_y)
            zn = float(np.median(dm[y, cols]))
            for lo, hi in bins:
                if lo <= zg < hi:
                    road[(lo, hi)].append((zn - zg) / zg * 100)
        # 2) vehicles
        for d in dets:
            if d.cls_name not in ("car", "truck", "bus"):
                continue
            _, zg, conf = geom.locate(d.cls_name, d.bbox)
            nd = box_depth_from_map(dm, d.bbox)
            if nd is None or conf < 0.5:
                continue
            for lo, hi in bins:
                if lo <= zg < hi:
                    veh[(lo, hi)].append((nd.z - zg) / zg * 100)
    def summ(dct):
        return {f"{lo}-{hi}m": ({"n": len(v), "median_signed_pct": float(np.median(v)),
                                 "median_abs_pct": float(np.median(np.abs(v)))} if v else None)
                for (lo, hi), v in dct.items()}
    res = {"video": path.name, "frames": n, "device": est.device, "ms_per_depth_frame": round(float(np.median(times[1:] or [0]))),
           "road_plane": summ(road), "vehicles": summ(veh)}
    print(json.dumps(res, indent=2))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=2)


if __name__ == "__main__":
    main()
