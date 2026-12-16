"""Binocular benchmark: how accurate is stereo depth, and when does it beat monocular?

Two modes
  python evaluate_stereo.py                       synthetic stereo pairs with exact ground truth
  python evaluate_stereo.py --kitti PATH          KITTI Stereo 2015 (training/ with image_2,
                                                  image_3, disp_occ_0): real data, lidar-derived GT

Synthetic mode renders a textured road + upright objects at known ranges for two baselines
(0.12 m ZED-like, 0.54 m KITTI-like), matches them with the production StereoMatcher and
compares monocular, stereo and fused distance error.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from app.config import SIZE_PRIORS, CameraConfig
from app.perception.geometry import MonoGeometry
from app.perception.stereo import StereoMatcher
from evaluate import project_box

W, H = 1280, 720
CAM = CameraConfig(hfov_deg=70.0, height_m=1.35, horizon_ratio=0.5)


def texture(rng, h, w):
    t = rng.normal(0, 1, (h, w)).astype(np.float32)
    t = cv2.GaussianBlur(t, (0, 0), 1.2) + 0.5 * cv2.GaussianBlur(t, (0, 0), 4.0) * 3
    t = (t - t.min()) / (t.max() - t.min())
    return (t * 255).astype(np.uint8)


def render_pair(geom, B, objects, rng):
    """Left/right images of a textured road with upright boxes (objects: (cls, x, z))."""
    f, hy = geom.f, geom.horizon_y
    ys = np.arange(H, dtype=np.float32)[:, None] * np.ones((1, W), np.float32)
    disp = np.where(ys > hy + 1, B * (ys - hy) / CAM.height_m, 0.0).astype(np.float32)   # road plane
    boxes = []
    for cls, x, z in objects:
        x1, y1, x2, y2 = project_box(geom, cls, x, z, 0.0)
        xa, xb, ya, yb = int(max(x1, 0)), int(min(x2, W)), int(max(y1, 0)), int(min(y2, H))
        disp[ya:yb, xa:xb] = f * B / z
        boxes.append((cls, z, (x1, y1, x2, y2)))
    tex_l = texture(rng, H, W)
    # right image: sample the left texture at x + d  (a point at x in the right image is at x + d in the left)
    gx = np.arange(W, dtype=np.float32)[None, :] * np.ones((H, 1), np.float32)
    right = cv2.remap(tex_l, gx + disp, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    # sky: no disparity, identical texture
    return tex_l, right, boxes


def synthetic(trials=6, px_noise=2.0):
    rng = np.random.default_rng(3)
    geom = MonoGeometry(CAM, W, H)
    ranges = [8, 15, 25, 40, 60]
    out = {}
    for B in (0.12, 0.54):
        m = StereoMatcher(geom.f, B, scale=0.5, max_disp=int(geom.f * B / 4) + 16)
        rows = []
        for r in ranges:
            e = {"mono": [], "stereo": [], "fused": []}
            hit = 0
            for _ in range(trials):
                z = r * rng.uniform(0.97, 1.03)
                x = rng.uniform(-2, 2)
                left, right, boxes = render_pair(geom, B, [("car", x, z)], rng)
                disp = m.disparity(left, right)
                box = project_box(geom, "car", x, z, px_noise, rng)
                sd = m.box_depth(disp, box)
                _, zm, _ = geom.locate("car", box)
                e["mono"].append(abs(zm - z) / z * 100)
                if sd is not None:
                    hit += 1
                    e["stereo"].append(abs(sd.z - z) / z * 100)
                    _, zf, _ = geom.locate("car", box, sd)
                    e["fused"].append(abs(zf - z) / z * 100)
            rows.append({"range_m": r, "valid_pct": 100 * hit / trials,
                         **{k: (float(np.mean(v)) if v else None) for k, v in e.items()}})
        out[f"B={B}"] = rows
    return out


def kitti(root: str, limit=40, f=721.5377, B=0.5372):
    root = Path(root)
    m = StereoMatcher(f, B, scale=0.5, max_disp=192)
    bins = [(0, 10), (10, 20), (20, 40), (40, 80)]
    err = {b: [] for b in bins}
    d1_bad = d1_n = 0
    files = sorted((root / "image_2").glob("*_10.png"))[:limit]
    for p in files:
        l = cv2.imread(str(p)); r = cv2.imread(str(root / "image_3" / p.name))
        gt = cv2.imread(str(root / "disp_occ_0" / p.name), cv2.IMREAD_UNCHANGED).astype(np.float32) / 256.0
        h = min(l.shape[0], gt.shape[0]); w = min(l.shape[1], gt.shape[1])
        d = m.disparity(l[:h, :w], r[:h, :w]); gt = gt[:h, :w]
        ok = (gt > 0) & (d > 0.5)
        d1_n += int((gt > 0).sum())
        bad = ok & (np.abs(d - gt) > 3) & (np.abs(d - gt) > 0.05 * gt)
        d1_bad += int(bad.sum()) + int(((gt > 0) & ~ok).sum())          # unmatched pixels count as errors
        zt = f * B / np.maximum(gt, 1e-3)
        ze = f * B / np.maximum(d, 1e-3)
        for lo, hi in bins:
            sel = ok & (zt >= lo) & (zt < hi)
            if sel.any():
                err[(lo, hi)].append(float(np.mean(np.abs(ze[sel] - zt[sel]) / zt[sel]) * 100))
    return {"frames": len(files), "D1_all_pct": 100 * d1_bad / max(d1_n, 1),
            "depth_err_pct": {f"{lo}-{hi}m": (float(np.mean(v)) if v else None) for (lo, hi), v in err.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kitti"); ap.add_argument("--json")
    a = ap.parse_args()
    if a.kitti:
        res = kitti(a.kitti)
        print(json.dumps(res, indent=2))
    else:
        res = synthetic()
        for k, rows in res.items():
            print(f"\nBaseline {k} m: mean abs depth error (%) of a car  [valid = stereo had enough pixels]")
            print(f"{'range':>7} {'valid%':>7} {'mono':>7} {'stereo':>7} {'fused':>7}")
            f = lambda v: "   n/a" if v is None else f"{v:7.2f}"
            for r in rows:
                print(f"{r['range_m']:>6}m {r['valid_pct']:7.0f} {f(r['mono'])} {f(r['stereo'])} {f(r['fused'])}")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=2)


if __name__ == "__main__":
    main()
