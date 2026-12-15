"""Offline benchmark of the monocular pipeline against synthetic ground truth.

No video, no GPU, no YOLO needed: a virtual pinhole camera renders bounding boxes of
objects at KNOWN positions (with pixel noise), and the real geometry + Kalman + risk
code recovers them. This measures how accurate the maths is, independently of the detector.

    python evaluate.py              # prints the tables
    python evaluate.py --json out.json

Experiments
  1. Distance error vs range for ground-plane only, size-prior only, and the fused estimate.
  2. Velocity error of the Kalman filter, with and without outlier gating.
  3. Time-to-collision error for a closing object.
  4. Alert lead time: how early a braking-demand-aware risk model warns before impact.
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np

from app.config import SIZE_PRIORS, CameraConfig, RiskConfig
from app.perception import kalman
from app.perception.geometry import MonoGeometry
from app.reasoning.risk import assess

W, H = 1280, 720
RNG = np.random.default_rng(7)
CAM = CameraConfig(hfov_deg=70.0, height_m=1.35, horizon_ratio=0.5)


def project_box(geom: MonoGeometry, cls: str, x: float, z: float, px_noise: float, rng=RNG):
    """Pinhole projection of an upright box standing on the road at (x, z)."""
    bw_m, bh_m = SIZE_PRIORS[cls]
    f, cx, hy = geom.f, geom.cx, geom.horizon_y
    bottom = hy + f * CAM.height_m / z
    top = hy + f * (CAM.height_m - bh_m) / z
    xc = cx + f * x / z
    half = f * bw_m / z / 2
    n = rng.normal(0, px_noise, 4)
    return (xc - half + n[0], top + n[1], xc + half + n[2], bottom + n[3])


def distance_experiment(n=400, px_noise=2.0):
    geom = MonoGeometry(CAM, W, H)
    ranges = [8, 15, 25, 40, 60]
    rows = []
    for r in ranges:
        errs = {"ground": [], "size": [], "fused": []}
        for _ in range(n):
            z = r * RNG.uniform(0.95, 1.05)
            x = RNG.uniform(-3, 3)
            box = project_box(geom, "car", x, z, px_noise)
            _, zf, _ = geom.locate("car", box)
            x1, y1, x2, y2 = box
            zg = geom.f * CAM.height_m / (y2 - geom.horizon_y)
            zs = geom.f * SIZE_PRIORS["car"][1] / (y2 - y1)
            for k, v in (("ground", zg), ("size", zs), ("fused", zf)):
                errs[k].append(abs(v - z) / z * 100)
        rows.append({"range_m": r, **{k: float(np.mean(v)) for k, v in errs.items()}})
    return rows


def horizon_bias_experiment(n=300):
    """Cost of a wrong horizon (the reason for lane-based self-calibration)."""
    out = []
    for off in (0, 5, 10, 20):
        geom_true = MonoGeometry(CAM, W, H)
        geom_bad = MonoGeometry(CAM, W, H)
        geom_bad.horizon_y += off
        errs = []
        for _ in range(n):
            z = RNG.uniform(10, 40)
            box = project_box(geom_true, "car", RNG.uniform(-2, 2), z, 2.0)
            _, zz, _ = geom_bad.locate("car", box)
            errs.append(abs(zz - z) / z * 100)
        out.append({"horizon_error_px": off, "mean_err_pct": float(np.mean(errs))})
    return out


def run_track(gated: bool, z0=40.0, vz=-8.0, frames=90, fps=15.0, outlier_p=0.06, px_noise=2.0, seed=0):
    rng = np.random.default_rng(seed)
    geom = MonoGeometry(CAM, W, H)
    old = kalman.GATE
    if not gated:
        kalman.GATE = 1e12
    try:
        trk = None
        verr, zerr, ttc_err = [], [], []
        for i in range(frames):
            t = i / fps
            z = z0 + vz * t
            if z < 4:
                break
            box = project_box(geom, "car", 0.0, z, px_noise, rng)
            _, zm, c = geom.locate("car", box)
            if rng.random() < outlier_p:                  # occasional merged / mis-sized box
                zm *= rng.uniform(1.4, 2.0)
            if trk is None:
                trk = kalman.KalmanTrack(0.0, zm, t)
            else:
                trk.update(0.0, zm, t, c)
            if i > 15:
                _, vzh = trk.vel
                verr.append(abs(vzh - vz))
                zerr.append(abs(trk.pos[1] - z))
                if vzh < -0.3:
                    ttc_err.append(abs(trk.pos[1] / -vzh - z / -vz))
        return float(np.mean(verr)), float(np.mean(zerr)), float(np.mean(ttc_err))
    finally:
        kalman.GATE = old


def kalman_experiment(trials=40):
    res = {}
    for gated in (False, True):
        r = np.array([run_track(gated, seed=s) for s in range(trials)])
        res["gated" if gated else "ungated"] = {
            "vel_err_mps": float(r[:, 0].mean()), "pos_err_m": float(r[:, 1].mean()), "ttc_err_s": float(r[:, 2].mean())}
    return res


def lead_time_experiment():
    """A car ahead stands still; we approach at various speeds. How far / how early is each
    alert level raised, and is the braking demand at 'danger' physically achievable?"""
    cfg = RiskConfig()
    rows = []
    for v in (5, 8, 12, 16, 20):
        first = {"caution": None, "danger": None}
        z = 80.0
        dt = 0.05
        t = 0.0
        while z > 1.0:
            obj = {"id": 1, "cls": "car", "x": 0.0, "z": z, "vx": 0.0, "vz": -float(v)}
            o = assess(obj, cfg)
            for lv in ("caution", "danger"):
                if first[lv] is None and (o["level"] == lv or (lv == "caution" and o["level"] == "danger")):
                    first[lv] = (z, t)
            z -= v * dt
            t += dt
        rows.append({
            "speed_mps": v, "kmh": round(v * 3.6),
            "caution_dist_m": round(first["caution"][0], 1), "danger_dist_m": round(first["danger"][0], 1),
            "danger_ttc_s": round(first["danger"][0] / v, 2),
            "brake_needed_at_danger": round(v ** 2 / (2 * (first["danger"][0] - cfg.standstill_gap_m)), 2)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    out = {
        "distance": distance_experiment(),
        "horizon_bias": horizon_bias_experiment(),
        "kalman": kalman_experiment(),
        "alert_lead": lead_time_experiment(),
    }
    print("\n1. Mean absolute distance error (%) vs range  [2 px box noise]")
    print(f"{'range':>7} {'ground':>8} {'size':>8} {'fused':>8}")
    for r in out["distance"]:
        print(f"{r['range_m']:>6}m {r['ground']:8.2f} {r['size']:8.2f} {r['fused']:8.2f}")
    print("\n2. Error caused by a wrong horizon row")
    for r in out["horizon_bias"]:
        print(f"  {r['horizon_error_px']:>3} px  ->  {r['mean_err_pct']:.2f} %")
    print("\n3. Kalman filter with 6 % outlier measurements (mean over 40 runs)")
    for k, v in out["kalman"].items():
        print(f"  {k:8s} vel err {v['vel_err_mps']:.3f} m/s  pos err {v['pos_err_m']:.3f} m  TTC err {v['ttc_err_s']:.3f} s")
    print("\n4. Alert distance when approaching a stationary car")
    for r in out["alert_lead"]:
        print(f"  {r['kmh']:>3} km/h  caution @ {r['caution_dist_m']:>5} m   danger @ {r['danger_dist_m']:>5} m "
              f"(TTC {r['danger_ttc_s']} s, needs {r['brake_needed_at_danger']} m/s²)")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
