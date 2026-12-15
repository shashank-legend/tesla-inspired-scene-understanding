"""Module 4 - Scene reasoning: trajectory prediction, time-to-collision, explainable risk.

For every tracked object we:
  * predict its path for the next few seconds (constant velocity),
  * check whether that path enters the ego corridor (|x| < lane half width),
  * compute time-to-collision (TTC) = distance / closing speed,
  * compute the braking demand a_req = v^2 / (2 (z - gap)): the deceleration we would
    need to stop in time (physics-based, complements TTC which ignores our ability to brake),
  * fuse proximity + TTC + in-path into a 0..1 risk score,
  * produce a human-readable reason string (explainable alerts).
"""
from __future__ import annotations

import math
from dataclasses import replace

from ..config import RiskConfig

VULNERABLE = {"person", "bicycle", "motorcycle", "cattle", "dog"}
# animals don't follow traffic rules: their constant-velocity prediction can't be trusted,
# so we inflate their risk and treat them as possibly entering our path at any time
UNPREDICTABLE = {"cattle", "dog"}


def predict_path(x, z, vx, vz, cfg: RiskConfig):
    n = int(cfg.horizon_s / cfg.step_s)
    return [[x + vx * cfg.step_s * i, z + vz * cfg.step_s * i] for i in range(1, n + 1)]


def scaled(cfg: RiskConfig, k: float) -> RiskConfig:
    """Weather-aware thresholds: k > 1 means we must react earlier (wet road, low visibility)."""
    # Lower friction (wet road) means the same braking demand is harder to meet, so the
    # decel limits shrink by the same factor the time/distance thresholds grow.
    return replace(cfg, ttc_danger_s=cfg.ttc_danger_s * k, ttc_caution_s=cfg.ttc_caution_s * k,
                   near_danger_m=cfg.near_danger_m * k, near_caution_m=cfg.near_caution_m * k,
                   comfort_decel=cfg.comfort_decel / k, emergency_decel=cfg.emergency_decel / k)


def required_decel(z: float, closing: float, gap: float) -> float | None:
    """Constant deceleration (m/s^2) needed to match speed with an object `z` m ahead that
    approaches at `closing` m/s, stopping `gap` m short of it. None if it isn't approaching."""
    if closing <= 0.3 or z <= 0:
        return None
    return closing ** 2 / (2.0 * max(z - gap, 0.5))


def assess(obj: dict, cfg: RiskConfig, ego: dict | None = None) -> dict:
    x, z = obj["x"], obj["z"]
    vx, vz = obj["vx"], obj["vz"]
    path = predict_path(x, z, vx, vz, cfg)

    dist = math.hypot(x, z)
    in_path_now = abs(x) < cfg.lane_half_width_m and z > 0
    # time at which the predicted path first enters the corridor ahead of us
    enters_at = None
    for i, (px, pz) in enumerate(path):
        if abs(px) < cfg.lane_half_width_m and pz > -1.0:
            enters_at = (i + 1) * cfg.step_s
            break
    in_path = in_path_now or enters_at is not None
    if obj["cls"] in UNPREDICTABLE and z > 0 and abs(x) < cfg.lane_half_width_m + 3.0:
        in_path = True          # an animal 3 m beside the lane can step in at any moment

    closing = -vz  # positive when the object gets closer
    ttc = z / closing if (closing > 0.3 and z > 0) else None

    a_req = required_decel(z, closing, cfg.standstill_gap_m) if in_path else None

    # --- risk components (each 0..1) ---
    proximity = math.exp(-max(dist - 2.0, 0) / 10.0)
    ttc_term = 0.0
    if ttc is not None and in_path:
        ttc_term = max(0.0, min(1.0, 1.0 - (ttc - cfg.ttc_danger_s) / (cfg.ttc_caution_s * 1.5)))
    brake_term = 0.0 if a_req is None else max(0.0, min(1.0, a_req / cfg.emergency_decel))
    path_term = 1.0 if in_path_now else (0.6 if enters_at is not None else 0.15)
    vuln = 1.45 if obj["cls"] in UNPREDICTABLE else 1.25 if obj["cls"] in VULNERABLE else 1.0

    # Standing in a queue: when WE are stopped and the object isn't coming at us, being
    # close is normal (a signal, a jam), not a collision risk. Only motion creates danger.
    queued = ego is not None and not ego.get("moving", True) and closing < 0.5
    near_w = 0.25 if queued else 1.0

    risk = vuln * (0.30 * ttc_term + 0.15 * brake_term + near_w * (0.35 * proximity * path_term + 0.2 * path_term * proximity))
    risk = max(0.0, min(1.0, risk))

    brake_danger = a_req is not None and a_req > cfg.emergency_decel
    brake_caution = a_req is not None and a_req > cfg.comfort_decel
    near_danger = in_path_now and z < cfg.near_danger_m and not queued
    near_caution = in_path_now and z < cfg.near_caution_m and not queued
    level = "safe"
    if risk > 0.6 or (ttc is not None and ttc < cfg.ttc_danger_s and in_path) or near_danger or brake_danger:
        level = "danger"
    elif risk > 0.3 or (ttc is not None and ttc < cfg.ttc_caution_s and in_path) or near_caution or brake_caution:
        level = "caution"

    # --- explanation ---
    side = "ahead" if abs(x) < cfg.lane_half_width_m else ("left" if x < 0 else "right")
    parts = [f"{z:.1f} m {side}"]
    if queued and in_path_now:
        parts.append("we are stopped")
    if closing > 0.3:
        parts.append(f"closing {closing:.1f} m/s")
    if ttc is not None:
        parts.append(f"TTC {ttc:.1f} s")
    if a_req is not None and a_req > 1.0:
        parts.append(f"needs {a_req:.1f} m/s² braking")
    if not in_path_now and enters_at is not None:
        parts.append(f"cutting in ~{enters_at:.1f} s")
    if obj["cls"] in UNPREDICTABLE:
        parts.append("stray animal, unpredictable")
    elif obj["cls"] in VULNERABLE:
        parts.append("vulnerable road user")
    if obj.get("riders", 0) >= 3:
        parts.append(f"{obj['riders']} riders")

    obj.update(
        path=[[round(a, 2), round(b, 2)] for a, b in path],
        ttc=None if ttc is None else round(ttc, 2),
        brake_decel=None if a_req is None else round(a_req, 2),
        in_path=in_path,
        risk=round(risk, 3),
        level=level,
        reason=" · ".join(parts),
    )
    return obj
