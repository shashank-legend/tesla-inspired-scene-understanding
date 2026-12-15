"""Module 7 - India-specific scene reasoning.

Western driver-assist systems assume lane discipline, marked lanes and vehicles only.
Indian roads break all three. This module adds:

* ROAD CHAOS INDEX (0-100): one number describing how unstructured the traffic is, built
  from four measurable cues:
      density    - road users within 30 m
      diversity  - Shannon entropy of the class mix (cars + autos + bikes + people + cattle)
      weaving    - mean lateral speed |vx| (a proxy for lane discipline)
      vulnerable - share of pedestrians / two-wheelers / animals
* VIRTUAL LANE: when there are no lane markings, plan the safest corridor through the
  obstacles (max clearance, smooth), and report how wide the gap is.
* TWO-WHEELER SQUEEZE: bikes filtering past within ~1 m of the car's side.
* VIOLATIONS: triple riding (3+ people on a two-wheeler).
"""
from __future__ import annotations

import math
from collections import Counter

VRU = {"person", "bicycle", "motorcycle", "cattle", "dog"}
HALF_WIDTH = {"car": 0.9, "truck": 1.25, "bus": 1.3, "auto-rickshaw": 0.7, "motorcycle": 0.45,
              "bicycle": 0.35, "person": 0.3, "cattle": 0.6, "dog": 0.25}
EGO_HALF = 0.95


def chaos_index(objects: list[dict]) -> dict:
    near = [o for o in objects if 0 < o["z"] < 30 and abs(o["x"]) < 10]
    n = len(near)
    density = min(n / 14, 1.0)
    counts = Counter(o["cls"] for o in near)
    if n > 1 and len(counts) > 1:
        ent = -sum((c / n) * math.log(c / n) for c in counts.values())
        diversity = min(ent / math.log(5), 1.0)
    else:
        diversity = 0.0
    weaving = min(sum(abs(o["vx"]) for o in near) / max(n, 1) / 1.2, 1.0)
    vulnerable = sum(o["cls"] in VRU for o in near) / max(n, 1)
    score = 100 * (0.35 * density + 0.25 * diversity + 0.2 * weaving + 0.2 * vulnerable)
    label = "calm" if score < 25 else "busy" if score < 50 else "chaotic" if score < 75 else "extreme"
    return {"score": round(score, 1), "label": label,
            "components": {"density": round(density, 2), "diversity": round(diversity, 2),
                           "weaving": round(weaving, 2), "vulnerable": round(vulnerable, 2)},
            "count": n, "mix": dict(counts)}


def virtual_lane(objects: list[dict], z_max=30.0, step=2.5):
    """Greedy max-clearance corridor: at each depth pick the lateral position that keeps the
    car farthest from obstacles, with a penalty for swerving."""
    obstacles = [(o["x"], o["z"], HALF_WIDTH.get(o["cls"], 0.6)) for o in objects if -2 < o["z"] < z_max + 4]
    candidates = [c / 10 for c in range(-30, 31, 2)]          # -3.0 .. 3.0 m
    pts, prev, min_gap, pinch = [], 0.0, 99.0, None
    z = 3.0
    while z <= z_max:
        best_c, best_cost, best_clear = 0.0, 1e9, 99.0
        for c in candidates:
            clear = 3.0
            for ox, oz, hw in obstacles:
                if abs(oz - z) < 3.5:
                    clear = min(clear, abs(ox - c) - hw - EGO_HALF)
            cost = -clear + 0.9 * abs(c - prev) + 0.15 * abs(c)  # prefer staying near our heading
            if cost < best_cost:
                best_c, best_cost, best_clear = c, cost, clear
        prev = 0.6 * prev + 0.4 * best_c
        pts.append([round(prev, 2), round(z, 2)])
        gap = 2 * (EGO_HALF + max(best_clear, 0))   # free width available to the car
        if best_clear < 3.0 and gap < min_gap:
            min_gap, pinch = gap, z
        z += step
    return {"points": pts, "min_gap": None if min_gap > 50 else round(min_gap, 2),
            "pinch_z": pinch}


def squeeze_alerts(objects: list[dict], ego_moving: bool = True) -> list[dict]:
    out = []
    for o in objects:
        # a bike merely standing beside us at a signal is not "filtering past"
        if not ego_moving and o.get("state", "moving") != "moving":
            continue
        if o["cls"] in ("motorcycle", "bicycle", "auto-rickshaw") and -3 < o["z"] < 6 and 0.8 < abs(o["x"]) < 2.4:
            side = "left" if o["x"] < 0 else "right"
            out.append({"id": o["id"], "level": "caution", "cls": f"{o['cls']} squeeze",
                        "reason": f"{o['cls']} filtering past on your {side} · {abs(o['x']) - EGO_HALF:.1f} m from the car",
                        "risk": 0.45})
    return out


def violations(objects: list[dict]) -> list[dict]:
    return [{"id": o["id"], "type": "triple riding", "riders": o["riders"],
             "text": f"{o['cls']} #{o['id']} carrying {o['riders']} people"}
            for o in objects if o.get("riders", 0) >= 3]


def analyse(objects: list[dict], lanes: dict | None, ego: dict | None = None) -> tuple[dict, list[dict]]:
    """Returns (india block for the scene JSON, extra alerts)."""
    moving = True if ego is None else bool(ego.get("moving"))
    has_lanes = bool(lanes and lanes.get("left") and lanes.get("right"))
    vl = None if has_lanes else virtual_lane(objects)
    alerts = squeeze_alerts(objects, moving)
    # a narrow gap only matters if we are about to drive through it
    if moving and vl and vl["min_gap"] is not None and vl["min_gap"] < 2.4:
        alerts.append({"id": None, "level": "caution" if vl["min_gap"] > 2.0 else "danger",
                       "cls": "narrow gap",
                       "reason": f"only {vl['min_gap']:.1f} m free at {vl['pinch_z']:.0f} m ahead (car needs ~1.9 m)",
                       "risk": 0.5 if vl["min_gap"] > 2.0 else 0.7})
    return {"chaos": chaos_index(objects), "virtual_lane": vl, "violations": violations(objects)}, alerts
