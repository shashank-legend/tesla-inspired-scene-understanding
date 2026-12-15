"""Module 10 - Which way is each road user FACING? (stable heading for the 3D view)

The old renderer turned each model toward its RELATIVE velocity (vx, vz). That is wrong in
three ways, which is why trucks showed up sideways or backwards:
  * relative velocity mixes in our own motion: a truck parked by the road "moves" toward
    us at our speed when we drive, and an oncoming truck looks the same as a slow one;
  * monocular lateral jitter (a big truck's box grows as it enters the frame) produced
    fake sideways velocity -> trucks spun around;
  * nothing could ever face us, so oncoming traffic drove backwards.

Here we use ABSOLUTE velocity (relative + ego motion, see egomotion.py):
        vx_abs = vx + w*z          vz_abs = vz + v_ego - w*x       (w = ego yaw rate)
and turn it into a heading with physics-style rules:
  * only trust the direction when the object really moves (> 2 m/s for vehicles),
  * road vehicles drive mostly along the road: their heading is pulled toward 0 deg
    (same way as us) or 180 deg (oncoming) unless the sideways motion is clearly real,
  * a reversal (0 <-> 180) needs ~0.7 s of consistent evidence, then snaps (a truck
    doesn't rotate through sideways to turn around),
  * stopped / parked things keep their last heading; never-moving vehicles get a heading
    from their silhouette (a box much wider than the vehicle is side-on = crossing).

Heading convention: 0 = same direction as the ego car, +pi/2 = moving to the right,
pi = coming toward us.
"""
from __future__ import annotations

import math

from ..config import SIZE_PRIORS

ROAD_VEHICLES = {"car", "truck", "bus", "auto-rickshaw", "motorcycle", "bicycle"}
MOVE_THRESH = {"person": 0.6, "cattle": 0.5, "dog": 0.6}     # m/s, default 2.0 for vehicles


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class _Heading:
    __slots__ = ("yaw", "known", "flip_t", "moving_t")

    def __init__(self):
        self.yaw = 0.0
        self.known = False
        self.flip_t = 0.0       # how long the evidence has pointed the other way
        self.moving_t = 0.0     # how long the object has been moving


class HeadingEstimator:
    def __init__(self):
        self.h: dict[int, _Heading] = {}

    def reset(self):
        self.h.clear()

    def forget(self, alive):
        for k in [k for k in self.h if k not in alive]:
            del self.h[k]

    def update(self, tid, cls, x, z, vx_abs, vz_abs, dt, metric_w=None, hits=99):
        st = self.h.get(tid)
        if st is None:
            st = self.h[tid] = _Heading()
        speed = math.hypot(vx_abs, vz_abs)
        thresh = MOVE_THRESH.get(cls, 2.0)
        moving = speed > thresh and hits >= 5
        st.moving_t = st.moving_t + dt if moving else 0.0

        if moving and st.moving_t > 0.25:
            target = math.atan2(vx_abs, vz_abs)
            if cls in ROAD_VEHICLES:
                # pull toward the road axis: sideways motion must be clearly real to count
                axis = 0.0 if abs(target) < math.pi / 2 else math.pi
                dev = _wrap(target - axis)
                lim = math.radians(25) if abs(vx_abs) < 0.8 * abs(vz_abs) else math.radians(80)
                target = axis + max(-lim, min(lim, dev * 0.7))
            if not st.known:
                st.yaw, st.known = target, True
            else:
                diff = _wrap(target - st.yaw)
                if abs(diff) > math.radians(110):
                    # possible reversal: wait for consistent evidence, then snap
                    st.flip_t += dt
                    if st.flip_t > 0.7:
                        st.yaw, st.flip_t = target, 0.0
                else:
                    st.flip_t = 0.0
                    k = min(1.0, dt / 0.45) * min(1.0, speed / (2 * thresh))
                    st.yaw = _wrap(st.yaw + diff * k)
        elif not st.known and cls in ROAD_VEHICLES and metric_w is not None:
            # parked / stopped since we first saw it: use the silhouette
            # (with hysteresis, so the model doesn't flicker between the two poses)
            prior = SIZE_PRIORS.get(cls)
            side_on = abs(abs(st.yaw) - math.pi / 2) < 0.1
            ratio = metric_w / prior[0] if prior else 1.0
            if cls in ("car", "truck", "bus") and (ratio > 1.9 or (side_on and ratio > 1.5)):
                st.yaw = math.pi / 2 if x < 0 else -math.pi / 2     # side-on, nose toward road centre
            else:
                st.yaw = 0.0
        return st.yaw, moving
