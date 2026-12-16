"""Pipeline: video frame -> detections -> 3D positions -> Kalman tracks -> lanes -> risk -> scene JSON.

Two sources produce the SAME scene format (see docs/SCENE_PROTOCOL.md):
  * VideoSource : real computer-vision pipeline on a dashcam video
  * SimSource   : synthetic traffic, no torch needed (frontend development / fallback)
"""
from __future__ import annotations

import base64
import json
import math
import random
import threading
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .config import CONFIG, WEATHER_FACTORS
from .perception.depth import DepthEstimator, box_depth_from_map
from .perception.egomotion import EgoMotion
from .perception.geometry import MonoGeometry
from .perception.kalman import KalmanTrack
from .perception.stereo import StereoMatcher, split_side_by_side
from .perception.india import IndiaPerception
from .perception.lanes import LaneDetector
from .perception.orientation import HeadingEstimator
from .reasoning import india as india_reasoning
from .reasoning.risk import assess, scaled

LEVEL_COLORS = {"safe": (120, 200, 120), "caution": (0, 190, 255), "danger": (60, 60, 255)}  # BGR

_CLASSIFIER = None
_DEPTH = None
_CLASSIFIER_LOCK = threading.Lock()


def get_classifier():
    """CLIP takes a few seconds to load: do it once per server, not once per video
    (the lock stops two browser tabs from loading it twice at the same time)."""
    global _CLASSIFIER
    with _CLASSIFIER_LOCK:
        if _CLASSIFIER is None:
            from .perception.classifier import RoadUserClassifier
            _CLASSIFIER = RoadUserClassifier(Path(CONFIG.detector.clip_weights), enabled=CONFIG.detector.clip)
    return _CLASSIFIER


def get_depth():
    """One shared depth model per server (loading takes seconds)."""
    global _DEPTH
    with _CLASSIFIER_LOCK:
        if _DEPTH is None:
            _DEPTH = DepthEstimator(CONFIG.depth.enabled, CONFIG.depth.input_h, allow_cpu=CONFIG.depth.force_cpu)
        return _DEPTH


def absolute_motion(o: dict, ego: dict) -> tuple[float, float]:
    """Object velocity over the ground (relative velocity + our own motion).

    A static point at (x, z) seen from a car driving at v and turning at w (rad/s, + right)
    drifts by  vx = -w*z,  vz = w*x - v.  Adding those terms back gives ground velocity.
    """
    v, w = ego["speed"], ego["yaw_rate"]
    return o["vx"] + w * o["z"], o["vz"] + v - w * o["x"]


def motion_state(o: dict, moving: bool) -> str:
    """moving / stopped (in traffic) / parked (static at the roadside), as Tesla shows them."""
    if moving:
        return "moving"
    return "parked" if abs(o["x"]) > 2.6 and o["cls"] not in ("person", "cattle", "dog") else "stopped"


def _encode_jpeg(frame: np.ndarray) -> str:
    h, w = frame.shape[:2]
    if w > CONFIG.stream_width:
        frame = cv2.resize(frame, (CONFIG.stream_width, int(h * CONFIG.stream_width / w)))
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, CONFIG.jpeg_quality])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def _summarise(objects: list[dict], lanes: dict | None, extra: list[dict] = ()) -> dict:
    worst = max(objects, key=lambda o: o["risk"], default=None)
    level = "safe"
    if any(o["level"] == "danger" for o in objects):
        level = "danger"
    elif any(o["level"] == "caution" for o in objects):
        level = "caution"
    alerts = sorted(
        [{"id": o["id"], "level": o["level"], "cls": o["cls"], "reason": o["reason"], "risk": o["risk"]}
         for o in objects if o["level"] != "safe"],
        key=lambda a: -a["risk"],
    )
    if lanes and lanes.get("departure"):
        alerts.insert(0, {"id": None, "level": "caution", "cls": "lane departure",
                          "reason": f"drifting {lanes['departure']} · offset {abs(lanes['offset']):.2f} m from lane centre",
                          "risk": 0.5})
        if level == "safe":
            level = "caution"
    for a in extra:
        alerts.append(a)
        if a["level"] == "danger":
            level = "danger"
        elif a["level"] == "caution" and level == "safe":
            level = "caution"
    alerts.sort(key=lambda a: -a["risk"])
    return {"level": level, "worst_id": worst["id"] if worst else None, "alerts": alerts[:6]}


def load_preset(video_path: Path):
    """Camera preset for this video from videos/presets.json (falls back to config.py)."""
    cam = CONFIG.camera
    f = video_path.parent / "presets.json"
    if f.exists():
        try:
            p = json.loads(f.read_text(encoding="utf-8")).get(video_path.name, {})
            cam = replace(cam, **{k: v for k, v in p.items() if hasattr(cam, k)})
        except (json.JSONDecodeError, TypeError) as e:
            print("presets.json ignored:", e)
    return cam


class VideoSource:
    def __init__(self, path: str):
        from .perception.detector import Detector

        self.path = Path(path)
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {path}")
        # Container metadata can lie (one included clip claims 600 fps, really 30), which
        # made every velocity 20x too large. Frame TIMESTAMPS are used instead; the
        # metadata fps is only a sanity-checked fallback.
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.fps = fps if 5 <= fps <= 120 else 30.0
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.cam = load_preset(self.path)
        self.stereo = None
        if self.cam.stereo_baseline_m > 0:          # side-by-side pair: each eye is half the frame
            w //= 2
        self.geom = MonoGeometry(self.cam, w, h)
        if self.cam.stereo_baseline_m > 0:
            self.stereo = StereoMatcher(self.geom.f, self.cam.stereo_baseline_m, self.cam.stereo_scale)
        self.disp = None
        self.depth = get_depth()
        self.preset_horizon = self.geom.horizon_y
        self.lanes = LaneDetector(w, h, self.cam.bottom_crop)
        self.india = IndiaPerception(w, h, get_classifier(), CONFIG.detector.confirm_conf)
        self.ego = EgoMotion(w, h, self.cam.bottom_crop)
        self.headings = HeadingEstimator()
        self.detector = Detector(CONFIG.detector)
        self.tracks: dict[int, KalmanTrack] = {}
        self.frame_idx = 0
        self.weather = "day"
        self.calibrated = False
        self._t_prev = None
        self._t_read = None
        self._t_last = 0.0
        self._wall0 = None
        self._last_call = 0.0
        self.skipped = 0

    def _restart(self):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self.tracks.clear()
        self.detector.reset()
        self.india.reset()
        self.ego.reset()
        self.headings.reset()
        self.frame_idx = 0
        self._t_prev = None
        self._t_read = None
        self._t_last = 0.0
        self._wall0 = None

    def _timestamp(self) -> float:
        ms = self.cap.get(cv2.CAP_PROP_POS_MSEC)
        t = ms / 1000.0 if ms and ms > 0 else self.frame_idx / self.fps
        if self._t_read is not None and t <= self._t_read:     # never go backwards
            t = self._t_read + 1.0 / self.fps
        self._t_read = t
        return t

    def _read(self):
        """Next frame to process. In real-time mode, frames the CPU can't keep up with are
        skipped (grabbed but not processed) so the video plays at its true speed."""
        now = time.perf_counter()
        if self._wall0 is None or now - self._last_call > 0.5:     # start, loop or after a pause
            self._wall0, self._video0 = now, self._t_last
        self._last_call = now
        target = self._video0 + (now - self._wall0)
        skipped = 0
        while True:
            if not self.cap.grab():
                return None, None
            self.frame_idx += 1
            t = self._timestamp()
            behind = target - t > 1.0 / self.fps
            if CONFIG.realtime and behind and skipped < CONFIG.max_skip:
                skipped += 1
                continue
            ok, frame = self.cap.retrieve()
            if not ok:
                return None, None
            self.skipped = skipped
            return frame, t

    def next_scene(self) -> dict:
        t0 = time.perf_counter()
        frame, t_video = self._read()
        if frame is None:
            self._restart()
            frame, t_video = self._read()
            if frame is None:
                raise RuntimeError("Video has no readable frames")
        right = None
        if self.stereo is not None:
            frame, right = split_side_by_side(frame)
            frame = np.ascontiguousarray(frame)
        dt = 0.0 if self._t_prev is None else t_video - self._t_prev
        self._t_prev = self._t_last = t_video
        timing = {"decode": (time.perf_counter() - t0) * 1000}

        # --- lanes + self-calibration (horizon from the vanishing point)
        t = time.perf_counter()
        self.lanes.update(frame, self.geom.horizon_y)
        lanes = self.lanes.to_world(self.geom.f, self.cam.height_m, self.geom.horizon_y)
        # calibrate only from a validated lane pair (both edges, plausible width)
        if self.cam.auto_calibrate and self.lanes.vp_y is not None and lanes["left"]:
            lo, hi = self.preset_horizon - 0.12 * self.geom.h, self.preset_horizon + 0.12 * self.geom.h
            self.geom.horizon_y = float(np.clip(self.lanes.vp_y, lo, hi))
            self.calibrated = True
        timing["lanes"] = (time.perf_counter() - t) * 1000

        # --- detection + tracking
        t = time.perf_counter()
        raw = self.detector(frame)
        timing["detect"] = (time.perf_counter() - t) * 1000

        # --- ego-motion: our own speed and turn rate from the road surface
        t = time.perf_counter()
        ego = self.ego.update(frame, t_video, self.geom.horizon_y, self.geom.f, self.cam.height_m,
                              [d.bbox for d in raw])
        timing["ego"] = (time.perf_counter() - t) * 1000

        # --- India-specific perception: CLIP verification, autos, passengers, riders, animals
        t = time.perf_counter()
        dets = self.india.process(frame, raw, self.frame_idx)
        timing["india"] = (time.perf_counter() - t) * 1000

        # --- binocular disparity (only when the source is a stereo pair)
        t = time.perf_counter()
        self.disp = self.stereo.disparity(frame, right) if self.stereo is not None else None
        if self.stereo is not None:
            timing["stereo"] = (time.perf_counter() - t) * 1000

        # --- learned metric depth (async: newest fresh map, new frame queued for the worker)
        dmap = self.depth.latest(t_video) if self.depth.enabled else None
        self.depth.submit(frame, t_video)

        # --- 3D localisation + Kalman + heading + risk
        t = time.perf_counter()
        risk_cfg = scaled(CONFIG.risk, WEATHER_FACTORS.get(self.weather, 1.0))
        objects, seen = [], set()
        for d in dets:
            x1, y1, x2, y2 = d.bbox
            if y2 > self.geom.h * self.cam.bottom_crop + 5 and (y2 - y1) < 0.1 * self.geom.h:
                continue   # tiny box on the bonnet / overlay text = false positive
            sd = self.stereo.box_depth(self.disp, d.bbox) if self.disp is not None else None
            ld = box_depth_from_map(dmap, d.bbox) if dmap is not None else None
            x, z, conf = self.geom.locate(d.cls_name, d.bbox, sd, ld)
            trk = self.tracks.get(d.track_id)
            if trk is None:
                trk = self.tracks[d.track_id] = KalmanTrack(x, z, t_video)
            else:
                trk.update(x, z, t_video, conf)
            seen.add(d.track_id)
            (fx, fz), (vx, vz) = trk.pos, trk.vel
            obj = {
                "id": d.track_id, "cls": d.cls_name, "conf": round(d.conf, 2),
                "x": round(fx, 2), "z": round(fz, 2), "vx": round(vx, 2), "vz": round(vz, 2),
                "bbox": [round(v, 1) for v in d.bbox], "riders": getattr(d, "riders", 0),
                "passengers": getattr(d, "passengers", 0),
            }
            # heading from ground velocity; silhouette width only if the box isn't cut off
            vxa, vza = absolute_motion(obj, ego)
            cut = x1 < 3 or x2 > self.geom.w - 3
            metric_w = None if cut else (x2 - x1) * fz / self.geom.f
            yaw, moving = self.headings.update(d.track_id, d.cls_name, fx, fz, vxa, vza, dt, metric_w, trk.hits)
            obj.update(yaw=round(yaw, 3), vx_abs=round(vxa, 2), vz_abs=round(vza, 2),
                       state=motion_state(obj, moving))
            objects.append(assess(obj, risk_cfg, ego))
        for tid in [k for k, v in self.tracks.items() if k not in seen and t_video - v.t > 2.0]:
            del self.tracks[tid]
        self.headings.forget(self.tracks.keys())
        self.india.forget(self.frame_idx)
        india, extra = india_reasoning.analyse(objects, lanes, ego)
        timing["track+risk"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        self._draw(frame, objects)
        jpeg = _encode_jpeg(frame)
        timing["encode"] = (time.perf_counter() - t) * 1000
        proc_ms = (time.perf_counter() - t0) * 1000
        clf = self.india.clf
        return {
            "type": "scene", "source": "video", "t": round(t_video, 3),
            "frame_idx": self.frame_idx, "n_frames": self.n_frames,
            "proc_ms": round(proc_ms, 1), "skipped": self.skipped,
            "timing": {k: round(v, 1) for k, v in timing.items()},
            "weather": self.weather,
            "ego": ego,
            "camera": {"w": self.geom.w, "h": self.geom.h, "hfov": self.cam.hfov_deg,
                       "f": round(self.geom.f, 2), "cx": self.geom.cx,
                       "horizon_y": round(self.geom.horizon_y, 1), "height_m": self.cam.height_m,
                       "bottom_y": round(self.geom.h * self.cam.bottom_crop, 1),
                       "calibrated": self.calibrated},
            "perception": {"clip": bool(clf and clf.ok), "clip_ms": round(clf.ms, 1) if clf and clf.ok else None,
                           "fixes": dict(self.india.stats),
                           "depth": {"on": self.depth.enabled and dmap is not None, "ms": round(self.depth.ms),
                                     "device": self.depth.device, "stereo": self.stereo is not None}},
            "lanes": lanes, "india": india,
            "objects": objects, "summary": _summarise(objects, lanes, extra),
            "frame": jpeg,
        }

    def _draw(self, frame, objects):
        hy = int(self.geom.horizon_y)
        cv2.line(frame, (0, hy), (frame.shape[1], hy), (255, 200, 0), 1)
        self.lanes.draw(frame, self.geom.horizon_y)
        for o in objects:
            x1, y1, x2, y2 = map(int, o["bbox"])
            c = LEVEL_COLORS[o["level"]]
            cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
            label = f"#{o['id']} {o['cls']} {o['z']:.0f}m"
            if o.get("riders"):
                label += f" x{o['riders']}"
            if o.get("riders", 0) >= 3:
                c = (200, 60, 200)    # purple box = traffic violation (triple riding)
                cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
            if o["ttc"] is not None:
                label += f" TTC {o['ttc']:.1f}s"
            cv2.putText(frame, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2)

    def close(self):
        self.cap.release()


class SimSource:
    """Synthetic multi-lane traffic. Same output format as VideoSource (minus the frame)."""

    fps = 20.0

    def __init__(self, seed: int = 7):
        self.rng = random.Random(seed)
        self.t = 0.0
        self.next_id = 1
        self.agents = []
        self.weather = "day"
        self.headings = HeadingEstimator()
        for _ in range(6):
            self._spawn(initial=True)

    def _spawn(self, initial=False):
        r = self.rng
        kind = r.choices(["car", "truck", "person", "bicycle"], [0.7, 0.12, 0.1, 0.08])[0]
        if kind in ("person", "bicycle"):
            # roadside walkers / cyclists: static along the road, so they approach at ego speed
            a = {"cls": kind, "x": r.choice([-7.5, 7.5]), "z": r.uniform(12, 40), "vz": -self.EGO_V}
            a["vx"] = (-1 if a["x"] > 0 else 1) * (1.4 if kind == "person" else 3.0)
        else:
            for _ in range(20):   # find a free spot (no overlapping vehicles)
                lane = r.choice([-3.6, 0.0, 3.6])
                z = r.uniform(12, 70) if initial else r.uniform(60, 80)
                if all(abs(o["x"] - lane) > 2.5 or abs(o["z"] - z) > 12 for o in self.agents):
                    break
            else:
                return
            a = {"cls": kind, "x": lane + r.uniform(-0.3, 0.3), "z": z,
                 "vx": 0.0, "vz": r.uniform(-6, 2)}
            if lane != 0 and r.random() < 0.25:   # some cars cut into our lane
                a["cut_in_at"] = self.t + r.uniform(1, 5)
                a["lane"] = lane
        a["id"] = self.next_id
        self.next_id += 1
        self.agents.append(a)

    def next_scene(self) -> dict:
        dt = 1 / self.fps
        self.t += dt
        for a in self.agents:
            self._behave(a, dt)
            a["x"] += a["vx"] * dt
            a["z"] += a["vz"] * dt
        self.agents = [a for a in self.agents if -6 < a["z"] < 90 and abs(a["x"]) < 12]
        for _ in range(3):
            if len(self.agents) < self.n_agents:
                self._spawn()

        risk_cfg = scaled(CONFIG.risk, WEATHER_FACTORS.get(self.weather, 1.0))
        ego = {"speed": self.EGO_V, "kmh": round(self.EGO_V * 3.6, 1), "yaw_rate": 0.0,
               "moving": True, "quality": 1.0}
        objects = []
        for a in self.agents:
            obj = {"id": a["id"], "cls": a["cls"], "conf": 1.0,
                   "x": round(a["x"], 2), "z": round(a["z"], 2),
                   "vx": round(a["vx"], 2), "vz": round(a["vz"], 2), "bbox": None,
                   "riders": a.get("riders", 0), "passengers": 0}
            vxa, vza = absolute_motion(obj, ego)
            yaw, moving = self.headings.update(a["id"], a["cls"], a["x"], a["z"], vxa, vza, dt)
            obj.update(yaw=round(yaw, 3), vx_abs=round(vxa, 2), vz_abs=round(vza, 2),
                       state=motion_state(obj, moving))
            objects.append(assess(obj, risk_cfg, ego))
        self.headings.forget({a["id"] for a in self.agents})

        lanes = self._lanes()
        india, extra = india_reasoning.analyse(objects, lanes, ego)
        return {
            "type": "scene", "source": self.name, "t": round(self.t, 3),
            "frame_idx": int(self.t * self.fps), "n_frames": 0, "proc_ms": 0.0, "timing": {},
            "weather": self.weather, "ego": ego, "camera": None, "perception": None,
            "lanes": lanes, "india": india,
            "objects": objects, "summary": _summarise(objects, lanes, extra), "frame": None,
        }

    name = "sim"
    n_agents = 6
    EGO_V = 7.0     # ~25 km/h: other cars move at 1-9 m/s over the ground

    def _behave(self, a, dt):
        if "cut_in_at" in a and self.t > a["cut_in_at"]:
            a["vx"] = -math.copysign(1.2, a["lane"]) if abs(a["x"]) > 0.3 else 0.0
        # simple car-following: whoever is directly ahead of something slower backs off
        # (the ego "brakes" when a vehicle gets close -> near misses, not crashes)
        if a["cls"] not in ("person", "bicycle"):
            # distance to the nearest vehicle between this agent and the ego car
            gaps = [a["z"] - o["z"] for o in self.agents
                    if o is not a and abs(o["x"] - a["x"]) < 2.2 and o["z"] < a["z"]]
            if abs(a["x"]) < 2.2 and a["z"] > 0:
                gaps.append(a["z"] - 2.5)   # ego car at z = 0 (half a car length)
            if gaps and min(gaps) < 9:
                a["vz"] = min(a["vz"] + 4.0 * dt, 3.0)

    def _lanes(self):
        # synthetic lanes: the ego car weaves gently, so lane departure shows up now and then
        off = 0.75 * math.sin(self.t * 0.35)
        zs = [3 + i * 2.5 for i in range(24)]
        return {"left": [[round(-1.8 - off, 2), z] for z in zs], "right": [[round(1.8 - off, 2), z] for z in zs],
                "offset": round(off, 2), "width": 3.6,
                "departure": ("right" if off > 0 else "left") if abs(off) > 0.65 else None}

    def close(self):
        pass


class IndiaSimSource(SimSource):
    """Indian city street: left-hand traffic, no lane markings, heterogeneous road users.

    Ego crawls at ~4 m/s, so parked/standing things approach at about -4 m/s.
    Two-wheelers weave, autos dart sideways, cattle wander, pedestrians walk on the road,
    and oncoming traffic passes on the RIGHT (India drives on the left).
    """

    name = "sim_india"
    n_agents = 20
    EGO_V = 4.0     # city crawl, ~15 km/h

    def _spawn(self, initial=False):
        r = self.rng
        kind = r.choices(["motorcycle", "auto-rickshaw", "car", "bus", "person", "cattle", "bicycle", "oncoming"],
                         [0.32, 0.17, 0.14, 0.05, 0.11, 0.08, 0.06, 0.07])[0]
        z = r.uniform(8, 50) if initial else r.uniform(35, 55)
        a = {"cls": kind, "z": z, "vx": 0.0}
        if kind == "motorcycle":
            a.update(x=r.uniform(-4.0, 3.0), vz=r.uniform(-1.5, 2.5),
                     riders=r.choices([1, 2, 3, 4], [0.5, 0.36, 0.12, 0.02])[0], weave=r.uniform(0.6, 1.4))
        elif kind == "bicycle":
            a.update(x=r.uniform(-4.5, -3.0), vz=-self.EGO_V + 3.5, riders=1, weave=0.2)
        elif kind == "auto-rickshaw":
            a.update(x=r.uniform(-3.5, 1.5), vz=r.uniform(-2.5, 1.0), weave=0.9)
        elif kind in ("car", "bus"):
            a.update(x=r.uniform(-2.5, 0.5), vz=r.uniform(-2.0, 1.5), weave=0.2)
        elif kind == "oncoming":
            a.update(cls=r.choice(["car", "auto-rickshaw", "bus", "motorcycle"]), x=r.uniform(3.2, 4.8),
                     vz=-self.EGO_V - r.uniform(4, 8), weave=0.1)
            a["riders"] = 1 if a["cls"] == "motorcycle" else 0
        elif kind == "person":
            cross = r.random() < 0.45
            a.update(x=r.choice([-5.0, 5.0]) if cross else r.uniform(-5.0, -3.6),
                     vz=-self.EGO_V + (0 if cross else 1.2), weave=0.0)
            if cross:
                a["vx"] = 1.2 if a["x"] < 0 else -1.2
        else:  # cattle standing or ambling, sometimes on the road itself
            a.update(x=r.uniform(-4.5, 2.0), vz=-self.EGO_V + r.uniform(0, 0.6), weave=0.35)
        if a["cls"] != "motorcycle" and kind != "oncoming":
            a.setdefault("riders", 0)
        if a["cls"] in ("car", "bus", "auto-rickshaw") and any(
                abs(o["x"] - a["x"]) < 2.2 and abs(o["z"] - a["z"]) < 8 for o in self.agents):
            return
        a["id"] = self.next_id
        self.next_id += 1
        self.agents.append(a)

    def _behave(self, a, dt):
        r = self.rng
        w = a.get("weave", 0)
        if w and a["cls"] != "person":
            # random-walk lateral motion: weaving bikes, darting autos, wandering cows
            a["vx"] += r.gauss(0, w) * dt * 3
            a["vx"] = max(-w * 1.5, min(w * 1.5, a["vx"]))
            if a["x"] < -5 or a["x"] > 5:
                a["vx"] = -0.8 * math.copysign(1, a["x"])
        # the ego car brakes for anything right in front of it (so the sim shows near misses)
        if abs(a["x"]) < 1.6 and 0 < a["z"] < 7 and a["x"] < 3:
            a["vz"] = min(a["vz"] + 5.0 * dt, 2.5)

    def _lanes(self):
        return {"left": None, "right": None, "offset": None, "width": None, "departure": None}
