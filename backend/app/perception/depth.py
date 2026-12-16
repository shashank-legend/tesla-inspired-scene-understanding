"""Module 2c - Learned monocular METRIC depth (Depth Anything V2, outdoor, open weights).

Tesla's networks learn depth from fleet video. We use the closest free equivalent: a
pretrained metric-depth transformer (Depth-Anything-V2-Metric-Outdoor, trained on synthetic
driving + real data, 25 M parameters, Apache-2.0). It produces a dense depth map in metres
(depth along the optical axis, the same Z our geometry uses). The depth of a detected object
is the median over the lower-central part of its box and becomes one more cue in the
inverse-variance fusion (geometry.py), next to the ground-plane, size-prior and stereo cues.

The model runs in a background thread at its own pace (about 10 fps on an Apple GPU; off on CPU-only machines), exactly like the CLIP verifier, so video playback never waits for it. Objects
use the newest depth map that is at most MAX_AGE_S old.
"""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np

from .stereo import StereoDepth

MODEL = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
MAX_AGE_S = 0.9          # ignore depth maps older than this (objects have moved)
MIN_INTERVAL_S = 0.4     # throttle: at full speed the depth thread starves YOLO / lanes of CPU (measured 6x slowdown)
REL_SIGMA = 0.12         # assumed 1-sigma relative error: conservative until validated on KITTI
                         # (compare_depth.py saw up to +35 % vs. the flat-road geometry at 5-20 m)
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


def pick_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def box_depth_from_map(depth: np.ndarray, bbox, rel_sigma: float = REL_SIGMA) -> StereoDepth | None:
    """Median metric depth of the lower-central region of a box (nearest the road)."""
    x1, y1, x2, y2 = bbox
    h, w = depth.shape
    bw, bh = x2 - x1, y2 - y1
    xa, xb = int(max(0, x1 + 0.3 * bw)), int(min(w, x2 - 0.3 * bw))
    ya, yb = int(max(0, y1 + 0.5 * bh)), int(min(h, y2 - 0.05 * bh))
    if xb - xa < 2 or yb - ya < 2:
        return None
    patch = depth[ya:yb, xa:xb]
    patch = patch[np.isfinite(patch) & (patch > 0.5)]
    if patch.size < 8:
        return None
    z = float(np.median(patch))
    return StereoDepth(z=z, sigma=max(rel_sigma * z, 0.3), coverage=1.0)


class DepthEstimator:
    """Background-thread depth model. submit(frame) never blocks; latest() returns the newest map."""

    def __init__(self, enabled: bool = True, input_h: int = 518, model: str = MODEL, allow_cpu: bool = False):
        self.enabled = False
        self.ms = 0.0
        self.device = "cpu"
        self._lock = threading.Lock()
        self._pending = None
        self._result = None            # (depth_map, t_video)
        self._wake = threading.Event()
        if not enabled:
            return
        try:
            import torch
            from transformers import AutoModelForDepthEstimation
            self.device = pick_device()
            self.model = AutoModelForDepthEstimation.from_pretrained(model).eval().to(self.device)
            self.torch = torch
            # The metric scale is only right at the training resolution (518 px high): at 224 / 308 the
            # depths drift by 30-50 % (measured). At 518 px a CPU needs ~2 s per frame, too slow
            # for live video, so the model is switched off on CPU-only machines unless forced.
            if self.device == "cpu" and not allow_cpu:
                print("Learned depth off: no GPU (cuda/mps). Set DEPTH=force to run it on the CPU at ~0.5 fps.")
                return
            self.input_h = input_h
            self.enabled = True
        except Exception as e:           # missing transformers / no network: degrade gracefully
            print(f"Learned depth disabled: {e}")
            return
        self._alive = True
        threading.Thread(target=self._loop, daemon=True).start()

    # ---- public API -------------------------------------------------------------------------
    def submit(self, frame: np.ndarray, t_video: float):
        if not self.enabled:
            return
        with self._lock:
            self._pending = (frame, t_video)
        self._wake.set()

    def latest(self, t_video: float):
        """Newest depth map (full frame resolution) if it is fresh enough, else None."""
        with self._lock:
            r = self._result
        if r is None or abs(t_video - r[1]) > MAX_AGE_S:
            return None
        return r[0]

    def close(self):
        self._alive = False
        self._wake.set()

    # ---- worker -----------------------------------------------------------------------------
    def infer(self, frame_bgr: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        ih = self.input_h
        iw = int(round(w * ih / h / 14)) * 14
        ih = (ih // 14) * 14
        rgb = cv2.cvtColor(cv2.resize(frame_bgr, (iw, ih), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = ((rgb.astype(np.float32) / 255.0 - _MEAN) / _STD).transpose(2, 0, 1)[None]
        with self.torch.no_grad():
            d = self.model(pixel_values=self.torch.from_numpy(x).to(self.device)).predicted_depth
        d = d[0].float().cpu().numpy()
        return cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)

    def _loop(self):
        while self._alive:
            self._wake.wait(1.0)
            self._wake.clear()
            with self._lock:
                job, self._pending = self._pending, None
            if job is None:
                continue
            frame, t = job
            t0 = time.perf_counter()
            try:
                d = self.infer(frame)
            except Exception as e:
                print("depth inference failed:", e)
                continue
            self.ms = (time.perf_counter() - t0) * 1000
            time.sleep(max(0.0, MIN_INTERVAL_S - self.ms / 1000))
            with self._lock:
                self._result = (d, t)
