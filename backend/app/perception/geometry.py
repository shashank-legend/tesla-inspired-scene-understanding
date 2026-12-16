"""Module 2 - Monocular 3D localisation (image pixels -> metres on the road).

We have ONE camera and no lidar, so distance is estimated from two independent cues
and fused:

1. Ground-plane cue  : the bottom of the box touches the road. With a pinhole camera at
                       height h, a road point that appears dy pixels below the horizon
                       is at distance  Z = f * h / dy.
2. Size-prior cue    : a car is ~1.8 m wide. If it appears w pixels wide, then
                       Z = f * W_real / w   (same for height).

The ground cue is precise up close but explodes near the horizon; the size cue is
noisy but stable far away. We weight them by their expected reliability.

World frame used everywhere (ego car at origin):
    x = metres to the right,  z = metres ahead.
"""
from __future__ import annotations

import math

from ..config import SIZE_PRIORS, CameraConfig


class MonoGeometry:
    def __init__(self, cam: CameraConfig, img_w: int, img_h: int):
        self.cam = cam
        self.w, self.h = img_w, img_h
        self.f = (img_w / 2) / math.tan(math.radians(cam.hfov_deg) / 2)  # focal length in px
        self.cx = img_w / 2
        self.horizon_y = img_h * cam.horizon_ratio

    def locate(self, cls_name: str, bbox, stereo=None, learned=None) -> tuple[float, float, float]:
        """Return (x, z, confidence) in metres for a bounding box.

        `stereo` (binocular) and `learned` (neural metric depth) are optional extra measurements
        (StereoDepth-like: z, sigma), fused with the geometric estimate by inverse-variance weighting: whichever is expected to be more
        precise at this range dominates (stereo up close, mono cues when disparity is tiny)."""
        x1, y1, x2, y2 = bbox
        bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)

        estimates = []  # (distance, weight)

        # 1) ground-plane cue
        dy = y2 - self.horizon_y
        if dy > 4:
            z_ground = self.f * self.cam.height_m / dy
            # reliability falls as the contact point approaches the horizon
            w_ground = min(1.0, dy / (0.25 * self.h)) * 2.0
            # boxes cut by the image bottom don't show the true contact point
            if y2 >= self.h - 2:
                w_ground *= 0.3
            estimates.append((z_ground, w_ground))

        # 2) size-prior cue (width and height)
        prior = SIZE_PRIORS.get(cls_name)
        if prior:
            W, H = prior
            estimates.append((self.f * H / bh, 1.0))
            # width is unreliable for side-on vehicles; aspect ratio tells us how side-on
            side_on = bw / bh > 1.6 and cls_name in ("car", "bus", "truck")
            estimates.append((self.f * W / bw, 0.3 if side_on else 0.8))

        if not estimates:
            return 0.0, 50.0, 0.0

        wsum = sum(w for _, w in estimates)
        z = sum(d * w for d, w in estimates) / wsum
        z = max(1.0, min(z, 120.0))

        # agreement between cues = confidence
        spread = max(d for d, _ in estimates) - min(d for d, _ in estimates)
        conf = 1.0 / (1.0 + spread / max(z, 1.0))

        cues = [c for c in (stereo, learned) if c is not None]
        if cues:
            sig_m = max(0.07 * z, 0.5) / math.sqrt(max(conf, 0.2))     # monocular 1-sigma (empirical)
            wm = 1 / sig_m ** 2
            ws = [1 / max(c.sigma, 0.1) ** 2 for c in cues]
            wsum = wm + sum(ws)
            z = max(1.0, min((wm * z + sum(w * c.z for w, c in zip(ws, cues))) / wsum, 120.0))
            conf = max(conf, min(1.0, 1.0 / (1.0 + math.sqrt(1 / wsum) / z * 5)))

        u = (x1 + x2) / 2
        x = (u - self.cx) * z / self.f
        return x, z, conf
