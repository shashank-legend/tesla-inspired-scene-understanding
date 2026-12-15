"""Module 8 - Ego-motion: how fast is OUR car moving, and is it turning?

Without this, the 3D world always looks like it is driving forward, even when the car is
standing at a signal. We measure ego speed from the video itself (visual odometry on the
road surface), no GPS / CAN bus needed.

Model: the same flat-road pinhole camera as geometry.py. A road point at distance Z
appears dy = v - v_h = f*h/Z pixels below the horizon and dx = f*X/Z pixels right of the
centre. If the car drives forward by d metres (Z -> Z - d) the point slides DOWN and
OUTWARD in the image:

        dy' = dy / (1 - d*dy/(f*h))        dx' = dx * dy'/dy

So for every candidate distance d we can predict the whole next road image from the
previous one (a "ground-plane warp"). We try a range of speeds and keep the one whose warp
matches the real next frame best (direct / photometric visual odometry).

Why not just track feature points? On a smooth highway almost all texture is lane LINES.
Driving forward slides a line along itself, so per-point optical flow on lines is
ambiguous and mostly reads "no motion" (the aperture problem). The photometric search
doesn't care: a line matches equally well for every speed, so only real 2D texture (dash
ends, cracks, road grain) decides the answer.

Camera shake (pitch) and turning (yaw) shift the far scene as a whole; they are measured
first by phase correlation on a band around the horizon, where forward motion barely
moves anything. The horizontal shift gives the yaw rate.
"""
import math

import cv2
import numpy as np

WORK_W = 320          # odometry runs on a small grey image (fast on a CPU)
V_MAX = 40.0          # m/s searched (144 km/h)


class EgoMotion:
    def __init__(self, img_w: int, img_h: int, bottom_crop: float):
        self.scale = WORK_W / img_w
        self.w, self.h = WORK_W, int(round(img_h * self.scale))
        self.bottom = int(self.h * bottom_crop) - 2
        self.prev = None
        self.prev_t = None
        self.speed = 0.0          # m/s, smoothed, >= 0
        self.yaw_rate = 0.0       # rad/s, + = turning right
        self.moving = False
        self.quality = 0.0        # 0..1, how clearly the best speed beats the others
        self._raw = []            # recent raw speeds (median filter)
        self._grid = None

    def reset(self):
        self.prev = None
        self.prev_t = None
        self.speed = self.yaw_rate = 0.0
        self.moving = False
        self._raw.clear()
        self._n = 0

    # ------------------------------------------------------------------ helpers
    def _rotation(self, prev, cur, hy):
        """Global image shift (dx, dy) of the far scene = yaw (dx) and pitch (dy)."""
        y0 = int(max(hy - 0.10 * self.h, 0))
        y1 = int(min(hy + 0.05 * self.h, self.h))
        if y1 - y0 < 16:
            return 0.0, 0.0, 0.0
        a = np.float32(prev[y0:y1])
        b = np.float32(cur[y0:y1])
        win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
        (sx, sy), resp = cv2.phaseCorrelate(a, b, win)
        if resp < 0.08:           # featureless band (fog, sky): don't trust it
            return 0.0, 0.0, resp
        return float(sx), float(sy), resp

    def _warp_error(self, prev, cur, d, fh, hy, sx, sy, weight, top):
        """Photometric error of predicting `cur` from `prev` after driving d metres."""
        gx, gy = self._grid
        dy_c = gy - sy - hy                              # current pixel, shake removed
        dy_p = dy_c / (1.0 + d * dy_c / fh)              # where that road point was before
        map_y = (hy + dy_p).astype(np.float32)
        map_x = (self.w / 2 + (gx - sx - self.w / 2) * (dy_p / dy_c)).astype(np.float32)
        warped = cv2.remap(prev, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        err = np.abs(warped.astype(np.float32) - cur[top:self.bottom].astype(np.float32))
        # truncated (robust) loss: an unmasked moving object can only add a bounded penalty
        np.minimum(err, 30.0, out=err)
        return float((err * weight).sum() / (weight.sum() + 1e-6))

    # ------------------------------------------------------------------ main
    def update(self, frame, t: float, horizon_y: float, f: float, cam_h: float, boxes=()):
        g = cv2.cvtColor(cv2.resize(frame, (self.w, self.h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(g, (3, 3), 0)
        prev, prev_t = self.prev, self.prev_t
        self.prev, self.prev_t = g, t
        if prev is None or t - prev_t <= 1e-3:
            return self.state()
        dt = min(t - prev_t, 0.5)

        hy = horizon_y * self.scale
        fh = f * self.scale * cam_h
        top = int(min(max(hy + 0.06 * self.h, 0), self.bottom - 12))
        sx, sy, _ = self._rotation(prev, g, hy)

        # pixel grid of the road region in the CURRENT frame
        rows = np.arange(top, self.bottom, dtype=np.float32)
        cols = np.arange(self.w, dtype=np.float32)
        self._grid = np.meshgrid(cols, rows)
        if np.any(self._grid[1] - sy - hy <= 1):
            return self._observe(None, 0.0, dt)

        # weight = 2D texture (min eigenvalue of the structure tensor), so lines don't vote
        cur_roi = g[top:self.bottom]
        weight = cv2.cornerMinEigenVal(cur_roi, 5, 3)
        weight = np.minimum(weight, np.percentile(weight, 98))
        # road users move by themselves: mask their boxes out
        # (generous margin, and extra below the box: bumpers and shadows stick out of it)
        for x1, y1, x2, y2 in boxes:
            bw, bh = (x2 - x1) * self.scale, (y2 - y1) * self.scale
            r0 = int(y1 * self.scale - 0.1 * bh) - top - 3
            r1 = int(y2 * self.scale + 0.25 * bh) - top + 4
            c0, c1 = int(x1 * self.scale - 0.12 * bw) - 3, int(x2 * self.scale + 0.12 * bw) + 3
            weight[max(r0, 0):max(r1, 0), max(c0, 0):max(c1, 0)] = 0
        if weight.sum() < 1e-3:
            return self._observe(None, 0.0, dt)

        err = lambda d: self._warp_error(prev, g, d, fh, hy, sx, sy, weight, top)
        # 1) global coarse-to-fine search over the distance driven
        d_max = V_MAX * dt
        ds = np.linspace(0.0, d_max, 21)
        errs = np.array([err(d) for d in ds])
        k = int(errs.argmin())
        fine = np.linspace(ds[max(k - 1, 0)], ds[min(k + 1, len(ds) - 1)], 9)
        ferrs = np.array([err(d) for d in fine])
        g_best, g_err = float(fine[ferrs.argmin()]), float(ferrs.min())
        best, ebest = g_best, g_err

        # 2) physics window. Repeating road paint (3 m dashes) creates ALIASES: a dash end
        #    shifted by one dash length matches the other end, so the global minimum can be
        #    a wrong speed. A real car cannot change speed by more than ~7 m/s^2, so once we
        #    are tracking we search only the speeds reachable since the last frame, and only
        #    jump to a far-away global minimum if it is clearly better several times in a row.
        if getattr(self, "_n", 0) >= 4:
            d_pred = self.speed * dt
            wnd = (7.0 * dt + 0.8) * dt
            loc = np.linspace(max(d_pred - wnd, 0.0), d_pred + wnd, 9)
            lerrs = np.array([err(d) for d in loc])
            l_best, l_err = float(loc[lerrs.argmin()]), float(lerrs.min())
            far = abs(g_best - l_best) > 2 * wnd
            self._relock = getattr(self, "_relock", 0) + 1 if (far and g_err < 0.92 * l_err) else 0
            if self._relock < 3:
                best, ebest = l_best, l_err

        # confidence: how much better the best speed is than standing still / the average
        e0, emean = errs[0], float(errs.mean())
        quality = float(np.clip((emean - ebest) / (emean + 1e-6) * 6, 0, 1))
        raw_speed = best / dt
        if e0 - min(ebest, g_err) < 0.02 * e0:   # standing still explains the image just as well
            raw_speed = 0.0
        yaw_rate = math.atan2(-sx, f * self.scale) / dt    # far scene shifts left when we turn right
        return self._observe(raw_speed, yaw_rate, dt, quality)

    def _observe(self, raw_speed, yaw_rate, dt, quality=0.0):
        self.quality = 0.85 * self.quality + 0.15 * quality
        if raw_speed is None:                # no usable texture: keep the last estimate
            return self.state()
        self._raw.append(float(raw_speed))
        if len(self._raw) > 7:
            self._raw.pop(0)
        med = float(np.median(self._raw))
        k = 1 - math.exp(-dt / 0.6)          # ~0.6 s time constant: a car can't jump in speed
        # physics: a car accelerates / brakes at most ~6 m/s^2, so cap the change per step
        # (low-confidence measurements may move the estimate even less)
        a_max = 6.0 * (0.4 + 0.6 * min(quality * 2, 1.0))
        self._n = getattr(self, "_n", 0) + 1
        if self._n < 12:                     # start-up: the clip may begin at highway speed
            self.speed = med if self._n < 4 else self.speed + (med - self.speed) * 0.5
        else:
            self.speed += float(np.clip((med - self.speed) * k, -a_max * dt, a_max * dt))
        self.yaw_rate += (float(np.clip(yaw_rate, -1.0, 1.0)) - self.yaw_rate) * (1 - math.exp(-dt / 0.4))
        # hysteresis so the car doesn't flicker between stopped and creeping
        if self.moving and self.speed < 1.0:
            self.moving = False
        elif not self.moving and self.speed > 2.0:
            self.moving = True
        if not self.moving:
            self.yaw_rate *= 0.5
        return self.state()

    def state(self) -> dict:
        v = self.speed if self.moving else 0.0
        return {"speed": round(v, 2), "kmh": round(v * 3.6, 1), "yaw_rate": round(self.yaw_rate, 3),
                "moving": self.moving, "quality": round(self.quality, 2)}
