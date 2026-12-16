"""Module 2b - Binocular (stereo) depth.

A rectified stereo pair gives DIRECT depth from disparity d (pixels):

        Z = f * B / d          (B = baseline in metres, f = focal length in pixels)

Depth error grows with the square of distance:   sigma_Z = Z^2 * sigma_d / (f * B)
so a stereo rig is excellent nearby and a long baseline buys range. That error model is
used to weight stereo against the monocular cues (inverse-variance fusion, see geometry.py).

Matching uses OpenCV semi-global block matching (SGBM): CPU only, no training. Any learned
matcher (RAFT-Stereo, IGEV, FoundationStereo) can replace `StereoMatcher.disparity` because
the rest of the pipeline only consumes a float disparity map in full-resolution pixels.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class StereoDepth:
    z: float            # metres
    sigma: float        # expected 1-sigma depth error, metres
    coverage: float     # fraction of the sampled pixels that had a valid disparity


class StereoMatcher:
    def __init__(self, focal_px: float, baseline_m: float, scale: float = 0.5,
                 max_disp: int = 128, sigma_d: float = 0.45):
        """scale < 1 matches on a downscaled pair (faster); disparities are rescaled back.
        sigma_d: expected disparity error in full-res pixels (SGBM sub-pixel ~0.3-0.6 px)."""
        self.f, self.B, self.scale, self.sigma_d = focal_px, baseline_m, scale, sigma_d
        nd = int(np.ceil(max_disp * scale / 16.0)) * 16
        self.sgbm = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=nd, blockSize=5,
            P1=8 * 5 * 5, P2=32 * 5 * 5, disp12MaxDiff=1, uniquenessRatio=10,
            speckleWindowSize=80, speckleRange=2, preFilterCap=31,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

    def disparity(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Float disparity map at the ORIGINAL resolution; invalid pixels are <= 0."""
        gl = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY) if left.ndim == 3 else left
        gr = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY) if right.ndim == 3 else right
        if self.scale != 1.0:
            gl = cv2.resize(gl, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
            gr = cv2.resize(gr, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        d = self.sgbm.compute(gl, gr).astype(np.float32) / 16.0
        if self.scale != 1.0:
            d = cv2.resize(d, (left.shape[1], left.shape[0]), interpolation=cv2.INTER_NEAREST) / self.scale
        return d

    def depth_map(self, disp: np.ndarray) -> np.ndarray:
        z = np.full(disp.shape, np.inf, np.float32)
        ok = disp > 0.5
        z[ok] = self.f * self.B / disp[ok]
        return z

    def box_depth(self, disp: np.ndarray, bbox, min_coverage: float = 0.15) -> StereoDepth | None:
        """Depth of a detected object = median disparity of the lower-central part of its box
        (that is the object's body nearest the road, least contaminated by background)."""
        x1, y1, x2, y2 = bbox
        h, w = disp.shape
        bw, bh = x2 - x1, y2 - y1
        xa, xb = int(max(0, x1 + 0.3 * bw)), int(min(w, x2 - 0.3 * bw))
        ya, yb = int(max(0, y1 + 0.5 * bh)), int(min(h, y2 - 0.05 * bh))
        if xb - xa < 2 or yb - ya < 2:
            return None
        patch = disp[ya:yb, xa:xb]
        valid = patch[patch > 0.5]
        cov = valid.size / patch.size
        if cov < min_coverage or valid.size < 8:
            return None
        d = float(np.median(valid))
        z = self.f * self.B / d
        sigma = z * z * self.sigma_d / (self.f * self.B)
        return StereoDepth(z=z, sigma=sigma, coverage=cov)


def split_side_by_side(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ZED / OAK style side-by-side frame -> (left, right)."""
    w = frame.shape[1] // 2
    return frame[:, :w], frame[:, w:2 * w]
