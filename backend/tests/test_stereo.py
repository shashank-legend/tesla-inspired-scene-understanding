"""Tests for binocular depth (synthetic pairs with exact ground truth)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from app.config import CameraConfig  # noqa: E402
from app.perception.geometry import MonoGeometry  # noqa: E402
from app.perception.stereo import StereoDepth, StereoMatcher, split_side_by_side  # noqa: E402
from evaluate_stereo import CAM, H, W, render_pair  # noqa: E402
from evaluate import project_box  # noqa: E402


def test_split_side_by_side():
    f = np.zeros((10, 20, 3), np.uint8); f[:, 10:] = 255
    l, r = split_side_by_side(f)
    assert l.shape == r.shape == (10, 10, 3) and l.max() == 0 and r.min() == 255


@pytest.mark.parametrize("z", [10.0, 25.0])
def test_stereo_recovers_range_of_object(z):
    rng = np.random.default_rng(1)
    geom = MonoGeometry(CAM, W, H)
    B = 0.54
    m = StereoMatcher(geom.f, B, max_disp=int(geom.f * B / 4) + 16)
    left, right, boxes = render_pair(geom, B, [("car", 0.5, z)], rng)
    sd = m.box_depth(m.disparity(left, right), boxes[0][2])
    assert sd is not None and sd.z == pytest.approx(z, rel=0.06)
    assert sd.sigma > 0 and 0 < sd.coverage <= 1


def test_box_depth_rejects_empty_disparity():
    m = StereoMatcher(900.0, 0.5)
    assert m.box_depth(np.zeros((100, 100), np.float32), (10, 10, 60, 60)) is None


def test_stereo_sigma_grows_quadratically_with_range():
    m = StereoMatcher(900.0, 0.5)
    near = m.box_depth(np.full((200, 200), 900 * 0.5 / 10, np.float32), (50, 50, 150, 150))
    far = m.box_depth(np.full((200, 200), 900 * 0.5 / 40, np.float32), (50, 50, 150, 150))
    assert far.sigma / near.sigma == pytest.approx(16, rel=0.01)


def test_fusion_trusts_precise_stereo_over_bad_mono():
    geom = MonoGeometry(CAM, W, H)
    box = project_box(geom, "car", 0.0, 30.0, 0.0)
    x1, y1, x2, y2 = box
    bad = (x1, y1, x2, y2 + 25)                       # mono ground cue is now wrong
    _, z_mono, _ = geom.locate("car", bad)
    _, z_fused, _ = geom.locate("car", bad, StereoDepth(z=30.0, sigma=0.3, coverage=1.0))
    assert abs(z_fused - 30.0) < abs(z_mono - 30.0)
    assert abs(z_fused - 30.0) < 1.0


def test_fusion_without_stereo_is_unchanged():
    geom = MonoGeometry(CAM, W, H)
    box = project_box(geom, "car", 1.0, 20.0, 0.0)
    assert geom.locate("car", box) == geom.locate("car", box, None)


def test_neural_depth_box_median_and_fusion():
    from app.perception.depth import box_depth_from_map
    depth = np.full((200, 200), 30.0, np.float32)
    depth[:, :20] = 3.0                                   # background clutter must not matter
    d = box_depth_from_map(depth, (60, 40, 140, 160))
    assert d.z == pytest.approx(30.0) and d.sigma == pytest.approx(0.12 * 30.0)
    assert box_depth_from_map(np.zeros((50, 50), np.float32), (10, 10, 40, 40)) is None
    geom = MonoGeometry(CAM, W, H)
    box = project_box(geom, "car", 0.0, 30.0, 0.0)
    x1, y1, x2, y2 = box
    _, z_bad, _ = geom.locate("car", (x1, y1, x2, y2 + 25))
    _, z_fused, _ = geom.locate("car", (x1, y1, x2, y2 + 25), learned=StereoDepth(30.0, 1.0, 1.0))
    assert abs(z_fused - 30) < abs(z_bad - 30)


def test_depth_estimator_disabled_is_inert():
    from app.perception.depth import DepthEstimator
    e = DepthEstimator(enabled=False)
    e.submit(np.zeros((10, 10, 3), np.uint8), 0.0)
    assert e.latest(0.0) is None and not e.enabled
