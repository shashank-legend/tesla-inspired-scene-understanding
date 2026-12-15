"""Unit tests for the geometry, Kalman filter, risk model and server (no GPU / video needed)."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from app.config import SIZE_PRIORS, CameraConfig, RiskConfig  # noqa: E402
from app.perception import kalman  # noqa: E402
from app.perception.geometry import MonoGeometry  # noqa: E402
from app.reasoning.risk import assess, required_decel, scaled  # noqa: E402

CAM = CameraConfig(hfov_deg=70, height_m=1.35, horizon_ratio=0.5)


def box_at(geom, cls, x, z):
    w, h = SIZE_PRIORS[cls]
    bottom = geom.horizon_y + geom.f * CAM.height_m / z
    top = geom.horizon_y + geom.f * (CAM.height_m - h) / z
    xc = geom.cx + geom.f * x / z
    return (xc - geom.f * w / z / 2, top, xc + geom.f * w / z / 2, bottom)


@pytest.mark.parametrize("z", [6, 12, 25, 50])
@pytest.mark.parametrize("x", [-3.0, 0.0, 2.5])
def test_geometry_roundtrip_noise_free(z, x):
    g = MonoGeometry(CAM, 1280, 720)
    xe, ze, conf = g.locate("car", box_at(g, "car", x, z))
    assert ze == pytest.approx(z, rel=0.03)
    assert xe == pytest.approx(x, abs=0.15 + 0.01 * z)
    assert 0 < conf <= 1


def test_geometry_clamps_unknown_class():
    g = MonoGeometry(CAM, 1280, 720)
    x, z, conf = g.locate("spaceship", (0, 0, 1, 1))
    assert z <= 120 and conf >= 0


def test_kalman_recovers_constant_velocity():
    trk = kalman.KalmanTrack(0.0, 40.0, 0.0)
    for i in range(1, 60):
        t = i / 15
        trk.update(0.0, 40.0 - 8.0 * t, t)
    assert trk.vel[1] == pytest.approx(-8.0, abs=0.4)


def test_kalman_velocity_hidden_for_new_tracks():
    trk = kalman.KalmanTrack(0.0, 20.0, 0.0)
    trk.update(0.0, 19.0, 0.1)
    assert trk.vel == (0.0, 0.0)


def test_kalman_gate_suppresses_outlier_but_reacquires():
    trk = kalman.KalmanTrack(0.0, 30.0, 0.0)
    for i in range(1, 20):
        trk.update(0.0, 30.0, i / 15)
    trk.update(0.0, 60.0, 20 / 15)              # one wild measurement
    assert trk.pos[1] < 36                      # barely moved
    for i in range(21, 40):                     # object genuinely jumped: must re-acquire
        trk.update(0.0, 60.0, i / 15)
    assert trk.pos[1] > 55


def obj(**kw):
    d = {"id": 1, "cls": "car", "x": 0.0, "z": 20.0, "vx": 0.0, "vz": 0.0}
    d.update(kw)
    return d


def test_required_decel_physics():
    assert required_decel(22.0, 10.0, 2.0) == pytest.approx(100 / 40)
    assert required_decel(20, 0.1, 2.0) is None
    assert required_decel(-5, 10, 2.0) is None


def test_risk_increases_as_object_approaches():
    cfg = RiskConfig()
    risks = [assess(obj(z=z, vz=-8.0), cfg)["risk"] for z in (60, 40, 25, 12)]
    assert risks == sorted(risks)


def test_level_escalates_to_danger_on_hard_braking_demand():
    cfg = RiskConfig()
    r = assess(obj(z=14.0, vz=-14.0), cfg)
    assert r["level"] == "danger"
    assert r["brake_decel"] > cfg.emergency_decel
    assert "braking" in r["reason"]


def test_object_outside_corridor_is_safe():
    r = assess(obj(x=6.0, z=30.0, vz=0.0), RiskConfig())
    assert r["level"] == "safe" and not r["in_path"]


def test_cut_in_is_predicted():
    r = assess(obj(x=3.0, z=15.0, vx=-2.0, vz=0.0), RiskConfig())
    assert r["in_path"] and "cutting in" in r["reason"]


def test_vulnerable_road_users_score_higher_than_cars():
    cfg = RiskConfig()
    car = assess(obj(z=15, vz=-4), cfg)["risk"]
    ped = assess(obj(cls="person", z=15, vz=-4), cfg)["risk"]
    cow = assess(obj(cls="cattle", z=15, vz=-4), cfg)["risk"]
    assert car < ped < cow or car < ped <= cow


def test_stray_animal_beside_lane_counts_as_in_path():
    assert assess(obj(cls="cattle", x=3.5, z=12.0), RiskConfig())["in_path"]
    assert not assess(obj(cls="car", x=3.5, z=12.0), RiskConfig())["in_path"]


def test_queue_while_stopped_is_not_flagged_danger():
    r = assess(obj(z=4.0, vz=0.0), RiskConfig(), ego={"moving": False})
    assert r["level"] != "danger"


def test_weather_scaling_warns_earlier_and_lowers_decel_limits():
    base = RiskConfig()
    rain = scaled(base, 1.5)
    assert rain.ttc_danger_s == pytest.approx(base.ttc_danger_s * 1.5)
    assert rain.emergency_decel == pytest.approx(base.emergency_decel / 1.5)
    o = dict(z=22.0, vz=-9.0)
    order = {"safe": 0, "caution": 1, "danger": 2}
    assert order[assess(obj(**o), rain)["level"]] >= order[assess(obj(**o), base)["level"]]


def test_risk_bounded_and_finite():
    cfg = RiskConfig()
    for z in (0.5, 1, 5, 50, 500):
        for vz in (-40, -5, 0, 5):
            r = assess(obj(z=z, vz=vz), cfg)
            assert 0.0 <= r["risk"] <= 1.0 and math.isfinite(r["risk"])


def test_sim_source_emits_valid_scene():
    from app.pipeline import IndiaSimSource, SimSource
    for cls in (SimSource, IndiaSimSource):
        src = cls()
        for _ in range(30):
            scene = src.next_scene()
        assert scene["type"] == "scene"
        assert {"objects", "summary", "ego", "lanes"} <= scene.keys()
        for o in scene["objects"]:
            assert o["level"] in ("safe", "caution", "danger")
            assert np.isfinite([o["x"], o["z"], o["risk"]]).all()


def test_server_endpoints():
    from fastapi.testclient import TestClient
    from app.server import app
    c = TestClient(app)
    assert c.get("/api/health").json() == {"status": "ok"}
    cfg = c.get("/api/config").json()
    assert cfg["risk"]["emergency_decel"] == 6.0 and cfg["weather_factors"]["fog"] == 1.7
    assert isinstance(c.get("/api/videos").json(), list)
