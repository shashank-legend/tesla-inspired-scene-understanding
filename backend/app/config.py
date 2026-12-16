"""Central configuration. Every tunable number lives here so it can be explained in the report."""
import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class CameraConfig:
    # Approximate dashcam geometry. Tune per video for better distances.
    hfov_deg: float = 70.0          # horizontal field of view of the camera
    height_m: float = 1.35          # camera height above the road
    horizon_ratio: float = 0.50     # horizon row as a fraction of image height (0 = top)
    pitch_deg: float = 0.0          # reserved: camera tilt (not used by the simple model)
    bottom_crop: float = 0.92       # rows below this fraction are bonnet / overlay text
    auto_calibrate: bool = True     # refine the horizon from the lane vanishing point
    # Binocular mode: the video is a side-by-side stereo pair (left | right), rectified.
    stereo_baseline_m: float = 0.0  # > 0 switches stereo depth on (ZED 2 = 0.12, KITTI = 0.54)
    stereo_scale: float = 0.5       # match on a downscaled pair for speed


@dataclass
class DetectorConfig:
    model: str = "yolo11n.pt"       # nano model -> runs on a laptop CPU
    imgsz: int = 640
    # Two thresholds: YOLO reports everything above `conf` so weak boxes can (a) keep an
    # existing track alive (ByteTrack's second stage) and (b) become auto-rickshaw candidates
    # for CLIP. A track is only SHOWN once it reached `confirm_conf` or CLIP verified it.
    conf: float = 0.10
    confirm_conf: float = 0.30
    tracker: str = str(Path(__file__).parent / "perception" / "bytetrack_india.yaml")
    clip: bool = True               # zero-shot CLIP verification (auto-rickshaws, false positives)
    clip_weights: str = str(Path(__file__).resolve().parents[1] / "weights" / "clip")
    # COCO class ids we care about for driving: person, bicycle, car, motorcycle, bus, truck,
    # traffic light, stop sign + animals found on Indian roads: dog, horse, sheep, cow, elephant
    classes: tuple = (0, 1, 2, 3, 5, 7, 9, 11, 16, 17, 18, 19, 20)


# Real-world size priors (width, height) in metres, used for monocular distance.
SIZE_PRIORS = {
    "person": (0.55, 1.70),
    "bicycle": (0.60, 1.60),
    "car": (1.80, 1.50),
    "motorcycle": (0.80, 1.50),
    "bus": (2.55, 3.20),
    "truck": (2.50, 3.00),
    "traffic light": (0.35, 0.90),
    "stop sign": (0.75, 0.75),
    # Indian road users (heights include riders for two-wheelers after rider fusion)
    "auto-rickshaw": (1.40, 1.75),
    "cattle": (1.20, 1.40),
    "dog": (0.35, 0.60),
}


@dataclass
class RiskConfig:
    lane_half_width_m: float = 1.8   # half width of the ego "corridor"
    horizon_s: float = 3.0           # how far ahead trajectories are predicted
    step_s: float = 0.25             # prediction step
    ttc_danger_s: float = 1.5
    ttc_caution_s: float = 3.5
    near_danger_m: float = 6.0
    near_caution_m: float = 15.0
    # Braking-demand model: the deceleration needed to stop before reaching the object,
    # a_req = v_closing^2 / (2 * (z - standstill_gap)). Comfortable braking is ~3 m/s^2,
    # a hard emergency stop on dry asphalt ~6-8 m/s^2.
    comfort_decel: float = 3.0
    emergency_decel: float = 6.0
    standstill_gap_m: float = 2.0


# Weather-aware risk: worse conditions -> longer stopping distance -> warn earlier.
# Multiplies the TTC and distance thresholds (dry road = 1.0).
WEATHER_FACTORS = {"day": 1.0, "night": 1.3, "rain": 1.5, "fog": 1.7}


@dataclass
class DepthConfig:
    # Learned metric depth (Depth Anything V2) as an extra distance cue. OFF by default: on a laptop GPU
    # it competes with YOLO (measured: detector 30 ms -> 160 ms) and is not yet validated on KITTI.
    # Enable with  DEPTH=1 ./start.sh   (weights, ~100 MB, download from Hugging Face on first use);
    # DEPTH=force also allows the (slow) CPU.
    enabled: bool = os.environ.get("DEPTH", "0") in ("1", "force")
    input_h: int = 518              # the model's training resolution: metric scale is wrong at other sizes
    force_cpu: bool = os.environ.get("DEPTH") == "force"


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    depth: DepthConfig = field(default_factory=DepthConfig)
    jpeg_quality: int = 70
    stream_width: int = 960          # width of the camera frame sent to the browser
    # Play videos in REAL TIME: if the CPU is slower than the video, skip up to this many
    # frames between processed ones (tracking + Kalman use true timestamps, so they cope).
    realtime: bool = True
    max_skip: int = 3


CONFIG = AppConfig()
