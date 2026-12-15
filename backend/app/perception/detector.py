"""Module 1 - Detection + multi-object tracking (YOLO11 + ByteTrack).

Input : a BGR video frame (numpy array)
Output: list of Detection(track_id, cls_name, conf, bbox_xyxy)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import DetectorConfig


@dataclass
class Detection:
    track_id: int
    cls_name: str
    conf: float
    bbox: tuple  # (x1, y1, x2, y2) in pixels
    riders: int = 0  # filled by rider fusion for two-wheelers (perception/india.py)


class Detector:
    def __init__(self, cfg: DetectorConfig):
        from ultralytics import YOLO  # imported lazily so sim mode works without torch

        self.cfg = cfg
        self.model = YOLO(cfg.model)
        self.names = self.model.names

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        res = self.model.track(
            frame,
            persist=True,              # keep track ids across calls
            tracker=self.cfg.tracker,
            imgsz=self.cfg.imgsz,
            conf=self.cfg.conf,
            classes=list(self.cfg.classes),
            agnostic_nms=True,         # one box per object even if it looks like bus AND truck
            verbose=False,
        )[0]
        out: list[Detection] = []
        if res.boxes is None or res.boxes.id is None:
            return out
        ids = res.boxes.id.int().tolist()
        clss = res.boxes.cls.int().tolist()
        confs = res.boxes.conf.tolist()
        boxes = res.boxes.xyxy.tolist()
        for tid, c, p, b in zip(ids, clss, confs, boxes):
            out.append(Detection(tid, self.names[c], float(p), tuple(b)))
        return out

    def reset(self):
        """Forget all tracks (call when the video loops or changes)."""
        predictor = getattr(self.model, "predictor", None)
        if predictor is not None and getattr(predictor, "trackers", None):
            for t in predictor.trackers:
                t.reset()
