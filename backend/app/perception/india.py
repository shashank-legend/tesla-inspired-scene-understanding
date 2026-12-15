"""Module 6 - India-specific perception: making a COCO-trained detector understand Indian roads.

YOLO was trained on COCO (mostly Western scenes). On Indian roads it has blind spots, each
fixed here WITHOUT retraining, by reasoning on its outputs:

1. AUTO-RICKSHAWS are not a COCO class. YOLO reports them as a weak "truck 0.29" /
   "car 0.18" (often BELOW the normal 0.30 cut-off, so they used to vanish completely) or as
   a "motorcycle" with "riders" (the passengers inside). We therefore keep weak vehicle
   boxes as CANDIDATES and ask CLIP (classifier.py) what each track really is. A colour +
   shape cue (yellow / green livery, near-square silhouette) is the fallback without CLIP.
2. PASSENGERS: people sitting inside an auto are passengers, not pedestrians on the road.
3. RIDER FUSION. COCO sees a scooter with 3 people as 1 "motorcycle" + 3 "person" boxes,
   i.e. four separate road users. We assign each rider to the two-wheeler they overlap,
   giving ONE entity with a rider count. Side effect: TRIPLE-RIDING detection (3+ people
   on a two-wheeler is a traffic violation under the Motor Vehicles Act).
4. STRAY ANIMALS. COCO confuses cows with horse/sheep/elephant on Indian streets; all are
   merged into "cattle", an unpredictable road user (handled in reasoning/india.py).
5. FALSE POSITIVES: retaining walls, shop fronts and our own A-pillar / bonnet / mirror,
   which COCO likes to call "truck" or "car".

Track confirmation: a track is only shown once it has been seen with a normal confidence
(>= confirm_conf) at least once, or CLIP has verified it. After that, weaker detections of
the same track keep it alive (less flicker, like a real ADAS tracker).
"""
from __future__ import annotations

from collections import Counter, defaultdict

import cv2
import numpy as np

from .detector import Detection

ANIMAL_MAP = {"cow": "cattle", "horse": "cattle", "sheep": "cattle", "elephant": "cattle", "dog": "dog"}
TWO_WHEELERS = {"motorcycle", "bicycle"}
VEHICLES = {"car", "truck", "bus", "motorcycle"}
AUTO_CANDIDATES = {"car", "truck", "motorcycle", "bus"}


def _area(b):
    return max(b[2] - b[0], 0) * max(b[3] - b[1], 0)


def _inter(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    return max(x2 - x1, 0) * max(y2 - y1, 0)


class IndiaPerception:
    def __init__(self, img_w: int, img_h: int, classifier=None, confirm_conf: float = 0.30):
        self.w, self.h = img_w, img_h
        self.clf = classifier
        self.confirm_conf = confirm_conf
        self.auto_votes: dict[int, Counter] = defaultdict(Counter)
        self.max_conf: dict[int, float] = {}
        self.last_seen: dict[int, int] = {}
        self.stats = Counter()            # what was fixed this frame (for the HUD / report)

    def reset(self):
        self.auto_votes.clear()
        self.max_conf.clear()
        self.last_seen.clear()
        if self.clf:
            self.clf.reset()

    # ---------------------------------------------------------------- 0. ego occluders
    def drop_ego_occluders(self, dets):
        img_area = self.w * self.h
        keep = []
        for d in dets:
            bw = d.bbox[2] - d.bbox[0]
            if _area(d.bbox) > 0.30 * img_area or bw > 0.6 * self.w:
                continue        # a "vehicle" filling a third of the frame is our own car body
            keep.append(d)
        return keep

    # ---------------------------------------------------------------- 1. CLIP verification
    def verify(self, frame, dets, frame_idx):
        """Relabel autos, drop non-vehicles. Returns dets with .verified set where known."""
        if self.clf is None or not self.clf.ok:
            return dets
        self.clf.request(frame, dets, frame_idx)
        out = []
        for d in dets:
            d.verified = False
            if d.cls_name in AUTO_CANDIDATES:
                v = self.clf.verdict(d.track_id)
                if v is not None:
                    cls, p, n = v
                    p_auto = self.clf.prob(d.track_id, "auto-rickshaw")
                    # a bike crop often contains part of a neighbouring auto: for 'motorcycle'
                    # boxes demand more evidence and an auto-like (not tall and thin) shape
                    bw, bh = d.bbox[2] - d.bbox[0], d.bbox[3] - d.bbox[1]
                    need = 0.75 if d.cls_name == "motorcycle" else 0.45
                    if p_auto > need and (d.cls_name != "motorcycle" or bw / max(bh, 1) > 0.6):
                        d.cls_name = "auto-rickshaw"
                        d.verified = True
                        self.stats["auto (CLIP)"] += 1
                    elif cls == "background" and p > 0.55 and d.conf < 0.6:
                        self.stats["false positive removed"] += 1
                        continue                    # a wall / shop / mirror, not a vehicle
                    elif cls in VEHICLES and p > 0.6:
                        d.verified = True           # a real vehicle, even if YOLO was unsure
            out.append(d)
        return out

    # ---------------------------------------------------------------- 2. confirmation
    def confirm(self, dets):
        """Weak boxes only count once their track has been confirmed."""
        out = []
        for d in dets:
            m = max(self.max_conf.get(d.track_id, 0.0), d.conf)
            self.max_conf[d.track_id] = m
            if m >= self.confirm_conf or getattr(d, "verified", False):
                out.append(d)
        return out

    # ---------------------------------------------------------------- 3. passengers
    def absorb_passengers(self, dets):
        """People sitting inside an auto-rickshaw are its passengers."""
        autos = [d for d in dets if d.cls_name == "auto-rickshaw"]
        if not autos:
            return dets
        out = []
        for d in dets:
            if d.cls_name == "person":
                pa = _area(d.bbox) or 1
                host = next((a for a in autos if _inter(d.bbox, a.bbox) / pa > 0.6
                             and d.bbox[3] <= a.bbox[3] + 0.05 * (a.bbox[3] - a.bbox[1])), None)
                if host is not None:
                    host.passengers = getattr(host, "passengers", 0) + 1
                    self.stats["passenger merged"] += 1
                    continue
            out.append(d)
        for a in autos:
            a.riders = 0          # passengers of an auto are not a triple-riding violation
        return out

    def dedupe_autos(self, dets):
        """YOLO often puts two boxes on one auto (e.g. 'car' + 'truck', or 'motorcycle' for the
        driver's part). Once one of them is known to be an auto, any other VEHICLE box that is
        mostly inside it (or mostly covers it) is the same auto: keep only the auto."""
        autos = sorted([d for d in dets if d.cls_name == "auto-rickshaw"], key=lambda d: -_area(d.bbox))
        drop = set()
        for i, a in enumerate(autos):
            if id(a) in drop:
                continue
            for b in dets:
                if b is a or id(b) in drop or b.cls_name not in AUTO_CANDIDATES | {"auto-rickshaw"}:
                    continue
                if b.cls_name == "auto-rickshaw" and _area(b.bbox) > _area(a.bbox):
                    continue
                inter = _inter(a.bbox, b.bbox)
                # (a bike passing in front of an auto also overlaps it: demand more for bikes)
                inside = 0.85 if b.cls_name == "motorcycle" else 0.6
                if inter / (_area(b.bbox) or 1) > inside or inter / (_area(a.bbox) or 1) > 0.8:
                    drop.add(id(b))
                    self.stats["duplicate removed"] += 1
        return [d for d in dets if id(d) not in drop]

    # ---------------------------------------------------------------- 4. rider fusion
    def fuse_riders(self, dets):
        bikes = [d for d in dets if d.cls_name in TWO_WHEELERS]
        persons = [d for d in dets if d.cls_name == "person"]
        others = [d for d in dets if d.cls_name not in TWO_WHEELERS and d.cls_name != "person"]
        riders = {id(b): [] for b in bikes}
        free_persons = []
        for p in persons:
            best, score = None, 0.0
            pa = _area(p.bbox) or 1
            for b in bikes:
                # a rider's box overlaps the upper part of the bike and their feet are
                # level with the bike, not standing beside it
                bw, bh = b.bbox[2] - b.bbox[0], b.bbox[3] - b.bbox[1]
                ioa = _inter(p.bbox, b.bbox) / pa
                pcx = (p.bbox[0] + p.bbox[2]) / 2
                # rider's centre sits over the bike (not over a neighbour's bike), the rider
                # is not much wider than the bike, and their feet don't go below the wheels
                inside_x = b.bbox[0] + 0.1 * bw <= pcx <= b.bbox[2] - 0.1 * bw
                narrow = (p.bbox[2] - p.bbox[0]) < 1.2 * bw
                feet_ok = b.bbox[1] + 0.2 * bh <= p.bbox[3] <= b.bbox[3] + 0.1 * bh
                if ioa > 0.35 and inside_x and narrow and feet_ok and ioa > score:
                    best, score = b, ioa
            if best is None:
                free_persons.append(p)
            else:
                riders[id(best)].append(p)

        fused = []
        for b in bikes:
            rs = riders[id(b)]
            x1 = min([b.bbox[0]] + [r.bbox[0] for r in rs]); y1 = min([b.bbox[1]] + [r.bbox[1] for r in rs])
            x2 = max([b.bbox[2]] + [r.bbox[2] for r in rs]); y2 = max([b.bbox[3]] + [r.bbox[3] for r in rs])
            nd = Detection(b.track_id, b.cls_name, b.conf, (x1, y1, x2, y2))
            nd.riders = len(rs)
            fused.append(nd)
        return fused + free_persons + others

    # ---------------------------------------------------------------- 5. colour fallback
    def _auto_cue(self, frame, d) -> bool:
        x1, y1, x2, y2 = map(int, d.bbox)
        bw, bh = x2 - x1, y2 - y1
        if bw < 24 or bh < 24 or not (0.6 < bh / bw < 2.2):
            return False
        crop = frame[max(y1, 0):y2, max(x1, 0):x2]
        if crop.size == 0:
            return False
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        # measured on the included clips: auto boxes are 19-34 % "auto yellow",
        # other vehicles / people 0-5 %  ->  threshold 14 %
        yellow = (h >= 15) & (h <= 35) & (s > 80) & (v > 90)
        green = (h >= 40) & (h <= 85) & (s > 100) & (v > 70)
        frac_y, frac_g = yellow.mean(), green.mean()
        return frac_y > 0.14 or (frac_g > 0.18 and frac_y > 0.05)

    def label_autos_by_colour(self, frame, dets):
        for d in dets:
            if d.cls_name in AUTO_CANDIDATES and getattr(d, "riders", 0) == 0 and not getattr(d, "verified", False):
                votes = self.auto_votes[d.track_id]
                votes["auto" if self._auto_cue(frame, d) else "no"] += 1
                if votes["auto"] >= 2 and votes["auto"] >= 0.4 * sum(votes.values()):
                    d.cls_name = "auto-rickshaw"
                    self.stats["auto (colour)"] += 1
        return dets

    # ---------------------------------------------------------------- 6. animals
    @staticmethod
    def canonical_animals(dets):
        for d in dets:
            d.cls_name = ANIMAL_MAP.get(d.cls_name, d.cls_name)
        return dets

    def process(self, frame, dets, frame_idx: int = 0):
        self.stats = Counter()
        for d in dets:
            self.last_seen[d.track_id] = frame_idx
        dets = self.drop_ego_occluders(dets)
        dets = self.canonical_animals(dets)
        dets = self.verify(frame, dets, frame_idx)
        dets = self.confirm(dets)
        dets = self.label_autos_by_colour(frame, dets)
        dets = self.dedupe_autos(dets)
        dets = self.absorb_passengers(dets)
        dets = self.fuse_riders(dets)
        return dets

    def forget(self, frame_idx: int, max_age: int = 90):
        """Drop memory of tracks not seen for a while (ByteTrack never reuses an id)."""
        dead = [k for k, f in self.last_seen.items() if frame_idx - f > max_age]
        for k in dead:
            del self.last_seen[k]
            self.max_conf.pop(k, None)
            self.auto_votes.pop(k, None)
        if self.clf and dead:
            self.clf.forget(set(self.last_seen))
