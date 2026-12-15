"""Module 9 - Zero-shot verification of road users with CLIP (no training data needed).

YOLO was trained on COCO, which has no auto-rickshaws or e-rickshaws. On Indian roads it
calls an auto a "truck 0.29", a "car 0.18" or a "motorcycle" (because of the people
sitting inside), and it sometimes calls a stone wall a "truck". Measured on the included
clips, CLIP ViT-B/32 (a vision-language model) labels those same crops correctly as
"auto rickshaw" with > 0.9 confidence, and walls / mirrors as background.

CLIP is too slow to run on every box of every frame on a CPU (~70 ms per crop), so:
  * each vehicle TRACK is checked only a few times (its answer is remembered by track id),
  * the biggest (closest) unverified tracks go first,
  * it runs in a background thread with a duty-cycle limit, so the video never waits.

If the `clip` package or its weights are missing, the module disables itself and the
colour + shape auto cue in india.py is used instead.
"""
from __future__ import annotations

import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np

CHECK_CLASSES = {"car", "truck", "bus", "motorcycle"}
VOTES_NEEDED = 2          # CLIP looks at a track this many times (a few frames apart)
RECHECK_FRAMES = 6

# prompt ensembles; probabilities of all prompts of a class are summed
PROMPTS = {
    "auto-rickshaw": ["a photo of an auto rickshaw", "a photo of a yellow and black three-wheeler tuk-tuk",
                      "a photo of a green and yellow auto rickshaw", "a photo of an Indian electric rickshaw"],
    "car": ["a photo of a car", "a photo of an SUV"],
    "truck": ["a photo of a truck", "a photo of a lorry"],
    "bus": ["a photo of a bus"],
    "motorcycle": ["a photo of a motorcycle or scooter", "a photo of a person riding a motorbike"],
    "background": ["a photo of a wall", "a photo of a building", "a photo of trees",
                   "a photo of an empty road", "a photo of a shop front", "a photo of a car side mirror"],
}


class RoadUserClassifier:
    def __init__(self, weights_dir: Path, enabled: bool = True, duty: float = 0.4):
        self.ok = False
        self.duty = duty
        self.lock = threading.Lock()
        self.votes: dict[int, np.ndarray] = {}     # track id -> summed class probabilities
        self.count: dict[int, int] = {}
        self.asked: dict[int, int] = {}            # track id -> frame index of the last request
        self.pending: set[int] = set()
        self.q: queue.Queue = queue.Queue(maxsize=4)
        self.classes = list(PROMPTS)
        self.ms = 0.0                              # last batch time per crop (for the HUD)
        if not enabled:
            return
        try:
            import clip
            import torch
            self.torch = torch
            self.model, self.pre = clip.load("ViT-B/32", device="cpu", download_root=str(weights_dir))
            self.model.eval()
            texts, owner = [], []
            for k, ps in PROMPTS.items():
                for p in ps:
                    texts.append(p)
                    owner.append(self.classes.index(k))
            with torch.no_grad():
                t = self.model.encode_text(clip.tokenize(texts))
                self.text = t / t.norm(dim=-1, keepdim=True)
            self.owner = np.array(owner)
            self.ok = True
        except Exception as e:      # missing package / weights: fall back to the colour cue
            print("CLIP classifier disabled:", e)
            return
        threading.Thread(target=self._worker, daemon=True).start()

    # ------------------------------------------------------------ public API
    def request(self, frame, dets, frame_idx: int, max_new: int = 2):
        """Queue crops of tracks that still need a verdict (non-blocking)."""
        if not self.ok:
            return
        h, w = frame.shape[:2]
        cands = []
        with self.lock:
            for d in dets:
                if d.cls_name not in CHECK_CLASSES or d.track_id in self.pending:
                    continue
                if self.count.get(d.track_id, 0) >= VOTES_NEEDED:
                    continue
                if frame_idx - self.asked.get(d.track_id, -999) < RECHECK_FRAMES:
                    continue
                x1, y1, x2, y2 = d.bbox
                area = (x2 - x1) * (y2 - y1)
                if area < 500:                     # too small to say anything useful
                    continue
                cands.append((-area, d))
        cands.sort(key=lambda c: c[0])
        for _, d in cands[:max_new]:
            x1, y1, x2, y2 = d.bbox
            pad = 0.08 * max(x2 - x1, y2 - y1)
            crop = frame[int(max(y1 - pad, 0)):int(min(y2 + pad, h)), int(max(x1 - pad, 0)):int(min(x2 + pad, w))]
            if crop.size == 0:
                continue
            try:
                self.q.put_nowait((d.track_id, cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
            except queue.Full:
                break
            with self.lock:
                self.pending.add(d.track_id)
                self.asked[d.track_id] = frame_idx

    def verdict(self, track_id: int):
        """(class, probability, n_votes) or None if CLIP hasn't seen this track yet."""
        with self.lock:
            v = self.votes.get(track_id)
            n = self.count.get(track_id, 0)
        if v is None:
            return None
        p = v / n
        k = int(p.argmax())
        return self.classes[k], float(p[k]), n

    def prob(self, track_id: int, cls: str) -> float:
        with self.lock:
            v = self.votes.get(track_id)
            n = self.count.get(track_id, 0)
        return 0.0 if v is None else float(v[self.classes.index(cls)] / n)

    def forget(self, alive_ids):
        with self.lock:
            for tid in [t for t in self.asked if t not in alive_ids and t not in self.pending]:
                self.votes.pop(tid, None)
                self.count.pop(tid, None)
                self.asked.pop(tid, None)

    def reset(self):
        with self.lock:
            self.votes.clear()
            self.count.clear()
            self.asked.clear()
        # pending crops still finish; their (old) ids are harmless after a tracker reset

    # ------------------------------------------------------------ background thread
    def _worker(self):
        from PIL import Image
        torch = self.torch
        while True:
            batch = [self.q.get()]
            while len(batch) < 4:
                try:
                    batch.append(self.q.get_nowait())
                except queue.Empty:
                    break
            t0 = time.perf_counter()
            try:
                with torch.no_grad():
                    x = torch.stack([self.pre(Image.fromarray(c)) for _, c in batch])
                    img = self.model.encode_image(x)
                    img = img / img.norm(dim=-1, keepdim=True)
                    probs = (100.0 * img @ self.text.T).softmax(-1).numpy()
            except Exception as e:
                print("CLIP error:", e)
                with self.lock:
                    for tid, _ in batch:
                        self.pending.discard(tid)
                continue
            per_class = np.zeros((len(batch), len(self.classes)))
            for j in range(len(self.classes)):
                per_class[:, j] = probs[:, self.owner == j].sum(1)
            with self.lock:
                for (tid, _), p in zip(batch, per_class):
                    self.votes[tid] = self.votes.get(tid, 0) + p
                    self.count[tid] = self.count.get(tid, 0) + 1
                    self.pending.discard(tid)
            took = time.perf_counter() - t0
            self.ms = took * 1000 / len(batch)
            # duty-cycle limit: leave the CPU to YOLO most of the time
            time.sleep(took * (1 - self.duty) / self.duty)
