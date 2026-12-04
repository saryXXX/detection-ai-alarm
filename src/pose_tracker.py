"""
YOLO-Pose + ByteTrack landmark tracking.

Per frame:
  1. YOLO11-Pose detects every person and their 17 COCO keypoints.
  2. ByteTrack (Ultralytics `model.track(persist=True)`) gives each person a
     persistent ID across frames.
  3. Target locking: the challenge follows ONE person -- the closest/largest one
     when the alarm starts. Other people in the room (a partner, a roommate) are
     ignored, so nobody else can do the moves for the sleeper. If the locked ID
     disappears for more than `relock_after_s`, the lock moves to the largest
     person again (ByteTrack may assign a new ID after a long occlusion).
  4. Temporal smoothing: a One Euro filter on the locked person's keypoints
     removes detector jitter while still following fast moves without lag
     (see src/filters.py).
"""

import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from src.filters import OneEuroFilter
from src.geometry import Pose


@dataclass
class PersonDetection:
    track_id: int            # -1 when ByteTrack has not confirmed the track yet
    bbox: Tuple[float, float, float, float]
    keypoints: np.ndarray    # (17, 3) raw (unsmoothed)
    conf: float

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


@dataclass
class TrackFrame:
    target: Optional[Pose]
    persons: List[PersonDetection] = field(default_factory=list)
    locked_id: Optional[int] = None
    infer_ms: float = 0.0


class PoseTracker:
    def __init__(
        self,
        model_name: str = "yolo11n-pose.pt",
        conf: float = 0.35,
        imgsz: int = 640,
        kp_threshold: float = 0.5,
        smoothing: bool = True,
        min_cutoff: float = 1.5,
        beta: float = 0.015,
        relock_after_s: float = 1.5,
        tracker_cfg: str = "bytetrack.yaml",
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        self.conf = conf
        self.imgsz = imgsz
        self.kp_threshold = kp_threshold
        self.smoothing = smoothing
        self._filter = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
        self.relock_after_s = relock_after_s
        self.tracker_cfg = tracker_cfg
        self.device = device
        self.model = None
        self.reset()

    def reset(self):
        """Forget the locked person and the tracker state (call between alarms / videos)."""
        self.locked_id: Optional[int] = None
        self._last_seen: float = -1e9
        self._filter.reset()
        self._smooth_id: Optional[int] = None
        self._prev_valid: Optional[np.ndarray] = None
        self._new_sequence = True

    def load(self):
        if self.model is None:
            from ultralytics import YOLO
            self.model = YOLO(self.model_name)
        return self

    def warmup(self):
        """Load the model and run one dummy inference (CUDA / cuDNN init takes ~1-2 s)."""
        self.load()
        self.model.predict(np.zeros((480, 640, 3), np.uint8), imgsz=self.imgsz, verbose=False, device=self.device)
        return self

    # ---------------------------------------------------------------- detect
    def detect(self, frame: np.ndarray) -> Tuple[List[PersonDetection], float]:
        self.load()
        t0 = time.perf_counter()
        # persist=False on the first frame of a sequence resets ByteTrack's internal state
        res = self.model.track(
            frame, persist=not self._new_sequence, tracker=self.tracker_cfg, conf=self.conf,
            imgsz=self.imgsz, verbose=False, device=self.device,
        )[0]
        self._new_sequence = False
        infer_ms = (time.perf_counter() - t0) * 1000
        persons: List[PersonDetection] = []
        if res.boxes is not None and len(res.boxes) and res.keypoints is not None:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            ids = res.boxes.id.int().cpu().numpy() if res.boxes.id is not None else np.full(len(xyxy), -1)
            kps = res.keypoints.data.cpu().numpy()
            if kps.shape[-1] == 2:  # some exports omit keypoint confidence
                kps = np.concatenate([kps, np.ones((*kps.shape[:2], 1))], axis=-1)
            for i in range(len(xyxy)):
                persons.append(PersonDetection(int(ids[i]), tuple(map(float, xyxy[i])), kps[i], float(confs[i])))
        return persons, infer_ms

    # ---------------------------------------------------------------- track
    def update(self, frame: np.ndarray, t: Optional[float] = None) -> TrackFrame:
        t = time.monotonic() if t is None else t
        persons, infer_ms = self.detect(frame)
        target = self._select_target(persons, t)
        pose = None
        if target is not None:
            kps = self._smooth_keypoints(target, t)
            pose = Pose(kps, self.kp_threshold, target.track_id, target.bbox)
        return TrackFrame(pose, persons, self.locked_id, infer_ms)

    def _select_target(self, persons: List[PersonDetection], t: float) -> Optional[PersonDetection]:
        if not persons:
            return None
        if self.locked_id is not None:
            for p in persons:
                if p.track_id == self.locked_id:
                    self._last_seen = t
                    return p
            if t - self._last_seen < self.relock_after_s:
                return None  # locked person briefly lost: don't jump to someone else
        tracked = [p for p in persons if p.track_id >= 0] or persons
        best = max(tracked, key=lambda p: p.area)
        if best.track_id >= 0:
            self.locked_id, self._last_seen = best.track_id, t
        return best

    def _smooth_keypoints(self, p: PersonDetection, t: float) -> np.ndarray:
        kps = p.keypoints.astype(float).copy()
        if not self.smoothing:
            return kps
        if self._smooth_id != p.track_id:
            self._filter.reset()
            self._smooth_id, self._prev_valid = p.track_id, None
        valid = kps[:, 2] >= self.kp_threshold
        # a keypoint that just re-appeared restarts from its raw position (no smear from stale data)
        keep = valid if self._prev_valid is None else (valid & self._prev_valid)
        kps[:, :2] = self._filter(kps[:, :2], t, keep)
        self._prev_valid = valid
        return kps
