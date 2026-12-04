"""
Guided recording session to teach a new move (UI-independent: used by the
Streamlit "Teach" page and by tools/teach_move.py).

Plan:
  1. NEUTRAL  -- stand normally for a few seconds (calibration).
  2. DEMOS    -- hold move: 3 x 3 s holding the pose.
                 rep move : 2 x 8 s doing the move continuously (3-5 times each).
Each stage starts with a "get ready" countdown; only frames where the tracked
person is visible are kept. At the end, src/custom_moves.learn_move() builds the
move or explains what went wrong.
"""

import os
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.custom_moves import FrameFeat, TeachError, learn_move
from src.enhance import prepare_frame
from src.pose_features import pose_features
from src.pose_tracker import PoseTracker
from src.video_source import VideoSource
from src.visualizer import CYAN, GREEN, ORANGE, RED, WHITE, AlarmVisualizer, _panel, _text

GET_READY_S = 3.0
DEBUG_DIR = "output/teach_debug"


@dataclass
class Stage:
    kind: str       # "neutral" | "demo"
    seconds: float
    prompt: str


def default_plan(kind: str, name: str) -> List[Stage]:
    plan = [Stage("neutral", 3.0, "Stay in your normal position (lying, sitting or standing), relaxed")]
    if kind == "hold":
        plan += [Stage("demo", 3.0, f"Hold your '{name}' pose") for _ in range(3)]
    else:
        plan += [Stage("demo", 8.0, f"Do '{name}' again and again, full range") for _ in range(2)]
    return plan


class MoveTeacher:
    def __init__(self, name: str, kind: str, tracker: PoseTracker, source: VideoSource,
                 target: Optional[float] = None, mirror: bool = True, low_light_boost: bool = True,
                 plan: Optional[List[Stage]] = None):
        self.name, self.kind, self.target = name, kind, target
        self.tracker, self.source = tracker, source
        self.low_light_boost = low_light_boost
        self.plan = plan or default_plan(kind, name)
        self.vis = AlarmVisualizer(mirror=mirror)
        self.stage = 0
        self._stage_t0: Optional[float] = None
        self.neutral: List[FrameFeat] = []
        self.demos: List[List[FrameFeat]] = [[] for s in self.plan if s.kind == "demo"]
        self.spec: Optional[dict] = None
        self.error: Optional[str] = None
        self.camera_error = False
        tracker.reset()

    @property
    def finished(self) -> bool:
        return self.spec is not None or self.error is not None

    def _demo_index(self) -> int:
        return sum(1 for s in self.plan[: self.stage] if s.kind == "demo")

    def step(self) -> Tuple[Optional[np.ndarray], str]:
        """Process one frame. Returns (annotated frame, status text)."""
        if self.finished:
            return None, "done"
        ok, frame, t = self.source.read()
        if not ok:
            self.camera_error = True
            return None, "Camera unavailable"
        self.camera_error = False
        frame, boosted = prepare_frame(frame, self.low_light_boost)
        track = self.tracker.update(frame, t)
        if self._stage_t0 is None:
            self._stage_t0 = t
        st = self.plan[self.stage]
        el = t - self._stage_t0
        recording = el >= GET_READY_S
        if recording and track.target is not None:
            fv = pose_features(track.target)
            if st.kind == "neutral":
                self.neutral.append(fv)
            else:
                self.demos[self._demo_index()].append(fv)

        img = self.vis.render(frame, track, None, ringing=False, title=f"TEACHING: {self.name.upper()}", t=t,
                              badge="LOW-LIGHT BOOST" if boosted else "")
        self._draw_stage(img, st, el, recording, track.target)

        if el >= GET_READY_S + st.seconds:
            self.stage += 1
            self._stage_t0 = None
            if self.stage >= len(self.plan):
                self._learn()
        return img, st.prompt

    def _learn(self):
        try:
            self.spec = learn_move(self.name, self.kind, self.demos, self.neutral, self.target)
        except TeachError as e:
            self.error = str(e)
        self._save_debug()

    def _save_debug(self):
        """Keep the raw features of every attempt (output/teach_debug/) to diagnose failed teachings."""
        try:
            os.makedirs(DEBUG_DIR, exist_ok=True)
            arrays = {}
            for name, frames in [("neutral", self.neutral)] + [(f"demo{i}", d) for i, d in enumerate(self.demos)]:
                if frames:
                    arrays[name + "_F"] = np.array([f for f, _ in frames])
                    arrays[name + "_V"] = np.array([v for _, v in frames])
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            np.savez_compressed(os.path.join(DEBUG_DIR, f"{stamp}_{self.kind}.npz"), name=self.name, kind=self.kind,
                                error=self.error or "", **arrays)
        except Exception as e:  # debugging aid only, never break teaching
            print(f"[WARN] could not save teach debug data: {e}")

    def _draw_stage(self, img, st: Stage, el: float, recording: bool, pose):
        seen = pose is not None
        h, w = img.shape[:2]
        s = w / 1280.0
        demo_no = self._demo_index() + 1
        n_demos = len(self.demos)
        label = "Calibration" if st.kind == "neutral" else f"Demo {demo_no}/{n_demos}"
        _panel(img, 0, h - int(150 * s), w, h, 0.7)
        _text(img, f"STEP {self.stage + 1}/{len(self.plan)}  -  {label}", (int(24 * s), h - int(110 * s)), 0.8 * s, CYAN, 2)
        _text(img, st.prompt, (int(24 * s), h - int(72 * s)), 0.9 * s, WHITE, 2)
        if not recording:
            n = int(GET_READY_S - el) + 1
            txt = f"{n}"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 4 * s, 8)
            _text(img, txt, ((w - tw) // 2, int(h * 0.45)), 4 * s, ORANGE, 8)
            _text(img, "get ready...", (int(24 * s), h - int(30 * s)), 0.7 * s, ORANGE, 2)
        else:
            frac = min(1.0, (el - GET_READY_S) / st.seconds)
            bx1, by1, bx2, by2 = int(24 * s), h - int(45 * s), int(w * 0.7), h - int(22 * s)
            cv2.rectangle(img, (bx1, by1), (bx2, by2), WHITE, 1)
            cv2.rectangle(img, (bx1 + 1, by1 + 1), (bx1 + int((bx2 - bx1) * frac), by2 - 1), RED, -1)
            cv2.circle(img, (bx2 + int(30 * s), (by1 + by2) // 2), int(10 * s), RED, -1)
            no_shoulders = seen and not (pose.ok("l_shoulder") or pose.ok("r_shoulder"))
            msg = "REC - I can't see you!" if not seen else ("REC - keep your shoulders in view" if no_shoulders else "REC")
            _text(img, msg, (bx2 + int(48 * s), by2 - int(2 * s)), 0.7 * s, GREEN if msg == "REC" else RED, 2)

    def frames_collected(self) -> Tuple[int, List[int]]:
        return len(self.neutral), [len(d) for d in self.demos]
