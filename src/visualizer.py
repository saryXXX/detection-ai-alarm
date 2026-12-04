"""
On-frame overlays for the live challenge: skeleton of the tracked sleeper,
ignored bystanders, step checklist, current move, progress bar / rep counter,
coaching hint and a flashing border while the alarm rings.
"""

import math
from typing import Optional

import cv2
import numpy as np

from src.challenge import Snapshot
from src.geometry import KP, SKELETON, Pose
from src.pose_tracker import TrackFrame

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, GREY, DARK = (240, 240, 240), (150, 150, 150), (25, 25, 25)
GREEN, ORANGE, RED, YELLOW, CYAN = (90, 220, 110), (40, 150, 255), (60, 60, 235), (60, 220, 255), (230, 200, 60)


def _text(img, txt, org, scale=0.6, color=WHITE, thick=1, shadow=True):
    if shadow:
        cv2.putText(img, txt, (org[0] + 1, org[1] + 1), FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, txt, org, FONT, scale, color, thick, cv2.LINE_AA)


def _panel(img, x1, y1, x2, y2, alpha=0.55):
    x1, y1 = max(0, x1), max(0, y1)
    roi = img[y1:y2, x1:x2]
    if roi.size:
        img[y1:y2, x1:x2] = cv2.addWeighted(roi, 1 - alpha, np.full_like(roi, DARK), alpha, 0)


def _check_mark(img, cx, cy, r, color):
    cv2.line(img, (cx - r // 2, cy), (cx - r // 8, cy + r // 2), color, 2, cv2.LINE_AA)
    cv2.line(img, (cx - r // 8, cy + r // 2), (cx + r // 2, cy - r // 2), color, 2, cv2.LINE_AA)


class AlarmVisualizer:
    def __init__(self, mirror: bool = True):
        self.mirror = mirror

    def draw_pose(self, img, pose: Pose, color=GREEN, required=()):
        req = set(required)
        for a, b in SKELETON:
            if pose.ok(a, b):
                pa, pb = pose.xy(a).astype(int), pose.xy(b).astype(int)
                thick = 5 if (a in req and b in req) else 3
                cv2.line(img, tuple(pa), tuple(pb), color, thick, cv2.LINE_AA)
        for name, i in KP.items():
            x, y, c = pose.kps[i]
            if c >= pose.kp_threshold:
                r = 8 if name in req else 5
                cv2.circle(img, (int(x), int(y)), r, WHITE, -1, cv2.LINE_AA)
                cv2.circle(img, (int(x), int(y)), r, color, 2, cv2.LINE_AA)
            elif name in req:
                # a keypoint the move needs but the model can't see: hollow red marker at its last guess
                if x > 0 or y > 0:
                    cv2.circle(img, (int(x), int(y)), 9, RED, 2, cv2.LINE_AA)

    def render(
        self,
        frame: np.ndarray,
        track: Optional[TrackFrame],
        snap: Optional[Snapshot],
        ringing: bool = True,
        title: str = "WAKE-UP CHALLENGE",
        t: float = 0.0,
        fps: Optional[float] = None,
        badge: str = "",
    ) -> np.ndarray:
        img = cv2.flip(frame, 1) if self.mirror else frame.copy()
        h, w = img.shape[:2]
        s = w / 1280.0  # scale all overlays with the frame width

        # --- people -------------------------------------------------------
        if track is not None:
            for p in track.persons:
                if track.target is not None and p.track_id == track.target.track_id:
                    continue
                x1, y1, x2, y2 = p.bbox
                if self.mirror:
                    x1, x2 = w - 1 - x2, w - 1 - x1
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), GREY, 1)
                _text(img, f"ID {p.track_id} - ignored", (int(x1) + 4, int(y1) + int(18 * s)), 0.5 * s, GREY)
            if track.target is not None:
                pose = track.target.mirrored(w) if self.mirror else track.target
                # green = posture recognised, white = visible but not there yet, orange = body part missing
                if snap is None or snap.pose_ok:
                    color = GREEN
                elif snap.person_visible:
                    color = WHITE
                else:
                    color = ORANGE
                self.draw_pose(img, pose, color, snap.required if snap else ())
                if pose.bbox is not None:
                    x1, y1 = int(pose.bbox[0]), int(pose.bbox[1])
                    _text(img, f"SLEEPER  ID {pose.track_id}", (x1, max(20, y1 - 8)), 0.55 * s, color, 2)

        # --- top bar -------------------------------------------------------
        bar_h = int(46 * s)
        _panel(img, 0, 0, w, bar_h, 0.65)
        _text(img, title, (int(16 * s), int(31 * s)), 0.85 * s, ORANGE if ringing else CYAN, 2)
        if badge:
            (tw, _), _ = cv2.getTextSize(title, FONT, 0.85 * s, 2)
            _text(img, badge, (int(16 * s) + tw + int(18 * s), int(30 * s)), 0.5 * s, YELLOW, 1)
        right = []
        if snap is not None:
            right.append(f"{int(snap.elapsed_s // 60):02d}:{int(snap.elapsed_s % 60):02d}")
        if fps:
            right.append(f"{fps:.0f} FPS")
        if right:
            txt = "   ".join(right)
            (tw, _), _ = cv2.getTextSize(txt, FONT, 0.7 * s, 2)
            _text(img, txt, (w - tw - int(16 * s), int(31 * s)), 0.7 * s, WHITE, 2)

        if snap is not None:
            self._draw_steps(img, snap, s, bar_h)
            self._draw_current(img, snap, s, t)

        if snap is not None:
            self._draw_event(img, snap, s, t)

        # --- flashing border while ringing ----------------------------------
        if ringing and (snap is None or not snap.done) and int(t * 2) % 2 == 0:
            cv2.rectangle(img, (0, 0), (w - 1, h - 1), RED, max(4, int(10 * s)))
        return img

    def _draw_steps(self, img, snap: Snapshot, s: float, top: int):
        x0, y0 = int(14 * s), top + int(14 * s)
        row = int(40 * s)
        _panel(img, x0 - int(6 * s), y0 - int(6 * s), x0 + int(300 * s), y0 + row * len(snap.steps) + int(4 * s))
        for i, st in enumerate(snap.steps):
            cy = y0 + row * i + row // 2
            cx, r = x0 + int(16 * s), int(12 * s)
            if st.status == "done":
                cv2.circle(img, (cx, cy), r, GREEN, -1, cv2.LINE_AA)
                _check_mark(img, cx, cy, r, DARK)
                col = GREEN
            elif st.status == "active":
                cv2.circle(img, (cx, cy), r, ORANGE, 2, cv2.LINE_AA)
                ang = int(360 * st.progress)
                if ang:
                    cv2.ellipse(img, (cx, cy), (r, r), -90, 0, ang, ORANGE, -1, cv2.LINE_AA)
                col = WHITE
            else:
                cv2.circle(img, (cx, cy), r, GREY, 1, cv2.LINE_AA)
                col = GREY
            _text(img, f"{i + 1}. {st.name}", (cx + int(22 * s), cy + int(6 * s)), 0.58 * s, col, 2 if st.status == "active" else 1)
            _text(img, st.target_text, (x0 + int(225 * s), cy + int(6 * s)), 0.45 * s, col)

    def _draw_current(self, img, snap: Snapshot, s: float, t: float):
        h, w = img.shape[:2]
        ph = int(130 * s)
        y1 = h - ph
        _panel(img, 0, y1, w, h, 0.7)
        if snap.done:
            _text(img, "GOOD MORNING!  Alarm stopped.", (int(24 * s), y1 + int(60 * s)), 1.2 * s, GREEN, 3)
            _text(img, f"Solved in {snap.elapsed_s:.0f}s", (int(24 * s), y1 + int(100 * s)), 0.7 * s, WHITE, 2)
            return
        cur = snap.current
        _text(img, f"STEP {snap.index + 1}/{len(snap.steps)}:  {cur.name.upper()}", (int(24 * s), y1 + int(38 * s)), 0.95 * s, ORANGE, 2)
        _text(img, cur.instruction, (int(24 * s), y1 + int(70 * s)), 0.6 * s, WHITE, 1)
        # progress bar
        bx1, by1, bx2, by2 = int(24 * s), y1 + int(88 * s), int(w * 0.62), y1 + int(112 * s)
        cv2.rectangle(img, (bx1, by1), (bx2, by2), GREY, 1)
        fill = bx1 + int((bx2 - bx1) * cur.progress)
        if fill > bx1:
            cv2.rectangle(img, (bx1 + 1, by1 + 1), (fill, by2 - 1), GREEN, -1)
        _text(img, cur.detail, (bx2 + int(14 * s), by2 - int(4 * s)), 0.75 * s, WHITE, 2)
        # coaching hint (pulses when the user is out of frame)
        hint_col = YELLOW if snap.person_visible else (RED if int(t * 3) % 2 else ORANGE)
        hint = snap.hint
        if snap.absent_s > 1.0:
            hint = f"{hint}  ({snap.absent_s:.0f}s away)"
        (tw, _), _ = cv2.getTextSize(hint, FONT, 0.75 * s, 2)
        _text(img, hint, (max(int(24 * s), w - tw - int(24 * s)), y1 + int(38 * s)), 0.75 * s, hint_col, 2)

    def _draw_event(self, img, snap: Snapshot, s: float, t: float):
        """Short pop-up after a rep / finished step / reset: instant feedback on what just happened."""
        ev = snap.event
        if ev is None:
            return
        age = t - ev.t
        dur = 0.7 if ev.kind == "rep" else 1.3
        if age < 0 or age > dur:
            return
        h, w = img.shape[:2]
        fade = 1.0 - age / dur
        color = {"rep": GREEN, "step": GREEN, "finish": GREEN, "reset": RED}.get(ev.kind, WHITE)
        if ev.kind in ("step", "finish", "reset") and age < 0.35:
            tint = np.zeros_like(img)
            tint[:] = color
            cv2.addWeighted(tint, 0.18 * fade, img, 1.0, 0, dst=img)
        scale = (1.8 if ev.kind == "rep" else 1.3) * s * (1.0 + 0.25 * fade)
        thick = max(2, int(4 * s))
        (tw, th), _ = cv2.getTextSize(ev.text, FONT, scale, thick)
        x = (w - tw) // 2
        y = int(h * 0.38) - int(30 * s * (1 - fade))  # floats upward while fading
        _text(img, ev.text, (x, y), scale, color, thick)
