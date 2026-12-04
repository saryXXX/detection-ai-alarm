"""
Move library: turns one frame of tracked landmarks into a move "phase".

Two families of moves:
  * HOLD moves  -- a static posture that must be held for N seconds
                   (check() returns phase "ok" while the posture is correct).
  * REP moves   -- a dynamic movement counted as repetitions. Each frame is mapped
                   to a phase ("up", "down", ...) and src/challenge.py counts a rep
                   every time the move's `sequence` of phases is observed in order.

Every distance threshold is expressed in SHOULDER WIDTHS (sw) so the rules work at
any distance from the camera. All thresholds can be overridden without touching
the code through configs/moves.json (see load_move_overrides()).

Hysteresis for HOLD moves: entering a posture uses the strict thresholds
(`defaults`), staying in it uses the looser `relaxed` ones. Detector jitter at
the edge of a threshold therefore cannot break a hold that is already running,
while a sloppy posture still cannot start one.
"""

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.geometry import ARM_KEYPOINTS, LEG_KEYPOINTS, Pose

MOVES_CONFIG = "configs/moves.json"


@dataclass
class Check:
    visible: bool             # all required keypoints were seen
    phase: Optional[str]      # "ok" for a correct hold, a phase name for rep moves, None otherwise
    hint: str = ""            # short coaching message for the user


class Move:
    key: str = ""
    name: str = ""
    kind: str = "hold"        # "hold" | "reps"
    full_body: bool = False   # True when the legs must be visible
    instruction: str = ""
    required: Tuple[str, ...] = ()
    defaults: Dict[str, float] = {}
    default_target: float = 2.0  # seconds for holds, repetitions for rep moves
    relaxed: Dict[str, float] = {}  # looser thresholds once a hold is running (hysteresis)

    # rep moves only
    sequence: Tuple[str, ...] = ()
    phase_hints: Dict[str, str] = {}

    def __init__(self, **overrides):
        relaxed_over = overrides.pop("relaxed", {}) if isinstance(overrides.get("relaxed"), dict) else {}
        self.strict_p: Dict[str, float] = {**self.defaults, **overrides}
        self.relaxed_p: Dict[str, float] = {**self.strict_p, **self.relaxed, **relaxed_over}
        self.p = self.strict_p

    @property
    def required_keypoints(self) -> Tuple[str, ...]:
        return self.required

    def check(self, pose: Optional[Pose], holding: bool = False) -> Check:
        self.p = self.relaxed_p if holding else self.strict_p
        if pose is None:
            return Check(False, None, "Get up and stand in front of the camera!")
        missing = pose.missing(self.required)
        if missing:
            return Check(False, None, self._visibility_hint(missing))
        phase, hint = self._evaluate(pose)
        return Check(True, phase, hint)

    def _evaluate(self, pose: Pose) -> Tuple[Optional[str], str]:
        raise NotImplementedError

    @staticmethod
    def _visibility_hint(missing: List[str]) -> str:
        if LEG_KEYPOINTS & set(missing):
            return "Step back - I need to see your legs"
        if ARM_KEYPOINTS & set(missing):
            return "Keep both arms inside the frame"
        return "Face the camera"

    def target_text(self, target: float) -> str:
        return f"hold {target:g}s" if self.kind == "hold" else f"x{int(target)}"


# ════════════════════════════════════════════════════════════════ HOLD MOVES
class ArmsUp(Move):
    key, name, kind = "arms_up", "Arms Up", "hold"
    instruction = "Raise both arms straight above your head"
    required = ("nose", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist")
    defaults = {"wrist_above_nose_sw": 0.25}
    relaxed = {"wrist_above_nose_sw": 0.05}
    default_target = 2.0

    def _evaluate(self, pose):
        sw, nose_y = pose.shoulder_width, pose.xy("nose")[1]
        low = []
        for side, label in (("l", "left"), ("r", "right")):
            wrist_up = pose.xy(f"{side}_wrist")[1] < nose_y - self.p["wrist_above_nose_sw"] * sw
            elbow_up = pose.xy(f"{side}_elbow")[1] < pose.xy(f"{side}_shoulder")[1]
            if not (wrist_up and elbow_up):
                low.append(label)
        if not low:
            return "ok", "Hold it!"
        return None, f"Raise your {' and '.join(low)} arm higher" if len(low) == 1 else "Raise both arms above your head"


class TPose(Move):
    key, name, kind = "t_pose", "T-Pose", "hold"
    instruction = "Stretch both arms out sideways at shoulder height"
    required = ("l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist")
    defaults = {"min_elbow_angle": 145.0, "max_wrist_dy_sw": 0.6, "max_elbow_dy_sw": 0.45, "min_reach_sw": 0.8}
    relaxed = {"min_elbow_angle": 130.0, "max_wrist_dy_sw": 0.85, "max_elbow_dy_sw": 0.6, "min_reach_sw": 0.6}
    default_target = 2.0

    def _evaluate(self, pose):
        sw, cx = pose.shoulder_width, pose.center_x
        for side in ("l", "r"):
            sho, elb, wri = (pose.xy(f"{side}_{j}") for j in ("shoulder", "elbow", "wrist"))
            outward = np.sign(sho[0] - cx)
            if pose.joint_angle(f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist") < self.p["min_elbow_angle"]:
                return None, "Straighten your arms"
            if abs(wri[1] - sho[1]) > self.p["max_wrist_dy_sw"] * sw or abs(elb[1] - sho[1]) > self.p["max_elbow_dy_sw"] * sw:
                return None, "Arms level with your shoulders"
            if (wri[0] - sho[0]) * outward < self.p["min_reach_sw"] * sw:
                return None, "Stretch your arms out to the sides"
        return "ok", "Hold it!"


class HandsOnHead(Move):
    key, name, kind = "hands_on_head", "Hands on Head", "hold"
    instruction = "Put both hands on your head, elbows pointing out"
    required = ("nose", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist")
    defaults = {"max_wrist_nose_sw": 1.3, "min_elbow_out_sw": 0.6}
    relaxed = {"max_wrist_nose_sw": 1.55, "min_elbow_out_sw": 0.45}
    default_target = 3.0

    def _evaluate(self, pose):
        sw, cx, nose = pose.shoulder_width, pose.center_x, pose.xy("nose")
        sho_y = pose.mid("l_shoulder", "r_shoulder")[1]
        for side in ("l", "r"):
            wri, elb = pose.xy(f"{side}_wrist"), pose.xy(f"{side}_elbow")
            if wri[1] > sho_y or np.linalg.norm(wri - nose) > self.p["max_wrist_nose_sw"] * sw:
                return None, "Both hands on top of your head"
            if abs(elb[0] - cx) < self.p["min_elbow_out_sw"] * sw:
                return None, "Point your elbows out to the sides"
        return "ok", "Hold it!"


# ═════════════════════════════════════════════════════════════════ REP MOVES
class OverheadPress(Move):
    key, name, kind = "overhead_press", "Overhead Press", "reps"
    instruction = "Push both hands up above your head, then bring them back down"
    required = ("nose", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist")
    defaults = {"up_above_nose_sw": 0.4, "up_min_elbow_angle": 140.0, "down_below_nose_sw": 0.1}
    default_target = 3
    sequence = ("down", "up", "down")
    phase_hints = {"down": "Bring your hands down", "up": "Push both hands up - arms straight"}

    def _evaluate(self, pose):
        sw, nose_y = pose.shoulder_width, pose.xy("nose")[1]
        wy = [pose.xy("l_wrist")[1], pose.xy("r_wrist")[1]]
        elbows = [pose.joint_angle(f"{s}_shoulder", f"{s}_elbow", f"{s}_wrist") for s in ("l", "r")]
        if all(y < nose_y - self.p["up_above_nose_sw"] * sw for y in wy) and min(elbows) >= self.p["up_min_elbow_angle"]:
            return "up", ""
        if all(y > nose_y + self.p["down_below_nose_sw"] * sw for y in wy):
            return "down", ""
        return None, ""


class SideBend(Move):
    key, name, kind = "side_bend", "Side Bends", "reps"
    instruction = "Bend your upper body to one side and come back - alternate sides"
    required = ("l_shoulder", "r_shoulder")
    defaults = {"side_deg": 15.0, "center_deg": 7.0}
    default_target = 4
    sequence = ("center", "side", "center")
    phase_hints = {"center": "Back to straight", "side": "Bend sideways"}

    def lean_deg(self, pose: Pose) -> float:
        """Signed sideways lean. Uses the torso axis when hips are visible, else the shoulder line."""
        if pose.ok("l_hip", "r_hip"):
            v = pose.mid("l_shoulder", "r_shoulder") - pose.mid("l_hip", "r_hip")
            return float(np.degrees(np.arctan2(v[0], -v[1])))
        d = pose.xy("l_shoulder") - pose.xy("r_shoulder")
        return float(np.degrees(np.arctan2(d[1], abs(d[0]) + 1e-9)))

    def _evaluate(self, pose):
        lean = abs(self.lean_deg(pose))
        if lean >= self.p["side_deg"]:
            return "side", ""
        if lean <= self.p["center_deg"]:
            return "center", ""
        return None, ""


class Squat(Move):
    key, name, kind = "squat", "Squats", "reps"
    full_body = True
    instruction = "Bend your knees and squat down, then stand back up"
    required = ("l_shoulder", "r_shoulder", "l_hip", "r_hip")
    # knee angle when the ankles are visible; otherwise thigh verticality
    # (knee.y - hip.y) / |hip-knee|: ~1 standing, ~0.3 with thighs horizontal --
    # scale-free and works when a webcam cuts the feet off.
    defaults = {"down_knee_angle": 115.0, "up_knee_angle": 155.0,
                "down_thigh_ratio": 0.55, "up_thigh_ratio": 0.88}
    default_target = 3
    sequence = ("up", "down", "up")
    phase_hints = {"up": "Stand up straight", "down": "Squat down - bend your knees"}

    def knee_angle(self, pose: Pose) -> Optional[float]:
        angles = [pose.joint_angle(f"{s}_hip", f"{s}_knee", f"{s}_ankle")
                  for s in ("l", "r") if pose.ok(f"{s}_hip", f"{s}_knee", f"{s}_ankle")]
        return float(np.mean(angles)) if angles else None

    def thigh_ratio(self, pose: Pose) -> Optional[float]:
        ratios = []
        for s in ("l", "r"):
            if pose.ok(f"{s}_hip", f"{s}_knee"):
                v = pose.xy(f"{s}_knee") - pose.xy(f"{s}_hip")
                n = float(np.linalg.norm(v))
                if n > 0.3 * pose.shoulder_width:  # degenerate thigh (occluded) -> ignore
                    ratios.append(v[1] / n)
        return float(np.mean(ratios)) if ratios else None

    def check(self, pose, holding=False):
        c = super().check(pose, holding)
        if c.visible and self.knee_angle(pose) is None and self.thigh_ratio(pose) is None:
            return Check(False, None, "Step back - I need to see your knees")
        return c

    def _evaluate(self, pose):
        ang = self.knee_angle(pose)
        if ang is not None:
            if ang <= self.p["down_knee_angle"]:
                return "down", ""
            if ang >= self.p["up_knee_angle"]:
                return "up", ""
            return None, ""
        ratio = self.thigh_ratio(pose)
        if ratio is None:
            return None, ""
        if ratio <= self.p["down_thigh_ratio"]:
            return "down", ""
        if ratio >= self.p["up_thigh_ratio"]:
            return "up", ""
        return None, ""


class JumpingJack(Move):
    key, name, kind = "jumping_jack", "Jumping Jacks", "reps"
    full_body = True
    instruction = "Jump feet apart with hands above your head, then back together"
    required = ("nose", "l_shoulder", "r_shoulder", "l_wrist", "r_wrist", "l_ankle", "r_ankle")
    defaults = {"open_feet_sw": 1.4, "closed_feet_sw": 1.0}
    default_target = 5
    sequence = ("closed", "open", "closed")
    phase_hints = {"closed": "Feet together, arms down", "open": "Jump! Feet apart, hands up"}

    def _evaluate(self, pose):
        sw, nose_y = pose.shoulder_width, pose.xy("nose")[1]
        sho_y = pose.mid("l_shoulder", "r_shoulder")[1]
        feet = abs(pose.xy("l_ankle")[0] - pose.xy("r_ankle")[0]) / sw
        wy = (pose.xy("l_wrist")[1], pose.xy("r_wrist")[1])
        if feet >= self.p["open_feet_sw"] and all(y < nose_y for y in wy):
            return "open", ""
        if feet <= self.p["closed_feet_sw"] and all(y > sho_y for y in wy):
            return "closed", ""
        return None, ""


MOVE_CLASSES = [ArmsUp, TPose, HandsOnHead, OverheadPress, SideBend, Squat, JumpingJack]
MOVE_LIBRARY: Dict[str, type] = {cls.key: cls for cls in MOVE_CLASSES}

DEFAULT_ROUTINE = [
    {"move": "arms_up", "target": 2},
    {"move": "t_pose", "target": 2},
    {"move": "overhead_press", "target": 3},
    {"move": "side_bend", "target": 4},
    {"move": "squat", "target": 3},
]


def load_move_overrides(path: str = MOVES_CONFIG) -> Dict[str, Dict[str, float]]:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {k: v for k, v in data.items() if k in MOVE_LIBRARY and isinstance(v, dict)}


def build_move(key: str, overrides: Optional[Dict[str, Dict[str, float]]] = None) -> Move:
    if key not in MOVE_LIBRARY:
        raise KeyError(f"unknown move '{key}'. Available: {', '.join(MOVE_LIBRARY)}")
    return MOVE_LIBRARY[key](**((overrides or {}).get(key, {})))
