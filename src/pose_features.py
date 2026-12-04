"""
Pose feature vector used to TEACH new moves by demonstration (src/custom_moves.py).

A pose is described by G feature groups, each a 2-D value:
  * the DIRECTION of 10 body segments (upper arms, forearms, thighs, shins,
    torso, neck) as a unit vector (cos, sin) -- invariant to position and
    camera distance, no angle wrap-around problem;
  * 3 RELATIVE POSITIONS (each wrist w.r.t. the nose, wrist-to-wrist) in
    shoulder widths, which separate poses with similar arm angles
    (hands on head vs. arms up, clapping vs. arms open...).
Each group also has a validity flag (all its keypoints confidently seen), so
a move taught with the arms only keeps working when the legs are out of view.
"""

from typing import List, Optional, Tuple

import numpy as np

from src.geometry import Pose

SEGMENTS: List[Tuple[str, str]] = [
    ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"),
    ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"),
    ("l_hip", "l_knee"), ("l_knee", "l_ankle"),
    ("r_hip", "r_knee"), ("r_knee", "r_ankle"),
    ("mid_hip", "mid_shoulder"), ("mid_shoulder", "nose"),
]
RELATIVE: List[Tuple[str, str]] = [("nose", "l_wrist"), ("nose", "r_wrist"), ("l_wrist", "r_wrist")]
REL_SCALE = 0.5  # relative positions are in shoulder widths; x0.5 makes them comparable to unit vectors

GROUP_NAMES = [f"{a}->{b}" for a, b in SEGMENTS] + [f"{a}~{b}" for a, b in RELATIVE]
GROUP_LABELS = ["left upper arm", "left forearm", "right upper arm", "right forearm",
                "left thigh", "left shin", "right thigh", "right shin", "torso", "head",
                "left hand position", "right hand position", "hands distance"]
N_GROUPS = len(GROUP_NAMES)
LEG_GROUPS = {i for i, (a, b) in enumerate(SEGMENTS) if "knee" in a + b or "ankle" in a + b}


def _point(pose: Pose, name: str) -> Tuple[np.ndarray, bool]:
    if name.startswith("mid_"):
        part = name[4:]
        a, b = f"l_{part}", f"r_{part}"
        return pose.mid(a, b), pose.ok(a, b)
    return pose.xy(name), pose.ok(name)


def group_keypoints(i: int) -> Tuple[str, ...]:
    a, b = SEGMENTS[i] if i < len(SEGMENTS) else RELATIVE[i - len(SEGMENTS)]
    out = []
    for n in (a, b):
        out += [f"l_{n[4:]}", f"r_{n[4:]}"] if n.startswith("mid_") else [n]
    return tuple(out)


def pose_features(pose: Pose) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (features (G, 2), valid (G,) bool)."""
    f = np.zeros((N_GROUPS, 2))
    valid = np.zeros(N_GROUPS, bool)
    sw_ok = pose.ok("l_shoulder", "r_shoulder")
    sw = pose.shoulder_width
    for i, (a, b) in enumerate(SEGMENTS):
        pa, oka = _point(pose, a)
        pb, okb = _point(pose, b)
        v = pb - pa
        n = float(np.linalg.norm(v))
        if oka and okb and n > 1e-6:
            f[i], valid[i] = v / n, True
    for j, (a, b) in enumerate(RELATIVE):
        i = len(SEGMENTS) + j
        pa, oka = _point(pose, a)
        pb, okb = _point(pose, b)
        if oka and okb and sw_ok:
            f[i], valid[i] = np.clip((pb - pa) / sw, -3, 3) * REL_SCALE, True
    return f, valid


def weighted_distance(
    f: np.ndarray, valid: np.ndarray, template: np.ndarray, weights: np.ndarray,
    relevant: np.ndarray, min_relevant_visible: float = 0.8,
) -> Optional[float]:
    """RMS distance over the groups the move uses. None if too many relevant groups are not visible."""
    if relevant.any() and valid[relevant].mean() < min_relevant_visible:
        return None
    use = valid & (weights > 0)
    if not use.any():
        return None
    sq = ((f[use] - template[use]) ** 2).sum(axis=1)
    w = weights[use]
    return float(np.sqrt((w * sq).sum() / w.sum()))
