"""
Pose geometry helpers (pure NumPy, no model dependency).

Keypoints follow the COCO-17 layout produced by Ultralytics YOLO-Pose.
Image coordinates: x grows to the right, y grows DOWNWARDS (so "above" means a
smaller y). The person's anatomical left side appears on the image's right side
when the camera faces them -- every move in src/moves.py is written to be
left/right symmetric so mirroring the preview never matters.
"""

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

KEYPOINTS: List[str] = [
    "nose", "l_eye", "r_eye", "l_ear", "r_ear",
    "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
    "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
]
KP: Dict[str, int] = {name: i for i, name in enumerate(KEYPOINTS)}

# Bones drawn by the visualizer.
SKELETON: List[Tuple[str, str]] = [
    ("l_shoulder", "r_shoulder"), ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"),
    ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"),
    ("l_shoulder", "l_hip"), ("r_shoulder", "r_hip"), ("l_hip", "r_hip"),
    ("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("r_hip", "r_knee"), ("r_knee", "r_ankle"),
    ("nose", "l_eye"), ("nose", "r_eye"), ("l_eye", "l_ear"), ("r_eye", "r_ear"),
]

LEG_KEYPOINTS = {"l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"}
ARM_KEYPOINTS = {"l_elbow", "r_elbow", "l_wrist", "r_wrist"}


def angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle ABC in degrees (the angle at joint b), in [0, 180]."""
    v1, v2 = np.asarray(a, float) - b, np.asarray(c, float) - b
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n < 1e-9:
        return 180.0
    cos = float(np.clip(np.dot(v1, v2) / n, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos)))


def dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)))


class Pose:
    """One tracked person: 17 keypoints (x, y, confidence) + optional track info."""

    def __init__(
        self,
        keypoints: np.ndarray,
        kp_threshold: float = 0.5,
        track_id: Optional[int] = None,
        bbox: Optional[Sequence[float]] = None,
    ):
        kps = np.asarray(keypoints, dtype=float)
        if kps.shape != (17, 3):
            raise ValueError(f"expected (17, 3) keypoints, got {kps.shape}")
        self.kps = kps
        self.kp_threshold = kp_threshold
        self.track_id = track_id
        self.bbox = tuple(bbox) if bbox is not None else None

    # ------------------------------------------------------------------ access
    def xy(self, name: str) -> np.ndarray:
        return self.kps[KP[name], :2]

    def conf(self, name: str) -> float:
        return float(self.kps[KP[name], 2])

    def ok(self, *names: str) -> bool:
        return all(self.conf(n) >= self.kp_threshold for n in names)

    def missing(self, names: Iterable[str]) -> List[str]:
        return [n for n in names if self.conf(n) < self.kp_threshold]

    def mid(self, a: str, b: str) -> np.ndarray:
        return (self.xy(a) + self.xy(b)) / 2.0

    def joint_angle(self, a: str, b: str, c: str) -> float:
        return angle_deg(self.xy(a), self.xy(b), self.xy(c))

    # ------------------------------------------------------------- body scale
    @property
    def shoulder_width(self) -> float:
        """Body scale used to normalise every distance threshold (camera-distance invariant)."""
        return max(dist(self.xy("l_shoulder"), self.xy("r_shoulder")), 1.0)

    @property
    def center_x(self) -> float:
        return float(self.mid("l_shoulder", "r_shoulder")[0])

    def visible_count(self) -> int:
        return int((self.kps[:, 2] >= self.kp_threshold).sum())

    # ------------------------------------------------------------ construction
    @classmethod
    def from_points(cls, points: Dict[str, Tuple[float, float]], kp_threshold: float = 0.5, **kw) -> "Pose":
        """Build a pose from {name: (x, y)}; unspecified keypoints get confidence 0."""
        kps = np.zeros((17, 3))
        for name, (x, y) in points.items():
            kps[KP[name]] = (x, y, 1.0)
        return cls(kps, kp_threshold=kp_threshold, **kw)

    def mirrored(self, width: int) -> "Pose":
        """Pose flipped horizontally in a frame of the given width (for a selfie preview)."""
        kps = self.kps.copy()
        kps[:, 0] = np.where(kps[:, 2] > 0, width - 1 - kps[:, 0], kps[:, 0])
        bbox = None
        if self.bbox is not None:
            x1, y1, x2, y2 = self.bbox
            bbox = (width - 1 - x2, y1, width - 1 - x1, y2)
        return Pose(kps, self.kp_threshold, self.track_id, bbox)
