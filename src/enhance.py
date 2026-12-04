"""
Frame preparation before pose estimation.

* Downscale to PROCESS_WIDTH (YOLO letterboxes to 640 anyway; fewer pixels to
  draw / encode / send to the browser).
* Low-light boost: an alarm usually rings in a dark bedroom, where the pose model
  loses keypoints first. When the frame is dark, apply an adaptive gamma (lifts
  the shadows towards a mid-grey mean) followed by CLAHE on the luminance channel
  (local contrast) -- the colours are left untouched. ~2-3 ms at 960 px.
"""

from typing import Tuple

import cv2
import numpy as np

PROCESS_WIDTH = 960
DARK_MEAN = 85.0      # mean luminance (0-255) below which the boost kicks in
TARGET_MEAN = 120.0

_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def frame_brightness(frame: np.ndarray) -> float:
    small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
    return float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())


def enhance_low_light(frame: np.ndarray) -> np.ndarray:
    mean = max(frame_brightness(frame), 1.0)
    gamma = float(np.clip(np.log(TARGET_MEAN / 255.0) / np.log(mean / 255.0), 0.35, 1.0))
    lut = (np.linspace(0, 1, 256) ** gamma * 255).astype(np.uint8)
    out = cv2.LUT(frame, lut)
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    lab[..., 0] = _clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def prepare_frame(frame: np.ndarray, low_light_boost: bool = True, width: int = PROCESS_WIDTH) -> Tuple[np.ndarray, bool]:
    """Returns (frame ready for tracking and display, whether the low-light boost was applied)."""
    h, w = frame.shape[:2]
    if w > width:
        frame = cv2.resize(frame, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    if low_light_boost and frame_brightness(frame) < DARK_MEAN:
        return enhance_low_light(frame), True
    return frame, False
