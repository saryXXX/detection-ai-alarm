"""
User settings (alarm time, days, song, routine, camera...) persisted as JSON in
configs/alarm_settings.json so the alarm survives an app restart.
"""

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List

from src.custom_moves import register_custom_moves
from src.moves import DEFAULT_ROUTINE, MOVE_LIBRARY

register_custom_moves()  # taught moves (configs/custom_moves/*.json) join the move library

SETTINGS_PATH = "configs/alarm_settings.json"
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


@dataclass
class AlarmSettings:
    alarm_time: str = "07:00"                      # HH:MM, local time
    weekdays: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])  # 0=Mon; empty = one-shot
    sound_path: str = ""                           # "" -> generated default beep
    volume_ramp_s: float = 30.0                    # seconds to go from 30 % to 100 % volume
    routine: List[Dict] = field(default_factory=lambda: [dict(s) for s in DEFAULT_ROUTINE])
    shuffle_routine: bool = False                  # random order every morning (no muscle memory)
    strict_mode: bool = False                      # leaving the camera restarts the whole routine
    absence_reset_s: float = 10.0                  # how long you may leave the frame
    camera_index: int = 0
    mirror: bool = True
    model: str = "yolo11n-pose.pt"
    imgsz: int = 640
    open_browser_on_ring: bool = True
    feedback_sounds: bool = True                   # chime on every rep / finished move
    low_light_boost: bool = True                   # brighten dark frames before pose estimation
    armed: bool = False                            # remembered so a restart keeps the alarm on

    def validate(self) -> "AlarmSettings":
        h, m = (int(x) for x in self.alarm_time.split(":"))
        if not (0 <= h < 24 and 0 <= m < 60):
            raise ValueError(f"invalid alarm time {self.alarm_time}")
        self.routine = [s for s in self.routine if s.get("move") in MOVE_LIBRARY]
        if not self.routine:
            self.routine = [dict(s) for s in DEFAULT_ROUTINE]
        self.weekdays = sorted({int(d) for d in self.weekdays if 0 <= int(d) <= 6})
        return self


def load_settings(path: str = SETTINGS_PATH) -> AlarmSettings:
    if not os.path.exists(path):
        return AlarmSettings()
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    known = AlarmSettings.__dataclass_fields__.keys()
    return AlarmSettings(**{k: v for k, v in data.items() if k in known}).validate()


def save_settings(settings: AlarmSettings, path: str = SETTINGS_PATH):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(settings.validate()), f, indent=2)
