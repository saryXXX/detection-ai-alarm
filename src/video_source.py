"""
Frame source: live webcam or a recorded video file.

Webcam: frames are grabbed in a background thread and only the NEWEST one is
kept. Without this, OpenCV's internal buffer hands out frames that are several
hundred ms old whenever processing is slower than the camera, and the overlay
reacts late to the user's moves.

Timestamps matter for the hold timers: for a webcam they come from the wall
clock at capture time, for a file they come from the frame index / FPS so that
evaluating a recorded clip is deterministic (same result whatever the speed).
"""

import os
import sys
import threading
import time
from typing import Optional, Tuple, Union

import cv2
import numpy as np


class VideoSource:
    def __init__(self, source: Union[int, str] = 0, width: int = 1280, height: int = 720):
        self.source = source
        self.is_file = isinstance(source, str) and not source.isdigit()
        if not self.is_file:
            self.source = int(source)
        self.width, self.height = width, height
        self.cap: Optional[cv2.VideoCapture] = None
        self.fps = 30.0
        self.frame_idx = 0
        self.frame_count = 0
        # threaded webcam grabber
        self._lock = threading.Condition()
        self._latest: Optional[Tuple[np.ndarray, float, int]] = None
        self._seq = 0
        self._served = -1
        self._grab_ok = True
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def open(self) -> bool:
        if self.cap is not None and self.cap.isOpened():
            return True
        if self.is_file:
            if not os.path.exists(self.source):
                return False
            self.cap = cv2.VideoCapture(self.source)
        else:
            # DirectShow opens webcams much faster than MSMF on Windows
            backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
            self.cap = cv2.VideoCapture(self.source, backend)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(self.source)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            self.cap = None
            return False
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and 1 < fps < 240 else 30.0
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.frame_idx = 0
        if not self.is_file:
            self._stop.clear()
            self._grab_ok = True
            self._thread = threading.Thread(target=self._grab_loop, name="camera-grabber", daemon=True)
            self._thread.start()
        return True

    def _grab_loop(self):
        cap = self.cap
        while not self._stop.is_set() and cap is not None:
            ok, frame = cap.read()
            with self._lock:
                if not ok:
                    self._grab_ok = False
                    self._lock.notify_all()
                    return
                self._seq += 1
                self._latest = (frame, time.monotonic(), self._seq)
                self._lock.notify_all()

    def read(self, timeout: float = 2.0) -> Tuple[bool, Optional[np.ndarray], float]:
        """Returns (ok, frame, timestamp_seconds). Webcam: always the newest frame not yet served."""
        if self.cap is None and not self.open():
            return False, None, time.monotonic()
        if self.is_file:
            ok, frame = self.cap.read()
            if not ok:
                return False, None, time.monotonic()
            t = self.frame_idx / self.fps
            self.frame_idx += 1
            return True, frame, t
        with self._lock:
            ok = self._lock.wait_for(lambda: not self._grab_ok or
                                     (self._latest is not None and self._latest[2] != self._served), timeout)
            if not ok or not self._grab_ok or self._latest is None:
                return False, None, time.monotonic()
            frame, t, seq = self._latest
            self._served = seq
        self.frame_idx += 1
        return True, frame, t

    def release(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(1.0)
            self._thread = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self._latest, self._served = None, -1

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc):
        self.release()
