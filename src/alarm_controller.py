"""
Alarm controller -- the UI-independent core shared by the Streamlit app and the CLI.

State machine:

    IDLE --arm()--> ARMED --(alarm time reached)--> RINGING --(5 moves done)--> DONE
                      ^                                ^                          |
                      +----------- acknowledge() ------+---- next day (repeat) ---+

* A background scheduler thread fires the alarm even if no browser tab is open.
* While RINGING the sound loops (volume ramping up) and every call to step()
  grabs a camera frame, tracks the sleeper and advances the challenge.
* While armed, Windows is asked not to go to sleep (otherwise an overnight alarm
  would never fire) and the armed state is saved so a restart re-arms it.
* There is deliberately no snooze and no stop button: the only way out is to
  finish the routine. If the camera cannot be opened at all, an emergency code
  (long random string to type) is the fallback so a hardware failure cannot
  leave the alarm ringing forever.
"""

import csv
import json
import os
import random
import string
import sys
import threading
import time
import webbrowser
from datetime import datetime, timedelta
from enum import Enum
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.audio_player import AlarmPlayer, play_chime
from src.challenge import ChallengeSession, Snapshot
from src.config import AlarmSettings, save_settings
from src.enhance import prepare_frame
from src.moves import build_move, load_move_overrides
from src.pose_tracker import PoseTracker, TrackFrame
from src.video_source import VideoSource
from src.visualizer import AlarmVisualizer

HISTORY_PATH = "output/wake_history.csv"
CAMERA_FAIL_S = 8.0  # camera dead for this long -> emergency code is offered


def keep_system_awake(on: bool):
    """Prevent (or allow again) Windows idle sleep. Must be called from a long-lived thread."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED if on else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(flags))
    except Exception:
        pass


class State(str, Enum):
    IDLE = "idle"
    ARMED = "armed"
    RINGING = "ringing"
    DONE = "done"


def next_trigger(alarm_time: str, weekdays: List[int], now: Optional[datetime] = None) -> datetime:
    """Next datetime matching HH:MM on one of `weekdays` (0=Mon). Empty weekdays = next occurrence."""
    now = now or datetime.now()
    h, m = (int(x) for x in alarm_time.split(":"))
    cand = now.replace(hour=h, minute=m, second=0, microsecond=0)
    if cand <= now:
        cand += timedelta(days=1)
    if weekdays:
        for _ in range(7):
            if cand.weekday() in weekdays:
                break
            cand += timedelta(days=1)
    return cand


class AlarmController:
    def __init__(self, settings: AlarmSettings, app_url: str = "http://localhost:8501",
                 persist: bool = True):
        self.settings = settings
        self.app_url = app_url
        self.lock = threading.RLock()
        self.state = State.IDLE
        self.next_trigger: Optional[datetime] = None
        self.practice = False
        self.rang_at: Optional[datetime] = None
        self.player: Optional[AlarmPlayer] = None
        self.source: Optional[VideoSource] = None
        self.tracker: Optional[PoseTracker] = None
        self.session: Optional[ChallengeSession] = None
        self.visualizer = AlarmVisualizer(mirror=settings.mirror)
        self.last_snapshot: Optional[Snapshot] = None
        self.last_result: Optional[dict] = None
        self.camera_error: Optional[str] = None
        self.emergency_code: Optional[str] = None
        self._camera_fail_since: Optional[float] = None
        self._fps = 0.0
        self._last_step_t: Optional[float] = None
        self._sched_stop = threading.Event()
        self._sched_thread: Optional[threading.Thread] = None
        self.persist = persist  # save the armed flag to configs/alarm_settings.json
        self._events_seen = 0
        if settings.armed:
            self.arm()  # the app was restarted while an alarm was set: re-arm it

    # ═══════════════════════════════════════════════════════════ scheduling
    def update_settings(self, settings: AlarmSettings):
        with self.lock:
            self.settings = settings.validate()
            self.visualizer.mirror = settings.mirror
            if self.state == State.ARMED:
                self.next_trigger = next_trigger(settings.alarm_time, settings.weekdays)

    def _set_armed_flag(self, armed: bool):
        if self.settings.armed != armed:
            self.settings.armed = armed
            if self.persist:
                try:
                    save_settings(self.settings)
                except OSError:
                    pass

    def arm(self):
        with self.lock:
            self.next_trigger = next_trigger(self.settings.alarm_time, self.settings.weekdays)
            if self.state in (State.IDLE, State.DONE):
                self.state = State.ARMED
            self._set_armed_flag(True)
            self._ensure_scheduler()
        self.preload()

    def _get_tracker(self) -> PoseTracker:
        s = self.settings
        if self.tracker is None or self.tracker.model_name != s.model or self.tracker.imgsz != s.imgsz:
            self.tracker = PoseTracker(model_name=s.model, imgsz=s.imgsz)
        return self.tracker

    def preload(self):
        """Load (and download if needed) the pose model and warm up the GPU in the background,
        so the first frame of the challenge is instant."""
        tracker = self._get_tracker()

        def _warm():
            try:
                tracker.warmup()
            except Exception as e:  # never break arming because of a warm-up problem
                print(f"[WARN] model warm-up failed: {e}")
        threading.Thread(target=_warm, name="model-preload", daemon=True).start()

    def disarm(self):
        with self.lock:
            if self.state == State.RINGING:
                return  # no escape while ringing
            self.next_trigger = None
            self.state = State.IDLE
            self._set_armed_flag(False)

    def seconds_to_alarm(self) -> Optional[float]:
        return None if self.next_trigger is None else (self.next_trigger - datetime.now()).total_seconds()

    def _ensure_scheduler(self):
        if self._sched_thread is None or not self._sched_thread.is_alive():
            self._sched_stop.clear()
            self._sched_thread = threading.Thread(target=self._scheduler, name="alarm-scheduler", daemon=True)
            self._sched_thread.start()

    def _scheduler(self):
        awake = None
        while not self._sched_stop.is_set():
            with self.lock:
                due = (self.state in (State.ARMED, State.DONE) and self.next_trigger is not None
                       and datetime.now() >= self.next_trigger)
                need_awake = self.next_trigger is not None or self.state == State.RINGING
            if need_awake != awake:  # SetThreadExecutionState is per thread: this thread holds it
                keep_system_awake(need_awake)
                awake = need_awake
            if due:
                self.ring(practice=False)
                if self.settings.open_browser_on_ring and self.app_url:
                    try:
                        webbrowser.open(self.app_url)
                    except Exception:
                        pass
            self._sched_stop.wait(0.5)
        keep_system_awake(False)

    # ═══════════════════════════════════════════════════════════ ringing
    def ring(self, practice: bool = False):
        """Start the challenge. practice=True runs it without sound and without logging."""
        with self.lock:
            if self.state == State.RINGING:
                return
            s = self.settings
            overrides = load_move_overrides()
            routine = list(s.routine)
            if s.shuffle_routine:
                random.shuffle(routine)
            steps = [(build_move(r["move"], overrides), float(r.get("target") or build_move(r["move"]).default_target))
                     for r in routine]
            self.session = ChallengeSession(steps, absence_reset_s=s.absence_reset_s, strict=s.strict_mode)
            self._get_tracker().reset()
            self.source = VideoSource(s.camera_index)
            self.practice = practice
            self.rang_at = datetime.now()
            self.camera_error = None
            self.emergency_code = None
            self._camera_fail_since = None
            self.last_snapshot = self.session.snapshot()
            self._events_seen = 0
            self.state = State.RINGING
            if not practice:
                self.player = AlarmPlayer(s.sound_path, ramp_s=s.volume_ramp_s)
                self.player.start()

    def step(self) -> Tuple[Optional[np.ndarray], Optional[Snapshot]]:
        """Process one camera frame. Returns (annotated BGR frame, snapshot)."""
        with self.lock:
            if self.state != State.RINGING or self.session is None:
                return None, self.last_snapshot
            ok, frame, t = self.source.read()
            if not ok:
                self._on_camera_failure()
                return None, self.last_snapshot
            self._camera_fail_since = None
            self.camera_error = None
            # downscale + low-light boost (dark bedroom) before pose estimation
            frame, boosted = prepare_frame(frame, self.settings.low_light_boost)
            track: TrackFrame = self.tracker.update(frame, t)
            snap = self.session.update(track.target, t)
            if len(self.session.events) > self._events_seen:
                ev = self.session.events[-1]
                self._events_seen = len(self.session.events)
                if self.settings.feedback_sounds:
                    play_chime(ev.kind)
            if self._last_step_t is not None and t > self._last_step_t:
                self._fps = 0.8 * self._fps + 0.2 / (t - self._last_step_t)
            self._last_step_t = t
            vis = self.visualizer.render(frame, track, snap, ringing=not self.practice,
                                         title="PRACTICE MODE" if self.practice else "WAKE-UP CHALLENGE",
                                         t=t, fps=self._fps, badge="LOW-LIGHT BOOST" if boosted else "")
            self.last_snapshot = snap
            if snap.done:
                self._finish(solved=True)
            return vis, snap

    def _on_camera_failure(self):
        now = time.monotonic()
        self.source.release()
        if self._camera_fail_since is None:
            self._camera_fail_since = now
        self.camera_error = f"Camera {self.settings.camera_index} unavailable"
        if now - self._camera_fail_since > CAMERA_FAIL_S and self.emergency_code is None:
            self.emergency_code = "".join(random.choices(string.ascii_uppercase + string.digits, k=24))

    def emergency_stop(self, typed: str) -> bool:
        """Only possible when the camera is broken, and only with the exact random code."""
        with self.lock:
            if self.state == State.RINGING and self.emergency_code and typed.strip().upper() == self.emergency_code:
                self._finish(solved=False)
                return True
            return False

    def stop_practice(self):
        with self.lock:
            if self.state == State.RINGING and self.practice:
                self._finish(solved=False)

    def _finish(self, solved: bool):
        if self.player is not None:
            self.player.stop()
            self.player = None
        if self.source is not None:
            self.source.release()
        sess = self.session
        self.last_result = {
            "solved": solved,
            "practice": self.practice,
            "rang_at": self.rang_at.isoformat(timespec="seconds") if self.rang_at else "",
            "solved_at": datetime.now().isoformat(timespec="seconds"),
            "duration_s": round(sess.snapshot().elapsed_s, 1) if sess else 0.0,
            "absence_resets": sess.absence_resets if sess else 0,
            "steps": [(k, None if d is None else round(d, 1)) for k, d in sess.step_durations()] if sess else [],
        }
        if not self.practice:
            self._log(self.last_result)
        was_practice = self.practice
        self.state = State.DONE
        self._last_step_t = None
        # repeating alarm: schedule tomorrow's (or the next weekday's) ring right away
        if not was_practice and self.settings.weekdays:
            self.next_trigger = next_trigger(self.settings.alarm_time, self.settings.weekdays,
                                             datetime.now() + timedelta(minutes=1))
        elif not was_practice:
            self.next_trigger = None
            self._set_armed_flag(False)

    def acknowledge(self):
        with self.lock:
            if self.state == State.DONE:
                self.state = State.ARMED if self.next_trigger else State.IDLE

    @staticmethod
    def _log(result: dict, path: str = HISTORY_PATH):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        new = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["rang_at", "solved_at", "duration_s", "solved", "absence_resets", "steps"])
            w.writerow([result["rang_at"], result["solved_at"], result["duration_s"], result["solved"],
                        result["absence_resets"], json.dumps(result["steps"])])

    def shutdown(self):
        self._sched_stop.set()
        with self.lock:
            if self.player is not None:
                self.player.stop()
            if self.source is not None:
                self.source.release()
