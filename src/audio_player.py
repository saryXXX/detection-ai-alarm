"""
Looping alarm sound with a progressive volume ramp.

Backends (first available wins):
  * Windows MCI (winmm.dll, built in) -- plays MP3 / WAV / WMA, no extra package.
  * ffplay (from FFmpeg) if it is on the PATH -- any format, any OS.
  * afplay (macOS) / paplay (Linux) re-launched in a loop.
The sound keeps looping in a background thread until stop() is called, i.e.
until the wake-up challenge is solved.
"""

import math
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
import wave
from typing import Optional

DEFAULT_SOUND = "assets/sounds/default_alarm.wav"
CHIME_SOUNDS = {"rep": "assets/sounds/chime_rep.wav", "step": "assets/sounds/chime_step.wav",
                "finish": "assets/sounds/chime_step.wav"}


def _write_tones(path: str, pattern, volume: float = 0.6, rate: int = 22050) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    frames = bytearray()
    for freq, dur in pattern:
        n = int(rate * dur)
        for i in range(n):
            env = min(1.0, i / 200, (n - i) / 200)  # tiny fade to avoid clicks
            v = volume * env * math.sin(2 * math.pi * freq * i / rate) if freq else 0.0
            frames += struct.pack("<h", int(v * 32767))
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(frames))
    return path


def ensure_default_sound(path: str = DEFAULT_SOUND) -> str:
    """Generate a classic 'beep-beep' alarm WAV the first time it is needed."""
    if os.path.exists(path):
        return path
    pattern = [(880, 0.12), (0, 0.08), (880, 0.12), (0, 0.08), (1175, 0.18), (0, 0.6)]
    return _write_tones(path, pattern * 2)


def ensure_chimes():
    if not os.path.exists(CHIME_SOUNDS["rep"]):
        _write_tones(CHIME_SOUNDS["rep"], [(1320, 0.09)], volume=0.5)
    if not os.path.exists(CHIME_SOUNDS["step"]):
        _write_tones(CHIME_SOUNDS["step"], [(988, 0.1), (1319, 0.1), (1760, 0.22)], volume=0.5)


def play_chime(kind: str):
    """Short non-blocking feedback sound (rep counted / step done). Plays over the alarm song."""
    path = CHIME_SOUNDS.get(kind)
    if path is None:
        return
    try:
        ensure_chimes()
        if sys.platform == "win32":
            import winsound
            winsound.PlaySound(os.path.abspath(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
        elif shutil.which("afplay"):
            subprocess.Popen(["afplay", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif shutil.which("paplay"):
            subprocess.Popen(["paplay", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass  # feedback sounds are a nice-to-have, never crash the alarm for them


class AlarmPlayer:
    def __init__(self, path: str = "", ramp_s: float = 30.0, start_volume: float = 0.3, muted: bool = False):
        self.path = os.path.abspath(path) if path and os.path.exists(path) else os.path.abspath(ensure_default_sound())
        self.ramp_s = ramp_s
        self.start_volume = start_volume
        self.muted = muted  # used by tests / silent checks
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.backend = self._pick_backend()
        self.error: Optional[str] = None

    @staticmethod
    def _pick_backend() -> str:
        if sys.platform == "win32":
            return "mci"
        if shutil.which("ffplay"):
            return "ffplay"
        if shutil.which("afplay"):
            return "afplay"
        if shutil.which("paplay"):
            return "paplay"
        return "none"

    @property
    def is_playing(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def volume_at(self, elapsed: float) -> float:
        if self.muted:
            return 0.0
        if self.ramp_s <= 0:
            return 1.0
        return min(1.0, self.start_volume + (1 - self.start_volume) * elapsed / self.ramp_s)

    def start(self):
        if self.is_playing:
            return
        self._stop.clear()
        target = {"mci": self._run_mci, "ffplay": self._run_ffplay}.get(self.backend, self._run_simple)
        self._thread = threading.Thread(target=target, name="alarm-audio", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
        self._thread = None

    # ---------------------------------------------------------------- backends
    def _run_mci(self):
        import ctypes
        winmm = ctypes.WinDLL("winmm")
        send = winmm.mciSendStringW
        send.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint, ctypes.c_void_p]
        alias = f"wakealarm{id(self)}"
        buf = ctypes.create_unicode_buffer(128)

        def mci(cmd: str) -> str:
            err = send(cmd, buf, 128, None)
            if err:
                ebuf = ctypes.create_unicode_buffer(256)
                winmm.mciGetErrorStringW(err, ebuf, 256)
                raise RuntimeError(f"MCI '{cmd.split()[0]}': {ebuf.value}")
            return buf.value

        try:
            mci(f'open "{self.path}" type mpegvideo alias {alias}')
        except RuntimeError as e:
            self.error = str(e)
            return self._run_simple()
        t0 = time.monotonic()
        try:
            mci(f"setaudio {alias} volume to {int(self.volume_at(0) * 1000)}")
            mci(f"play {alias}")
            while not self._stop.is_set():
                mci(f"setaudio {alias} volume to {int(self.volume_at(time.monotonic() - t0) * 1000)}")
                if mci(f"status {alias} mode") == "stopped":  # end of song -> loop
                    mci(f"seek {alias} to start")
                    mci(f"play {alias}")
                self._stop.wait(0.25)
        except RuntimeError as e:
            self.error = str(e)
        finally:
            send(f"stop {alias}", None, 0, None)
            send(f"close {alias}", None, 0, None)

    def _run_ffplay(self):
        vol = 0 if self.muted else 100
        proc = subprocess.Popen(
            ["ffplay", "-nodisp", "-loglevel", "quiet", "-loop", "0", "-volume", str(vol), self.path],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        self._stop.wait()
        proc.terminate()

    def _run_simple(self):
        cmd = {"afplay": ["afplay"], "paplay": ["paplay"]}.get(self.backend)
        while not self._stop.is_set():
            if cmd is None or self.muted:
                if cmd is None and not self.muted:
                    print("\a", end="", flush=True)  # terminal bell as a last resort
                self._stop.wait(1.0)
                continue
            proc = subprocess.Popen(cmd + [self.path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            while proc.poll() is None and not self._stop.is_set():
                self._stop.wait(0.25)
            if proc.poll() is None:
                proc.terminate()
