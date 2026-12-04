"""
Temporal logic of the wake-up challenge.

The pose tracker gives one landmark set per frame; this module turns that stream
into progress over time:

  HoldRunner     -- the posture must stay correct for `hold_s` seconds. Short
                    dropouts (< grace_s, e.g. one bad frame) are tolerated.
  RepRunner      -- frames are mapped to phases; a phase must be stable for
                    `min_phase_frames` frames (debounce) and a repetition is
                    counted each time the move's phase sequence completes.
  ChallengeSession -- runs the steps one after the other, handles the user
                    leaving the camera (anti-cheat: progress is reset after
                    `absence_reset_s`, the whole routine in strict mode) and
                    records per-step timings for the wake-up history.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from src.geometry import Pose
from src.moves import Move


class HoldRunner:
    def __init__(self, move: Move, hold_s: float, grace_s: float = 0.35):
        self.move, self.hold_s, self.grace_s = move, float(hold_s), grace_s
        self.reset()

    def reset(self):
        self._start: Optional[float] = None
        self._last_ok: Optional[float] = None
        self.held = 0.0
        self.best = 0.0
        self.hint = self.move.instruction
        self.visible = False
        self.ok = False  # posture currently correct

    @property
    def done(self) -> bool:
        return self.held >= self.hold_s

    @property
    def progress(self) -> float:
        return min(self.held / self.hold_s, 1.0) if self.hold_s > 0 else 1.0

    @property
    def detail(self) -> str:
        return f"{min(self.held, self.hold_s):.1f}s / {self.hold_s:g}s"

    def update(self, pose: Optional[Pose], t: float):
        if self.done:
            return
        # hysteresis: once the hold has started, the looser "relaxed" thresholds apply
        c = self.move.check(pose, holding=self._start is not None)
        self.visible = c.visible
        self.ok = c.phase == "ok"
        if c.phase == "ok":
            if self._start is None:
                self._start = t
            self._last_ok = t
            self.held = t - self._start
            self.best = max(self.best, self.held)
            self.hint = "Hold it!" if not self.done else "Done!"
        else:
            if self._start is not None and t - self._last_ok > self.grace_s:
                self._start, self.held = None, 0.0
            self.hint = c.hint or self.move.instruction


class RepRunner:
    def __init__(self, move: Move, target_reps: Optional[int], min_phase_frames: int = 2):
        if not move.sequence:
            raise ValueError(f"{move.key} is not a rep move")
        self.move, self.target = move, (int(target_reps) if target_reps else None)
        self.min_phase_frames = min_phase_frames
        self.reset()

    def reset(self):
        self.count = 0
        self._idx = 0
        self._cand: Optional[str] = None
        self._streak = 0
        self.phase: Optional[str] = None  # last stable phase
        self.hint = self.move.instruction
        self.visible = False
        self.ok = False  # a known phase is currently recognised
        self.rep_times: List[float] = []

    @property
    def done(self) -> bool:
        return self.target is not None and self.count >= self.target

    @property
    def progress(self) -> float:
        if not self.target:
            return 0.0
        partial = self._idx / len(self.move.sequence)
        return min((self.count + partial) / self.target, 1.0)

    @property
    def detail(self) -> str:
        return f"{self.count} / {self.target}" if self.target else str(self.count)

    @property
    def expected_phase(self) -> str:
        return self.move.sequence[self._idx]

    def update(self, pose: Optional[Pose], t: float):
        if self.done:
            return
        c = self.move.check(pose)
        self.visible = c.visible
        self.ok = c.phase is not None
        ph = c.phase
        if ph is not None and ph == self._cand:
            self._streak += 1
        else:
            self._cand, self._streak = ph, (1 if ph is not None else 0)
        if ph is not None and self._streak >= self.min_phase_frames and ph != self.phase:
            self.phase = ph
            self._feed(ph, t)
        if not c.visible:
            self.hint = c.hint
        elif self.done:
            self.hint = "Done!"
        else:
            self.hint = self.move.phase_hints.get(self.expected_phase, self.move.instruction)

    def _feed(self, phase: str, t: float):
        seq = self.move.sequence
        if phase != seq[self._idx]:
            return
        self._idx += 1
        if self._idx == len(seq):
            self.count += 1
            self.rep_times.append(t)
            # sequences like (up, down, up) share their first/last phase: chain reps
            self._idx = 1 if seq[0] == seq[-1] else 0


def make_runner(move: Move, target: float, grace_s: float = 0.35, min_phase_frames: int = 2):
    if move.kind == "hold":
        return HoldRunner(move, target, grace_s)
    return RepRunner(move, int(target), min_phase_frames)


# ═══════════════════════════════════════════════════════════════ session
@dataclass
class StepView:
    name: str
    instruction: str
    target_text: str
    status: str          # "done" | "active" | "pending"
    progress: float
    detail: str
    full_body: bool


@dataclass
class Snapshot:
    steps: List[StepView]
    index: int
    hint: str
    person_visible: bool
    done: bool
    elapsed_s: float
    absent_s: float
    absence_resets: int
    message: str = ""
    pose_ok: bool = False                      # current posture/phase is recognised (skeleton turns green)
    required: Tuple[str, ...] = ()             # keypoints the current move relies on (highlighted)
    event: Optional["Event"] = None            # latest feedback event (rep / step / reset)

    @property
    def current(self) -> Optional[StepView]:
        return self.steps[self.index] if 0 <= self.index < len(self.steps) else None


@dataclass
class Event:
    kind: str    # "rep" | "step" | "reset" | "finish"
    text: str
    t: float


@dataclass
class StepRecord:
    move: str
    started_at: float
    finished_at: Optional[float] = None

    @property
    def duration(self) -> Optional[float]:
        return None if self.finished_at is None else self.finished_at - self.started_at


class ChallengeSession:
    def __init__(
        self,
        steps: List[Tuple[Move, float]],
        absence_reset_s: float = 10.0,
        strict: bool = False,
        grace_s: float = 0.35,
        min_phase_frames: int = 2,
    ):
        if not steps:
            raise ValueError("a challenge needs at least one step")
        self.steps = steps
        self.absence_reset_s = absence_reset_s
        self.strict = strict
        self._mk = lambda m, tgt: make_runner(m, tgt, grace_s, min_phase_frames)
        self.runners = [self._mk(m, tgt) for m, tgt in steps]
        self.index = 0
        self.started_at: Optional[float] = None
        self.finished_at: Optional[float] = None
        self.records: List[StepRecord] = []
        self.absence_resets = 0
        self._absent_since: Optional[float] = None
        self._absence_applied = False
        self._message = ""
        self._last_t = 0.0
        self.events: List[Event] = []

    @property
    def done(self) -> bool:
        return self.index >= len(self.runners)

    def _emit(self, kind: str, text: str, t: float):
        self.events.append(Event(kind, text, t))

    def update(self, pose: Optional[Pose], t: float) -> Snapshot:
        if self.started_at is None:
            self.started_at = t
            self.records.append(StepRecord(self.steps[0][0].key, t))
        self._last_t = t
        if self.done:
            return self.snapshot()

        self._handle_absence(pose, t)
        runner = self.runners[self.index]
        before = getattr(runner, "count", 0)
        runner.update(pose, t)
        if getattr(runner, "count", 0) > before and not runner.done:
            self._emit("rep", f"+1   {runner.detail}", t)
        if runner.done:
            self.records[-1].finished_at = t
            self.index += 1
            self._message = f"{self.steps[self.index - 1][0].name} done!"
            if self.done:
                self.finished_at = t
                self._emit("finish", "ALL DONE!", t)
            else:
                self._emit("step", self._message, t)
                self.records.append(StepRecord(self.steps[self.index][0].key, t))
        return self.snapshot()

    def _handle_absence(self, pose: Optional[Pose], t: float):
        if pose is not None:
            self._absent_since, self._absence_applied = None, False
            return
        if self._absent_since is None:
            self._absent_since = t
        if not self._absence_applied and t - self._absent_since >= self.absence_reset_s:
            self._absence_applied = True
            self.absence_resets += 1
            if self.strict and self.index > 0:
                self.index = 0
                self.runners = [self._mk(m, tgt) for m, tgt in self.steps]
                self.records.append(StepRecord(self.steps[0][0].key, t))
                self._message = "You left - routine restarted from step 1!"
            else:
                self.runners[self.index].reset()
                self._message = "You left - this move starts over!"
            self._emit("reset", self._message, t)

    def snapshot(self) -> Snapshot:
        views = []
        for i, ((move, target), r) in enumerate(zip(self.steps, self.runners)):
            status = "done" if i < self.index else ("active" if i == self.index else "pending")
            views.append(StepView(
                name=move.name, instruction=move.instruction, target_text=move.target_text(target),
                status=status, progress=1.0 if status == "done" else r.progress,
                detail=r.detail, full_body=move.full_body,
            ))
        required: Tuple[str, ...] = ()
        if self.done:
            hint, visible, ok = "All moves completed - good morning!", True, True
        else:
            r = self.runners[self.index]
            hint, visible, ok = r.hint, r.visible, r.ok
            required = self.steps[self.index][0].required
        absent = 0.0 if self._absent_since is None else self._last_t - self._absent_since
        elapsed = 0.0 if self.started_at is None else (self.finished_at or self._last_t) - self.started_at
        return Snapshot(views, self.index, hint, visible, self.done, elapsed, absent,
                        self.absence_resets, self._message, pose_ok=ok, required=required,
                        event=self.events[-1] if self.events else None)

    def step_durations(self) -> List[Tuple[str, Optional[float]]]:
        return [(r.move, r.duration) for r in self.records]
