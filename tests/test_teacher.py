import pytest
import numpy as np

from src.custom_moves import make_move_class
from src.enhance import enhance_low_light, frame_brightness, prepare_frame
from src.pose_tracker import TrackFrame
from src.teacher import GET_READY_S, MoveTeacher
from tests import poses as P

FPS = 15


@pytest.fixture(autouse=True)
def _no_debug_dumps(tmp_path, monkeypatch):
    import src.teacher
    monkeypatch.setattr(src.teacher, "DEBUG_DIR", str(tmp_path / "teach_debug"))


class FakeSource:
    """Black 1280x720 frames at FPS with file-like timestamps."""
    def __init__(self):
        self.i = 0

    def read(self):
        t = self.i / FPS
        self.i += 1
        return True, np.zeros((720, 1280, 3), np.uint8), t

    def release(self):
        pass


class FakeTracker:
    """Returns a scripted pose depending on the time (scaled to the 960-px processing frame)."""
    def __init__(self, script):
        self.script = script

    def reset(self):
        pass

    def update(self, frame, t):
        return TrackFrame(target=self.script(t), persons=[], locked_id=1)


def arm_raise_script(neutral_until):
    def f(t):
        if t < neutral_until:
            return P.standing()
        return P.arms_up() if int(t * 2) % 2 else P.standing()  # up / down every 0.5 s
    return f


def run(teacher, max_frames=2000):
    for _ in range(max_frames):
        img, _ = teacher.step()
        if teacher.finished:
            return
        assert img is not None and img.shape[1] == 960
    raise AssertionError("teaching never finished")


def test_teacher_learns_reps_end_to_end():
    neutral_end = GET_READY_S + 3.0
    t = MoveTeacher("Arm raise", "reps", FakeTracker(arm_raise_script(neutral_end)), FakeSource())
    run(t)
    assert t.error is None, t.error
    n_neutral, demo_frames = t.frames_collected()
    assert n_neutral >= 40 and all(n >= 100 for n in demo_frames)
    assert t.spec["demo_reps_counted"] >= 10  # 2 demos x 8 s at 1 rep/s
    move = make_move_class(t.spec)()
    assert move.check(P.arms_up()).phase == "peak" and move.check(P.standing()).phase == "start"


def test_teacher_reports_failure_when_nothing_changes():
    t = MoveTeacher("Nothing", "hold", FakeTracker(lambda t: P.standing()), FakeSource())
    run(t)
    assert t.spec is None and "normal position" in t.error


def test_low_light_boost():
    dark = np.full((720, 1280, 3), 25, np.uint8)
    dark[300:400, 500:700] = 60
    out, boosted = prepare_frame(dark)
    assert boosted and out.shape == (540, 960, 3)
    assert frame_brightness(out) > 2 * frame_brightness(dark)
    bright = np.full((720, 1280, 3), 150, np.uint8)
    out, boosted = prepare_frame(bright)
    assert not boosted
    assert enhance_low_light(dark).dtype == np.uint8
