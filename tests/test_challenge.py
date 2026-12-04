from datetime import datetime

import pytest

from src.alarm_controller import next_trigger
from src.challenge import ChallengeSession, HoldRunner, RepRunner
from src.moves import ArmsUp, OverheadPress, Squat, TPose
from tests import poses as P

FPS = 10.0


def feed(runner_or_session, frames, t0=0.0):
    """frames: list of (pose_factory_or_None, n_frames). Returns the end time."""
    t = t0
    for factory, n in frames:
        for _ in range(n):
            runner_or_session.update(factory() if factory else None, t)
            t += 1 / FPS
    return t


def test_hold_completes_after_duration():
    r = HoldRunner(ArmsUp(), hold_s=2.0)
    feed(r, [(P.arms_up, 15)])
    assert not r.done and 1.3 < r.held < 1.5
    feed(r, [(P.arms_up, 10)], t0=1.5)
    assert r.done


def test_hold_tolerates_single_bad_frame_but_resets_on_long_break():
    r = HoldRunner(ArmsUp(), hold_s=5.0, grace_s=0.35)
    t = feed(r, [(P.arms_up, 10), (P.standing, 2), (P.arms_up, 5)])
    assert r.held > 1.4  # 2 bad frames = 0.2 s < grace: timer kept running
    feed(r, [(P.standing, 6), (P.arms_up, 3)], t0=t)
    assert r.held < 0.3  # 0.6 s break > grace: timer restarted


def test_rep_counting_squats():
    r = RepRunner(Squat(), target_reps=3)
    feed(r, [(P.standing, 3), (P.squat_down, 3), (P.standing, 3), (P.squat_down, 3), (P.standing, 3)])
    assert r.count == 2 and not r.done
    feed(r, [(P.squat_down, 3), (P.standing, 3)], t0=10)
    assert r.count == 3 and r.done


def test_rep_requires_full_cycle_and_debounce():
    r = RepRunner(Squat(), target_reps=3, min_phase_frames=2)
    # single-frame dips are noise, not reps
    feed(r, [(P.standing, 3), (P.squat_down, 1), (P.standing, 3), (P.squat_down, 1), (P.standing, 3)])
    assert r.count == 0
    # starting in the down position does not count until a full up-down-up cycle
    r2 = RepRunner(Squat(), target_reps=3)
    feed(r2, [(P.squat_down, 3), (P.standing, 3)])
    assert r2.count == 0


def test_overhead_press_reps():
    r = RepRunner(OverheadPress(), target_reps=2)
    feed(r, [(P.standing, 3), (P.arms_up, 3), (P.standing, 3), (P.arms_up, 3), (P.standing, 3)])
    assert r.done


def make_session(**kw):
    return ChallengeSession([(ArmsUp(), 1.0), (TPose(), 1.0), (Squat(), 1)], **kw)


def test_session_runs_steps_in_order():
    s = make_session()
    t = feed(s, [(P.t_pose, 20)])  # wrong move first: nothing happens
    assert s.index == 0
    t = feed(s, [(P.arms_up, 12)], t0=t)
    assert s.index == 1
    t = feed(s, [(P.t_pose, 12)], t0=t)
    assert s.index == 2
    feed(s, [(P.standing, 3), (P.squat_down, 3), (P.standing, 3)], t0=t)
    snap = s.snapshot()
    assert snap.done and s.done
    assert [st.status for st in snap.steps] == ["done", "done", "done"]
    assert all(d is not None for _, d in s.step_durations())


def test_absence_resets_current_step():
    s = ChallengeSession([(Squat(), 3)], absence_reset_s=2.0)
    t = feed(s, [(P.standing, 3), (P.squat_down, 3), (P.standing, 3)])
    assert s.runners[0].count == 1
    t = feed(s, [(None, 25)], t0=t)  # 2.5 s away
    assert s.runners[0].count == 0 and s.absence_resets == 1


def test_strict_mode_restarts_routine():
    s = make_session(absence_reset_s=2.0, strict=True)
    t = feed(s, [(P.arms_up, 12)])
    assert s.index == 1
    feed(s, [(None, 25)], t0=t)
    assert s.index == 0 and s.absence_resets == 1


def test_short_absence_is_tolerated():
    s = ChallengeSession([(Squat(), 3)], absence_reset_s=5.0)
    t = feed(s, [(P.standing, 3), (P.squat_down, 3), (P.standing, 3)])
    feed(s, [(None, 10)], t0=t)
    assert s.runners[0].count == 1 and s.absence_resets == 0


@pytest.mark.parametrize("now,days,expected", [
    (datetime(2026, 11, 26, 6, 0), [], datetime(2026, 11, 26, 7, 0)),        # later today
    (datetime(2026, 11, 26, 8, 0), [], datetime(2026, 11, 27, 7, 0)),        # tomorrow
    (datetime(2026, 11, 27, 8, 0), [0, 1, 2, 3, 4], datetime(2026, 11, 30, 7, 0)),  # Fri -> Mon
    (datetime(2026, 11, 28, 6, 0), [5], datetime(2026, 11, 28, 7, 0)),       # Saturday only
])
def test_next_trigger(now, days, expected):
    assert next_trigger("07:00", days, now) == expected


def test_session_emits_feedback_events():
    s = ChallengeSession([(Squat(), 2), (ArmsUp(), 0.5)])
    t = feed(s, [(P.standing, 3), (P.squat_down, 3), (P.standing, 3)])
    assert s.events[-1].kind == "rep"
    t = feed(s, [(P.squat_down, 3), (P.standing, 3)], t0=t)
    assert s.events[-1].kind == "step" and s.snapshot().required == ArmsUp.required
    feed(s, [(P.arms_up, 8)], t0=t)
    assert s.events[-1].kind == "finish" and s.snapshot().pose_ok


def test_hold_survives_borderline_jitter():
    borderline = lambda: P.pose(P.HEAD, P.SHOULDERS, {"l_elbow": (360, 120), "r_elbow": (240, 120),
                                                      "l_wrist": (365, 85), "r_wrist": (235, 85)})
    r = HoldRunner(ArmsUp(), hold_s=2.0)
    t = feed(r, [(P.arms_up, 3)])
    feed(r, [(borderline, 5), (P.arms_up, 1), (borderline, 12)], t0=t)  # jitter around the threshold
    assert r.done
