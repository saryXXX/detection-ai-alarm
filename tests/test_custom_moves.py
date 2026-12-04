import numpy as np
import pytest

from src.challenge import HoldRunner, RepRunner
from src.custom_moves import (TeachError, learn_move, make_move_class, register, delete_custom, save_spec,
                              custom_keys)
from src.geometry import Pose
from src.moves import MOVE_LIBRARY
from src.pose_features import LEG_GROUPS, pose_features
from tests import poses as P

rng = np.random.default_rng(42)


def noisy(pose: Pose, px: float = 4.0) -> Pose:
    kps = pose.kps.copy()
    kps[:, :2] += rng.normal(0, px, (17, 2))
    return Pose(kps)


def frames(factory, n=30):
    return [pose_features(noisy(factory())) for _ in range(n)]


def alternate(a, b, cycles=4, per=8):
    out = []
    for _ in range(cycles):
        out += frames(a, per) + frames(b, per)
    return out + frames(a, per)


def test_learn_hold_recognises_taught_pose_only():
    spec = learn_move("Hands on head", "hold", [frames(P.hands_on_head) for _ in range(3)], frames(P.standing))
    move = make_move_class(spec)()
    assert move.check(noisy(P.hands_on_head())).phase == "ok"
    assert move.check(P.standing()).phase is None
    assert move.check(P.arms_up()).phase is None
    assert move.check(P.t_pose()).phase is None
    assert not spec["full_body"]  # legs don't change -> not required


def test_learnt_hold_ignores_missing_legs():
    spec = learn_move("T", "hold", [frames(P.t_pose) for _ in range(3)], frames(P.standing))
    move = make_move_class(spec)()
    upper = P.pose(P.HEAD, P.SHOULDERS, P.HIPS, P.T_ARMS)  # no knees / ankles
    assert move.check(upper).phase == "ok"


def test_learnt_hold_runner_completes():
    spec = learn_move("T", "hold", [frames(P.t_pose) for _ in range(3)], frames(P.standing), target=1.0)
    r = HoldRunner(make_move_class(spec)(), 1.0)
    for i in range(15):
        r.update(noisy(P.t_pose()), i / 10)
    assert r.done


def test_learn_reps_and_count():
    demos = [alternate(P.standing, P.arms_up), alternate(P.standing, P.arms_up)]
    spec = learn_move("Arm raise", "reps", demos, frames(P.standing))
    assert spec["sequence"] == ["start", "peak", "start"]
    assert spec["demo_reps_counted"] == 8
    r = RepRunner(make_move_class(spec)(), None)
    t = 0.0
    for f in [P.standing] * 4 + [P.arms_up] * 4 + [P.standing] * 4 + [P.arms_up] * 4 + [P.standing] * 4:
        r.update(noisy(f()), t)
        t += 0.1
    assert r.count == 2


def test_learn_reps_start_is_first_position():
    spec = learn_move("Squat", "reps", [alternate(P.squat_down, P.standing)], frames(P.standing))
    move = make_move_class(spec)()
    f, v = pose_features(P.squat_down())
    assert move.phase_from_features(f, v) == "start"


def test_rejects_pose_identical_to_neutral():
    with pytest.raises(TeachError):
        learn_move("Nothing", "hold", [frames(P.standing) for _ in range(3)], frames(P.standing))


def test_rejects_reps_without_movement():
    with pytest.raises(TeachError):
        learn_move("Still", "reps", [frames(P.standing, 60)], frames(P.standing))


def test_rejects_when_nobody_seen():
    with pytest.raises(TeachError):
        learn_move("Ghost", "hold", [[], [], []], [])


def test_save_register_delete(tmp_path, monkeypatch):
    import src.custom_moves as cm
    monkeypatch.setattr(cm, "CUSTOM_DIR", str(tmp_path))
    spec = learn_move("My Pose!", "hold", [frames(P.hands_on_head) for _ in range(3)], frames(P.standing))
    assert spec["key"] == "custom_my_pose"
    save_spec(spec)
    assert "custom_my_pose" in MOVE_LIBRARY and "custom_my_pose" in custom_keys()
    assert cm.register_custom_moves(str(tmp_path)) == ["custom_my_pose"]
    delete_custom("custom_my_pose")
    assert "custom_my_pose" not in MOVE_LIBRARY and not list(tmp_path.iterdir())


def test_cannot_shadow_builtin():
    spec = learn_move("x", "hold", [frames(P.hands_on_head) for _ in range(3)], frames(P.standing))
    spec["key"] = "squat"
    with pytest.raises(ValueError):
        register(spec)


# ── robustness on real-webcam-like data ─────────────────────────────────────
def _noisy_frames(parts, n, rng, garbage_legs=False, drop=()):
    from src.pose_features import pose_features as pf
    out = []
    for _ in range(n):
        pts = {}
        for p in parts:
            pts.update(p)
        frame = {}
        for k, (x, y) in pts.items():
            if k in drop:
                continue
            if garbage_legs and ("knee" in k or "ankle" in k):
                frame[k] = (rng.uniform(150, 450), rng.uniform(300, 700))  # hallucinated legs (under a desk)
            else:
                frame[k] = (x + rng.normal(0, 4), y + rng.normal(0, 4))
        out.append(pf(P.pose(frame)))
    return out


def test_hold_ignores_jittery_hallucinated_legs():
    rng = np.random.default_rng(1)
    neutral = _noisy_frames((P.HEAD, P.SHOULDERS, P.HIPS, P.LEGS_STANDING, P.ARMS_DOWN), 45, rng, True)
    demos = [_noisy_frames((P.HEAD, P.SHOULDERS, P.HIPS, P.LEGS_STANDING, P.ONE_ARM_UP), 45, rng, True)
             for _ in range(3)]
    spec = learn_move("Wave", "hold", demos, neutral)
    assert not set(spec["relevant"]) & LEG_GROUPS
    assert spec["stats"]["spread"] < 0.15  # leg jitter no longer inflates the spread


def test_rejects_move_made_only_of_parts_leaving_the_frame():
    """Only parts DISAPPEARING would also match someone walking away from the camera."""
    rng = np.random.default_rng(2)
    neutral = _noisy_frames((P.HEAD, P.SHOULDERS, P.HIPS, P.ARMS_DOWN), 45, rng)
    demos = [_noisy_frames((P.HEAD, P.SHOULDERS, P.HIPS), 45, rng) for _ in range(3)]
    with pytest.raises(TeachError, match="leave the picture"):
        learn_move("Hide", "hold", demos, neutral)


def test_hold_learns_parts_that_come_into_view():
    """Close webcam: only the head is visible when standing, the raised arms appear for the pose."""
    rng = np.random.default_rng(3)
    legs = ("l_knee", "r_knee", "l_ankle", "r_ankle", "l_hip", "r_hip")
    neutral = _noisy_frames((P.HEAD, P.SHOULDERS), 30, rng, drop=("l_shoulder", "r_shoulder"))
    demos = [_noisy_frames((P.HEAD, P.SHOULDERS, P.HIPS, P.HANDS_ON_HEAD), 30, rng, drop=legs) for _ in range(3)]
    spec = learn_move("Hands up", "hold", demos, neutral)
    move = make_move_class(spec)()
    assert all(move.phase_from_features(f, v) == "ok" for d in demos for f, v in d[5:])
    assert all(move.phase_from_features(f, v) is None for f, v in neutral)


def test_upper_body_only_in_bed():
    """Close webcam in bed: head + shoulders only, no hips/legs ever; the arms come up for the move."""
    rng = np.random.default_rng(4)
    lying = _noisy_frames((P.HEAD, P.SHOULDERS), 30, rng)
    demos = [_noisy_frames((P.HEAD, P.SHOULDERS, P.ARMS_UP), 30, rng) for _ in range(3)]
    spec = learn_move("Stretch", "hold", demos, lying)
    move = make_move_class(spec)()
    assert not spec["full_body"]
    assert all(move.phase_from_features(f, v) == "ok" for d in demos for f, v in d[5:])
    assert all(move.phase_from_features(f, v) is None for f, v in lying)
    # still recognised after getting up: hips and legs now visible must not hurt
    assert move.check(noisy(P.arms_up())).phase == "ok"


def test_upper_body_reps_with_arms_leaving_the_frame():
    """Reps where the arms are out of view in the start position (only head + shoulders visible)."""
    rng = np.random.default_rng(5)
    down = lambda n: _noisy_frames((P.HEAD, P.SHOULDERS), n, rng)
    up = lambda n: _noisy_frames((P.HEAD, P.SHOULDERS, P.ARMS_UP), n, rng)
    demo = []
    for _ in range(4):
        demo += down(8) + up(8)
    demo += down(8)
    spec = learn_move("Arms in", "reps", [demo, demo], down(30))
    assert spec["demo_reps_counted"] >= 6
    r = RepRunner(make_move_class(spec)(), None)
    t = 0.0
    for parts in [(P.HEAD, P.SHOULDERS)] * 4 + [(P.HEAD, P.SHOULDERS, P.ARMS_UP)] * 4 + [(P.HEAD, P.SHOULDERS)] * 4:
        r.update(P.pose(*parts), t)
        t += 0.1
    assert r.count == 1
