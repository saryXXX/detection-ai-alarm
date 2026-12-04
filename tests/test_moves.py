import pytest

from src.geometry import Pose, angle_deg
from src.moves import (ArmsUp, HandsOnHead, JumpingJack, OverheadPress, SideBend, Squat, TPose,
                       build_move, MOVE_LIBRARY)
from tests import poses as P


def test_angle_right_angle():
    assert angle_deg((1, 0), (0, 0), (0, 1)) == pytest.approx(90.0)
    assert angle_deg((1, 0), (0, 0), (-1, 0)) == pytest.approx(180.0)


def test_shoulder_width_and_mirror():
    p = P.standing()
    assert p.shoulder_width == pytest.approx(100)
    m = p.mirrored(640)
    assert m.xy("l_shoulder")[0] == pytest.approx(639 - 350)
    assert m.shoulder_width == pytest.approx(100)


def test_no_person():
    c = ArmsUp().check(None)
    assert not c.visible and c.phase is None and "camera" in c.hint.lower()


@pytest.mark.parametrize("move,good,bad", [
    (ArmsUp(), P.arms_up, P.standing),
    (TPose(), P.t_pose, P.arms_up),
    (HandsOnHead(), P.hands_on_head, P.t_pose),
])
def test_hold_moves(move, good, bad):
    assert move.check(good()).phase == "ok"
    assert move.check(bad()).phase is None


def test_hold_moves_are_mirror_invariant():
    for move, good in ((ArmsUp(), P.arms_up), (TPose(), P.t_pose), (HandsOnHead(), P.hands_on_head)):
        assert move.check(good().mirrored(640)).phase == "ok"


def test_arms_up_hint_names_low_arm():
    c = ArmsUp().check(P.pose(P.HEAD, P.SHOULDERS, P.ONE_ARM_UP))
    assert c.phase is None and "right" in c.hint


def test_t_pose_rejects_bent_arms():
    bent = P.pose(P.HEAD, P.SHOULDERS, {"l_elbow": (440, 180), "r_elbow": (160, 180),
                                         "l_wrist": (440, 100), "r_wrist": (160, 100)})
    assert TPose().check(bent).phase is None


def test_overhead_press_phases():
    m = OverheadPress()
    assert m.check(P.arms_up()).phase == "up"
    assert m.check(P.standing()).phase == "down"


def test_squat_phases_and_visibility():
    m = Squat()
    assert m.check(P.standing()).phase == "up"
    assert m.check(P.squat_down()).phase == "down"
    upper_only = P.pose(P.HEAD, P.SHOULDERS, P.HIPS, P.ARMS_DOWN)
    c = m.check(upper_only)
    assert not c.visible and "knees" in c.hint


def test_side_bend_both_directions():
    m = SideBend()
    assert m.check(P.standing()).phase == "center"
    assert m.check(P.side_lean(90)).phase == "side"
    assert m.check(P.side_lean(-90)).phase == "side"


def test_jumping_jack_phases():
    m = JumpingJack()
    assert m.check(P.jack_open()).phase == "open"
    assert m.check(P.standing()).phase == "closed"


def test_low_confidence_keypoints_are_missing():
    p = P.arms_up()
    p.kps[:, 2] = 0.3  # below the 0.5 visibility threshold
    assert not ArmsUp().check(p).visible


def test_overrides_change_thresholds():
    strict = build_move("squat", {"squat": {"down_knee_angle": 60}})
    assert strict.check(P.squat_down()).phase is None


def test_library_metadata():
    for key, cls in MOVE_LIBRARY.items():
        assert cls.key == key and cls.name and cls.instruction
        if cls.kind == "reps":
            assert len(cls.sequence) >= 2 and set(cls.phase_hints) >= set(cls.sequence)


def test_squat_works_without_ankles():
    m = Squat()
    no_feet = lambda p: P.pose({k: tuple(p.xy(k)) for k in
                                ("nose", "l_shoulder", "r_shoulder", "l_hip", "r_hip", "l_knee", "r_knee")})
    assert m.check(no_feet(P.standing())).phase == "up"
    assert m.check(no_feet(P.squat_down())).phase == "down"


def test_hold_hysteresis_strict_to_enter_loose_to_stay():
    # wrists only 0.15 sw above the nose: not enough to START arms-up, enough to KEEP it
    borderline = P.pose(P.HEAD, P.SHOULDERS, {"l_elbow": (360, 120), "r_elbow": (240, 120),
                                              "l_wrist": (365, 85), "r_wrist": (235, 85)})
    m = ArmsUp()
    assert m.check(borderline).phase is None
    assert m.check(borderline, holding=True).phase == "ok"
    assert m.check(P.standing(), holding=True).phase is None


def test_relaxed_overrides_from_config():
    m = build_move("arms_up", {"arms_up": {"relaxed": {"wrist_above_nose_sw": 0.5}}})
    assert m.relaxed_p["wrist_above_nose_sw"] == 0.5
