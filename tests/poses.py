"""Synthetic poses for the unit tests (image coords, y down, shoulder width = 100 px)."""

from src.geometry import Pose

HEAD = {"nose": (300, 100), "l_eye": (310, 92), "r_eye": (290, 92), "l_ear": (322, 98), "r_ear": (278, 98)}
SHOULDERS = {"l_shoulder": (350, 180), "r_shoulder": (250, 180)}
HIPS = {"l_hip": (335, 360), "r_hip": (265, 360)}
LEGS_STANDING = {"l_knee": (335, 480), "r_knee": (265, 480), "l_ankle": (335, 600), "r_ankle": (265, 600)}
ARMS_DOWN = {"l_elbow": (360, 260), "r_elbow": (240, 260), "l_wrist": (365, 340), "r_wrist": (235, 340)}
ARMS_UP = {"l_elbow": (360, 110), "r_elbow": (240, 110), "l_wrist": (365, 40), "r_wrist": (235, 40)}
T_ARMS = {"l_elbow": (440, 180), "r_elbow": (160, 180), "l_wrist": (530, 182), "r_wrist": (70, 178)}
HANDS_ON_HEAD = {"l_elbow": (420, 120), "r_elbow": (180, 120), "l_wrist": (330, 60), "r_wrist": (270, 60)}
ONE_ARM_UP = {"l_elbow": (360, 110), "l_wrist": (365, 40), "r_elbow": (240, 260), "r_wrist": (235, 340)}


def pose(*parts, **kw) -> Pose:
    pts = {}
    for p in parts:
        pts.update(p)
    return Pose.from_points(pts, **kw)


def standing():
    return pose(HEAD, SHOULDERS, HIPS, LEGS_STANDING, ARMS_DOWN)


def arms_up():
    return pose(HEAD, SHOULDERS, HIPS, LEGS_STANDING, ARMS_UP)


def t_pose():
    return pose(HEAD, SHOULDERS, HIPS, LEGS_STANDING, T_ARMS)


def hands_on_head():
    return pose(HEAD, SHOULDERS, HIPS, LEGS_STANDING, HANDS_ON_HEAD)


def squat_down():
    hips = {"l_hip": (335, 470), "r_hip": (265, 470)}
    knees = {"l_knee": (395, 500), "r_knee": (205, 500), "l_ankle": (345, 610), "r_ankle": (255, 610)}
    shift = {k: (x, y + 110) for k, (x, y) in {**HEAD, **SHOULDERS, **ARMS_DOWN}.items()}
    return pose(shift, hips, knees)


def side_lean(dx=90):
    """Upper body shifted sideways relative to the hips (torso lean of ~arctan(dx/180))."""
    upper = {k: (x + dx, y) for k, (x, y) in {**HEAD, **SHOULDERS, **ARMS_DOWN}.items()}
    return pose(upper, HIPS, LEGS_STANDING)


def jack_open():
    feet = {"l_knee": (370, 480), "r_knee": (230, 480), "l_ankle": (410, 600), "r_ankle": (190, 600)}
    return pose(HEAD, SHOULDERS, HIPS, feet, ARMS_UP)
