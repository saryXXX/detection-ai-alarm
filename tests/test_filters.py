import numpy as np

from src.filters import OneEuroFilter


def test_one_euro_reduces_jitter_on_still_point():
    rng = np.random.default_rng(0)
    f = OneEuroFilter()
    out = [f(np.array([[100.0, 100.0]]) + rng.normal(0, 3, (1, 2)), i / 30)[0] for i in range(90)]
    assert np.std(np.array(out[30:]), axis=0).max() < 1.5  # raw noise std is 3 px


def test_one_euro_follows_fast_motion_with_little_lag():
    f = OneEuroFilter()
    for i in range(30):  # 600 px/s horizontal motion
        y = f(np.array([[20.0 * i, 0.0]]), i / 30)
    assert abs(y[0, 0] - 20.0 * 29) < 25  # lags by < ~1 frame of motion


def test_invalid_points_restart():
    f = OneEuroFilter()
    f(np.array([[0.0, 0.0]]), 0.0)
    y = f(np.array([[500.0, 500.0]]), 1 / 30, valid=np.array([False]))
    assert np.allclose(y, 500.0)
