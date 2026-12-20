import numpy as np

from gt.analysis.noise import TIMING, delay_quat, delay_series, rotvec_to_quat


def test_zero_delay_is_identity():
    t = np.arange(0, 1.0, 0.01)
    x = np.c_[np.sin(t), np.cos(3 * t), t**2]
    assert np.array_equal(delay_series(t, x, 0.0), x)
    q = rotvec_to_quat(np.c_[0 * t, 0 * t, t])
    assert np.array_equal(delay_quat(t, q, 0.0), q)


def test_delay_shifts_a_ramp_and_holds_the_start():
    t = np.arange(0, 1.0, 0.01)
    x = np.where(t < 0.5, 0.0, t - 0.5)[:, None]
    y = delay_series(t, x, 0.035)
    later = t >= 0.6
    np.testing.assert_allclose(y[later, 0], t[later] - 0.535, atol=1e-12)  # exact for a linear ramp
    assert np.all(y[t < 0.535, 0] == 0.0)  # before the delayed start: the resting value
    np.testing.assert_allclose(delay_series(t, np.full((len(t), 1), 2.0), 0.2), 2.0)  # constant stays constant


def test_delay_keeps_multi_object_shape():
    t = np.arange(0, 0.5, 0.01)
    x = np.random.default_rng(0).normal(size=(len(t), 2, 3))
    y = delay_series(t, x, 0.02)
    assert y.shape == x.shape
    np.testing.assert_allclose(y[5:], x[3:-2], atol=1e-12)  # an exact two-sample shift


def test_delay_quat_rotation_and_sign():
    t = np.arange(0, 1.0, 0.01)
    yaw = 2.0 * t  # rad
    q = rotvec_to_quat(np.c_[0 * t, 0 * t, yaw])
    q[1::2] *= -1  # random-looking signs: q and −q are the same rotation
    y = delay_quat(t, q, 0.1)
    assert np.allclose(np.linalg.norm(y, axis=-1), 1.0) and np.all(y[:, 0] >= 0)
    want = rotvec_to_quat(np.c_[0 * t, 0 * t, np.clip(yaw - 0.2, 0, None)])
    k = t >= 0.1
    np.testing.assert_allclose(np.abs(np.sum(y[k] * want[k], axis=-1)), 1.0, atol=1e-6)


def test_timing_ranges_are_ordered():
    assert TIMING["T1"]["force_s"] < TIMING["T2"]["force_s"] and TIMING["T1"]["pose_s"] < TIMING["T2"]["pose_s"]
