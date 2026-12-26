"""Stage 3 sensors: unchanged physics, touch and accelerometer read known values, camera quality stays separate."""

import math

import numpy as np

from gt.analysis import e0b, newprobes, sensors_all
from gt.lab import primitives as P


def _world(shape="box", seed=1):
    rng = np.random.default_rng(seed)
    return e0b.single_object_world(shape, e0b.sample_theta(shape, "G", rng), rng, seed)


def test_recorder_leaves_the_physics_alone_and_keeps_commands():
    w, rs = _world(), []
    for cls in (newprobes.Rec, sensors_all.RichRec):
        r = cls(w)
        r.run(P.push(r.s, r.name, 0.0))
        rs.append(r)
    assert np.array_equal(rs[0].f, rs[1].f) and np.array_equal(rs[0].pos, rs[1].pos)
    assert len(rs[1].cmd) == rs[1].n + 1 and len(rs[1].touch) == len(rs[1].vel) == rs[1].n


def test_touch_equals_the_wrist_force_when_nothing_moves():
    r = sensors_all.RichRec(_world())
    r.run(P._approach(r.s, r.s.object_pose(r.name)[0][:2], P._obj_top_z(r.s, r.name) + P.PROBE_RADIUS_M + 0.01))
    r.run(newprobes._press_to(r.s, 6.0))
    r.run(P.wait(r.s, 0.5), "rest")
    o = r.fast(0)
    f = o["touch"][-50:].mean(0)
    assert abs(f[2] / np.mean(r.f[-10:], 0)[2] - 1) < 0.15, (f, r.f[-1])  # 3 SD of the 5% calibration error


def test_accelerometer_sees_the_vibration():
    r = sensors_all.RichRec(_world())
    newprobes.act(r, "vib", "box")
    a = r.fast(0)["acc"][: len(r.t) * r.dec].reshape(-1, r.dec, 3).mean(1)
    o = {"t": np.array(r.t), "acc10": a, "pp": np.array(r.pp)}
    hz, mark = newprobes.VIB_HZ[1], r.marks["vib1"]
    amp = [np.hypot(*newprobes._sine(*(lambda t, x: (t, x[:, 2]))(*newprobes._m(o, mark, k, (0.25, 1))), hz))
           for k in ("acc10", "pp")]  # fmt: skip
    assert abs(amp[0] / (amp[1] * (2 * math.pi * hz) ** 2) - 1) < 0.08


def test_camera_quality_reaches_only_camera_features():
    """A noisier camera changes the camera features only."""
    s = sensors_all.SUITES
    pair = {"typical": s["typical"], "poor camera": s["poor camera"]}
    d = sensors_all.simulate("box", 11, pair)
    for p in e0b.PRIMS:
        o = d["orig"][p]
        assert o["V"]["typical"] != o["V"]["poor camera"]
        assert all(np.isfinite(o["F"]["typical"]))
        if p not in ("lift", "press"):  # these two report heights relative to the seen object top
            assert np.allclose(o["F"]["typical"], o["F"]["poor camera"])
    assert d["vib_acc"]["typical"] == d["vib_acc"]["poor camera"]
