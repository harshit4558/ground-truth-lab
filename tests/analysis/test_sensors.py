"""Sensor suites (E0s): noise sizes, shared draws, and that only the robot's belief is shifted."""

import dataclasses

import numpy as np

from gt.analysis import e0b, newprobes, sensors


def _rec(steps=200):
    rng = np.random.default_rng(1)
    r = newprobes.Rec(e0b.single_object_world("sphere", e0b.sample_theta("sphere", "G", rng), rng, 1))
    r.run(newprobes.P.wait(r.s, steps * 0.01))
    return r


def test_noise_has_the_stated_size_and_is_shared():
    r = _rec(2000)
    quiet = dataclasses.replace(sensors.KNOWN, force=(0, 0), torque=(0, 0), bias=0, drift=0, pos=0, rot=0)
    o0 = sensors.observe(r, quiet, 3)
    for s in (sensors.PRECISE, sensors.ROUGH):
        s = dataclasses.replace(s, bias=0, drift=0, scale=0)
        o = sensors.observe(r, s, 3)
        assert np.allclose((o["f"] - o0["f"]).std(0), [s.force[0], s.force[0], s.force[1]], rtol=0.06)
        assert np.allclose((o["q"] - o0["q"]).std(0), [s.torque[0], s.torque[0], s.torque[1]], rtol=0.06)
        assert np.allclose((o["pp"] - o0["pp"]).std(0), s.probe, rtol=0.06)
        assert np.allclose((o["pos"] - o0["pos"]).std(0), s.pos, rtol=0.2)
    a, b = (sensors.observe(r, s, 3)["pos"] for s in (sensors.PRECISE, sensors.ROUGH))
    assert np.array_equal(a, b)  # same draws, same pose noise


def test_aiming_error_does_not_reach_the_record():
    r = _rec(1)
    true = r.true_pose(r.name)[0]
    sensors._aim(r, np.random.default_rng(0), 0.001)
    assert 1e-4 < np.linalg.norm(r.s.object_pose(r.name)[0] - true) < 0.02
    r.run(newprobes.P.wait(r.s, 0.05))
    assert np.allclose(r.pos[-1], r.true_pose(r.name)[0], atol=1e-6)
    size = r.s.model.geom_size[r.s.obj_geom[r.name]][0]
    assert np.isclose(newprobes.seen_radius(r.s, r.name), size + 0.001)


def test_suites_differ_only_where_they_should():
    d = sensors.simulate("sphere", 7)
    seen = d["seen"]
    assert np.array_equal(seen["known"]["ctx"], d["true_ctx"]) and seen["no size"]["ctx"] != d["true_ctx"]
    for p in sensors.PROBES:
        assert np.array_equal(seen["known"]["x"][p], seen["no puck"]["x"][p], equal_nan=True)
    assert seen["known"]["x"]["roll"] != seen["no size"]["x"]["roll"]
    assert seen["known"]["x"]["vib"] != seen["no probe"]["x"]["vib"]
    assert seen["known"]["x"]["drag"] != seen["no scale"]["x"]["drag"]
