import math

import numpy as np

from gt.analysis.noise import LEVELS, NoiseModel, jitter_world, resample, rotvec_to_quat
from gt.lab.generator import sample_world
from gt.lab.sim import LabSim


def _angle_between(q1, q2):
    d = np.abs(np.sum(q1 * q2, axis=-1)).clip(0, 1)
    return 2 * np.arccos(d)


def test_pose_noise_statistics_match_level():
    for name, lvl in LEVELS.items():
        ep = NoiseModel(name, seed=1).episode()
        n = 20000
        pos = np.tile([0.1, -0.2, 0.03], (n, 1))
        quat = np.tile(rotvec_to_quat(np.array([0.0, 0.0, 0.7])), (n, 1))
        npos, nq = ep.pose(pos, quat)
        assert np.allclose((npos - pos).std(axis=0), lvl.pos_m, rtol=0.03)
        # angle of an isotropic 3-D Gaussian rotation vector: RMS = sqrt(3)·σ
        ang = _angle_between(quat, nq)
        assert math.isclose(np.sqrt(np.mean(ang**2)), math.sqrt(3) * lvl.rot_rad, rel_tol=0.03)
        assert np.allclose(np.linalg.norm(nq, axis=1), 1.0)


def test_force_noise_has_white_noise_bias_and_drift():
    lvl = LEVELS["expected"]
    ep = NoiseModel(lvl, seed=3).episode()
    t = np.arange(0, 20, 0.01)
    f = np.zeros((len(t), 3))
    nf = ep.force(t, f)
    resid = nf - (ep.force_bias + ep.force_drift * t[:, None])
    assert np.allclose(resid.std(axis=0), lvl.force_n, rtol=0.05)
    slope = np.polyfit(t, nf[:, 2], 1)[0]
    assert abs(slope - ep.force_drift[2]) < 0.01
    # bias and drift differ between episodes but are constant within one
    ep2 = NoiseModel(lvl, seed=3).episode()
    assert np.array_equal(ep.force_bias, ep2.force_bias)  # same seed -> same draw


def test_noise_is_seed_deterministic():
    a = NoiseModel("expected", 7).episode().pose(np.zeros(3), np.array([1.0, 0, 0, 0]))
    b = NoiseModel("expected", 7).episode().pose(np.zeros(3), np.array([1.0, 0, 0, 0]))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_resample_takes_latest_sample():
    t = np.arange(0, 1.0001, 0.002)
    ts, xs = resample(t, t, 10.0)
    assert len(ts) == 11 and np.allclose(xs, ts, atol=1e-9)


def test_jitter_bounds_and_linked_groups_stay_consistent():
    rng = np.random.default_rng(0)
    for seed in range(60):
        w = sample_world(seed)
        j = jitter_world(w, rng)
        for o0, o1 in zip(w.objects, j.objects, strict=True):
            assert abs(o1.yaw_rad - o0.yaw_rad) <= math.radians(1.0) + 1e-12
            # group rotation about a centroid can add a little translation
            assert np.hypot(o1.pos_m[0] - o0.pos_m[0], o1.pos_m[1] - o0.pos_m[1]) < 0.006
            assert o1.pos_m[2] == o0.pos_m[2]
        for r in w.relations:
            if r.b is not None:  # linked objects keep their relative distance
                d0 = np.subtract(w.object(r.a).pos_m, w.object(r.b).pos_m)
                d1 = np.subtract(j.object(r.a).pos_m, j.object(r.b).pos_m)
                assert math.isclose(np.linalg.norm(d0), np.linalg.norm(d1), abs_tol=1e-9)


def test_jittered_worlds_still_rest():
    rng = np.random.default_rng(1)
    for seed in range(20):
        w = jitter_world(sample_world(seed), rng)
        sim = LabSim(w)
        p0 = {o.name: sim.object_pose(o.name)[0] for o in w.objects}
        sim.step(1000)
        for o in w.objects:
            assert np.linalg.norm(sim.object_pose(o.name)[0][:2] - p0[o.name][:2]) < 0.006
