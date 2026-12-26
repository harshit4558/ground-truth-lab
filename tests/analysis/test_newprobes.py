import dataclasses
import math

import mujoco
import numpy as np
import pytest

from gt.analysis import e0b
from gt.analysis import newprobes as N
from gt.lab import primitives as P


def _world(**th):
    base = {"log_mu_T": 0.0, "log_g": 0.0}
    return N.ref_world({**base, **th}, np.random.default_rng(0))


def _sampled(shape, seed):
    rng = np.random.default_rng(seed)
    th = e0b.sample_theta(shape, "G", rng)
    return th, N.Rec(e0b.single_object_world(shape, th, rng, seed))


def test_wrist_torque_is_the_physical_torque():
    """Held still, level and tilted: sensor torque = lever × weight, in newton metres and in the world frame."""
    _, r = _sampled("box", 1)
    s = r.s
    N._grip(r)
    r.run(P.move_to(s, s.probe_target() + np.array([0, 0, 0.08]), 0.1))
    for turn in (0.0, 1.0):
        r.run(N._rotate(s, (0, 1, 0), turn, 0.5))
        r.run(P.wait(s, 1.0))
        assert np.array_equal(r.wrench()[:3], s.probe_force())
        ob = s.model.geom_bodyid[s.obj_geom[r.name]]
        lever = s.data.xipos[ob] - s.data.xpos[r.probe_body]
        want = np.cross(lever, s.model.body_mass[ob] * s.model.opt.gravity)
        assert np.allclose(r.wrench()[3:], want, atol=2e-4) and np.abs(want).max() > 5e-3


@pytest.mark.parametrize("shape", ["box", "sphere"])
def test_drag_reads_friction_on_sampled_objects(shape):
    err = []
    for seed in range(8):
        th, r = _sampled(shape, seed)
        N.act(r, "drag", shape)
        w = np.exp(th["log_m"] + th["log_g"]) * N.G0
        f = N._m({"t": np.array(r.t), "f": np.array(r.f)}, r.marks["slide1"], "f", (0.4, 1.0))[1].mean(0)
        err.append(np.log(-f[0] / (f[2] + w)) - th["log_mu_s"] - th["log_mu_T"])
    assert np.median(np.abs(err)) < 0.03


def test_a_failed_second_tap_keeps_the_first(monkeypatch):
    real = N._tap

    def tap(s, name, ax, sign, v):
        if v == N.ROLL_V[1]:
            raise P.SafetyViolation("forced")
        yield from real(s, name, ax, sign, v)

    monkeypatch.setattr(N, "_tap", tap)
    _, r = _sampled("sphere", 5)
    N.act(r, "roll", "sphere")
    x, _ = N.feats(r.observe(np.random.default_rng(0)), r.marks, "roll", "sphere", (0.03,))
    assert len(r.missing) == 1 and np.isfinite(x[:19]).all() and np.isnan(x[19:27]).all() and np.isnan(x[31:35]).all()


@pytest.mark.parametrize("mu_t,g", [(0.1, -0.15), (-0.15, 0.1)])
def test_reference_puck_reads_table_friction_and_gravity(mu_t, g):
    """Noise-free: F_t / (F_n + weight) = μ_ref·μ_T, and weight / m_ref = g."""
    r = N.Rec(_world(log_mu_T=mu_t, log_g=g))
    N.act(r, "drag", "box")
    o = {"t": np.array(r.t), "f": np.array(r.f)}
    f = N._m(o, r.marks["slide1"], "f", (0.4, 1.0))[1].mean(0)
    w = N.REF_MASS * N.G0 * np.exp(g)
    assert np.log(-f[0] / (f[2] + w) / N.REF_MU) == pytest.approx(mu_t, abs=0.02)


def test_mu_s_and_mu_T_are_degenerate_without_a_reference():
    """Same product μ_s·μ_T: every object probe gives the identical noise-free record (structural)."""
    rng = np.random.default_rng(3)
    th = e0b.sample_theta("box", "G", rng)
    w = e0b.single_object_world("box", th, rng, 0)
    o = dataclasses.replace(w.objects[0], mu_slide=0.5)
    a = dataclasses.replace(w, objects=(o,), env=dataclasses.replace(w.env, table_mu_scale=1.0))
    b = dataclasses.replace(a, objects=(dataclasses.replace(o, mu_slide=0.5 / 1.25),),
                            env=dataclasses.replace(w.env, table_mu_scale=1.25))  # fmt: skip
    ra, rb = N.Rec(a), N.Rec(b)
    N.act(ra, "drag", "box")
    N.act(rb, "drag", "box")
    assert math.isclose(0.5, (0.5 / 1.25) * 1.25)
    assert np.allclose(np.array(ra.f), np.array(rb.f), atol=1e-6)


def test_unstable_physics_is_an_error_even_when_the_action_aborts(monkeypatch):
    def act(r, *_):
        r.s.data.warning[mujoco.mjtWarning.mjWARN_BADQVEL].number = 1
        raise N.Abort("force")

    monkeypatch.setattr(N, "act", act)
    with pytest.raises(RuntimeError, match="MuJoCo warning"):
        N.simulate("sphere", 5)


def test_sample_is_reproducible_and_finite():
    a, b = N.simulate("sphere", 5), N.simulate("sphere", 5)
    for p in a["x"]:
        assert np.array_equal(a["x"][p], b["x"][p], equal_nan=True)
        assert a["abort"][p] or (np.isfinite(a["x"][p]).all() and np.isfinite(a["tq"][p]).all())
    sweep = a["tq_sweep"]["inspect"]
    assert np.array_equal(sweep[N.LEVER_M], a["tq"]["inspect"], equal_nan=True)
    assert not np.array_equal(sweep[0.025], sweep[0.2])
