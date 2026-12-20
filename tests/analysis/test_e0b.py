import math

import numpy as np
import pytest

from gt.analysis import e0b
from gt.analysis.estimators import ABCReg, contraction, verdict, widen
from gt.lab.builder import object_inertial


@pytest.mark.parametrize("shape", e0b.SHAPES)
def test_theta_maps_into_the_world_and_com_is_feasible(shape):
    for seed in range(20):
        rng = np.random.default_rng(seed)
        th = e0b.sample_theta(shape, "G", rng)
        w = e0b.single_object_world(shape, th, rng, seed)
        o = w.object("obj0")
        assert math.isclose(o.mass_kg, math.exp(th["log_m"]))
        assert math.isclose(o.mu_slide, math.exp(th["log_mu_s"]))
        assert math.isclose(o.contact.timeconst_s, math.exp(th["log_tau"]))
        assert math.isclose(w.env.table_mu_scale, math.exp(th["log_mu_T"]))
        assert math.isclose(w.env.gravity_scale, math.exp(th["log_g"]))
        object_inertial(o)  # raises if the CoM needs a weight outside the object


def test_variables_per_shape_and_condition():
    names = lambda s, c: [v.name for v in e0b.variables(s, c)]  # noqa: E731
    assert "log_mu_r" not in names("box", "K") and "log_mu_r" in names("cylinder", "K")
    assert "c_ecc" in names("sphere", "K") and "c_x" not in names("sphere", "K")
    assert "log_g" in names("box", "G") and "log_g" not in names("box", "K")


def _noise_free(shape, prim, seed=3):
    rng = np.random.default_rng(seed)
    th = e0b.sample_theta(shape, "K", rng)
    w = e0b.single_object_world(shape, th, rng, seed)
    p = dict(e0b.PRIM_PARAMS[prim], obj="obj0")
    if prim in ("push", "strike"):
        p["direction_rad"] = 0.0
    tr = e0b.rollout(w, prim, p)
    ph = e0b.phases(tr, prim, p)
    ob = e0b.observe(tr, "none", rng)
    o = w.object("obj0")
    half_h = o.size_m[2] if shape == "box" else (o.size_m[1] if shape == "cylinder" else o.size_m[0])
    return th, tr, ph, e0b.features(prim, ob, ph, 0.0, half_h=half_h)


@pytest.mark.parametrize("prim", e0b.PRIMS)
def test_phases_are_found_from_commands_and_events(prim):
    _, tr, ph, _ = _noise_free("box", prim)
    assert not tr.aborted
    need = {"push": ("a0", "a1"), "strike": ("a0", "a1", "b1"), "lift": ("on", "up1", "hold1"),
            "drop": ("on", "off"), "press": ("a0", "a1", "hold1")}[prim]  # fmt: skip
    assert all(k in ph for k in need), ph


def test_noise_free_features_match_mechanics():
    th, _, ph, (V, F) = _noise_free("box", "lift")
    m = math.exp(th["log_m"])
    assert abs(F[2] - (-m * 9.81)) < 0.03 * m * 9.81 + 0.05  # held weight (baseline-subtracted)
    assert abs(V[0] - 0.05) < 0.003  # object raised by the lift height
    _, _, _, (V, F) = _noise_free("box", "drop")
    assert abs(V[0] - 0.08) < 0.003  # height at release above the final rest height
    _, _, ph, (V, F) = _noise_free("box", "press")
    assert F[3] > 8.0  # hold force near the 10 N set point
    _, _, ph, (V, F) = _noise_free("box", "push")
    assert 0.0 < V[0] <= 0.06  # pushed forward, not further than the stroke
    _, _, ph, (V, F) = _noise_free("box", "strike")
    assert F[0] < -0.01  # the object pushes back on the probe during the stroke


def test_features_are_finite_at_every_noise_level():
    s = e0b.simulate_single("cylinder", "G", 11)
    for prim, r in s["prims"].items():
        for lev, d in r["levels"].items():
            assert np.all(np.isfinite(d["V"])) and np.all(np.isfinite(d["F"])), (prim, lev)
            assert len(d["F"]) > len(d["V"])
        assert np.all(np.isfinite(r["raw"]["F"]))


def test_relation_scene_labels_build_the_relations():
    seen = set()
    for seed in range(12):
        w, z, _ = e0b.relation_world(np.random.default_rng(seed), seed)
        kinds = {r.kind for r in w.relations}
        assert ("attached" in kinds) == bool(z["z_att"]) and ("pinned" in kinds) == bool(z["z_pin"])
        seen.add((z["z_att"], z["z_pin"]))
    assert len(seen) == 4


def test_combine_rule_d139():
    assert e0b.combine("identifiable", True, "identifiable", True) == ("identifiable", "")
    assert e0b.combine("identifiable", True, "identifiable", False) == ("inconclusive", "calibration")
    assert e0b.combine("identifiable", True, "partial", True) == ("inconclusive", "disagreement")
    assert e0b.combine("inconclusive", True, "partial", True) == ("inconclusive", "straddle")


def test_theory_table_transcribed():
    assert e0b.THEORY[("lift", "F")]["m"] == "identifiable"
    assert e0b.THEORY[("push", "F")]["mu_s"] == "joint only"
    assert e0b.THEORY[("drop", "V")]["attached"] is None
    assert e0b.THEORY[("strike", "V")]["e"] == "partial"


def test_sentinel_known_contraction():
    """The positive sentinel's exact contraction under a N(0,1) prior and N(0, 0.3²) observation."""
    rng = np.random.default_rng(0)
    n = 6000
    s = rng.normal(size=(n, 1))
    y = np.c_[s[:, 0] + e0b.SENTINEL_SIGMA * rng.normal(size=n), rng.normal(size=(n, 5))]
    post = ABCReg(k="cv").fit(y[:5000], s[:5000]).posterior(y[5000:], s[5000:])
    c = widen(contraction(post, np.ones(1))[0])
    assert abs(c[0] - e0b.SENTINEL_C_TRUE) < 0.05
    assert verdict(c, True, None, 0, None) == "identifiable"


def test_body_frame_lift_tilt_is_yaw_invariant():
    """F-22 fix: the body-frame hold tilt reads the CoM offset the same way at every initial yaw (noise-free)."""
    import dataclasses
    import math

    base = {v.name: 0.5 * (v.lo + v.hi) for v in e0b.variables("box", "K") if v.kind == "uniform"}
    base["log_mu_s"] = math.log(0.5)
    out = []
    for yaw in (-2.0, 0.0, 1.3):
        th = dict(base, c_x=0.0, c_y=0.4, c_z=0.0)
        rng = np.random.default_rng(1)
        w = e0b.single_object_world("box", th, rng, 1)
        o = w.object("obj0")
        w2 = dataclasses.replace(w, objects=(dataclasses.replace(o, yaw_rad=yaw, pos_m=(0.0, 0.0, o.pos_m[2])),))
        pr = dict(e0b.PRIM_PARAMS["lift"], obj="obj0")
        tr = e0b.rollout(w2, "lift", pr)
        ob = e0b.observe(tr, "none", rng)
        V, _ = e0b.features("lift", ob, e0b.phases(tr, "lift", pr), 0.0, half_h=o.size_m[2], body_frame=True)
        out.append(V[-2:])
        assert abs(math.atan2(V[-3], V[-4]) - yaw) < 1e-3  # (cos ψ, sin ψ) recovers the yaw
    out = np.array(out)
    assert np.all(np.abs(out[:, 0]) > 0.02) and np.ptp(out[:, 0]) < 1e-3 and np.all(np.abs(out[:, 1]) < 1e-3)


def test_body_frame_off_reproduces_v1():
    """The flag only appends features: the v1 summary is an exact sub-vector (same seed, same simulation)."""
    a = e0b.simulate_single("box", "K", 123, ("expected",), raw=False)
    b = e0b.simulate_single("box", "K", 123, ("expected",), raw=False, body_frame=True)
    k = 3 + 1  # context: 3 box sizes + abort flag, at the end of each vector
    for prim in e0b.PRIMS:
        va, vb = a["prims"][prim]["levels"]["expected"]["V"], b["prims"][prim]["levels"]["expected"]["V"]
        extra = len(vb) - len(va)
        assert extra in (2, 4)
        np.testing.assert_array_equal(va[:-k], vb[: len(va) - k])
        np.testing.assert_array_equal(va[-k:], vb[-k:])
