import sys
from pathlib import Path

import numpy as np
import pytest

from gt.analysis import fullcond as F
from gt.analysis import validation_full as VF
from gt.analysis.estimators import IDENT, INCONCL, PARTIAL

JUDGES = [{"calibrated": True, "c": (0.5, 0.45, 0.6), "joint": None}] * 2
G_PART = (0.5, 0.45, 0.55)


def test_marginal_verdict_makes_no_joint_claim():
    assert F.marginal_verdict((0.8, 0.76, 0.84), JUDGES)[0] == IDENT
    guard = [{**j, "joint": (0.9, 0.8, 0.95)} for j in JUDGES]
    assert F.marginal_verdict(G_PART, guard)[0] == F.marginal_verdict(G_PART, JUDGES)[0] == PARTIAL
    assert F.marginal_verdict(G_PART, [{**j, "calibrated": False} for j in JUDGES])[0] == INCONCL


def test_certificate():
    assert F.certificate((0.8, 0.76, 0.84), None) == "IDENT"
    assert F.certificate(G_PART, (0.8, 0.75, 0.84)) == "JOINT"
    assert F.certificate(G_PART, (0.8, 0.7499, 0.84)) == ""


def test_full_conditional_is_the_variance_of_a_combination():
    """Gaussian: Var(θ_j | y, θ_-j) = 1/P_jj = Var(θ_j − E[θ_j | θ_-j, y] | y), with unit loading on j."""
    B = np.random.default_rng(0).normal(size=(5, 5))
    P = B @ B.T + np.eye(5)
    S = np.linalg.inv(P)
    for j in range(5):
        w = P[j] / P[j, j]
        assert w[j] == pytest.approx(1.0) and w @ S @ w == pytest.approx(1 / P[j, j])


def test_multiway_truth():
    p = VF.MultiWay()
    t = p.truth
    assert np.allclose(t["cond_full"][:3], 0.90) and np.allclose(t["cond_full"][3:6], 0.70)
    assert np.allclose(t["cond_full"][6:11], 0.85)
    assert (t["c"] < 0.6).all()
    assert VF.joint_truth(p) == [True] * 3 + [False] * 3 + [True] * 8
    T, Y = p.simulate(200_000, np.random.default_rng(1))
    # uniform block: exact marginal c against a binned conditional-variance estimate
    q = np.digitize(Y[:, 3], np.quantile(Y[:, 3], np.linspace(0, 1, 401)[1:-1]))
    v = np.mean([T[q == k, 11].var() for k in range(400)])
    assert 1 - v / (1 / 3) == pytest.approx(t["c"][11], abs=0.01)
    # Gaussian blocks: pairwise posterior correlation is far below both earlier cut-offs
    S = np.eye(3) - np.ones((3, 3)) / (3 + p.sigma(p.BLOCKS[0]) ** 2)
    assert abs(S[0, 1] / S[0, 0]) < 0.5


def test_full_conditional_alone_is_none_and_ignores_uninformative_data():
    rng = np.random.default_rng(2)
    T, Y = rng.normal(size=(3000, 3)), rng.normal(size=(3000, 4))
    a = (Y[:2000], T[:2000], Y[2000:], T[2000:])
    assert F.full_conditional(*a, 0, [0], np.ones(3)) is None
    assert F.full_conditional(*a, 0, range(3), np.ones(3))[0] < 0.05  # independent priors: no gain without y


def test_nonlinear_truth():
    p = VF.Nonlinear()
    c, f = p.truth["c"], p.truth["cond_full"]
    assert np.allclose(c[3:], 0, atol=0.01)  # (a, b) → (−a, −b) leaves a·b unchanged, so E[a | y] = 0
    assert f[3] == pytest.approx(0.884, abs=0.01) and 0.45 < f[2] < 0.50 and 0.85 < f[1] < 0.89
    assert (f >= c - 0.01).all()


def test_stability_counts_and_part_e_labels():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import p0_full_cond as C

    hi, lo = [0.8, 0.76, 0.84], [0.5, 0.45, 0.55]
    none = {"pair8": [None], "pair6": [None], "cond8": [None], "cond6": [None]}
    # IDENT, JOINT, none
    runs = [({"g": [hi], **none}, [None]), ({"g": [lo], **none}, [hi]), ({"g": [lo], **none}, [lo])]
    r = C._stability([(("x",), ["log_m"], runs)])
    assert (r["full"]["flips"], r["full"]["label_changes"], r["full"]["certificates"]) == (2, 3, 2)
    assert (r["D-151"]["flips"], r["D-151"]["certificates"]) == (2, 1)
    two = C._stability([(("x",), ["log_m"], [runs[0], runs[1], runs[1]])])["full"]
    assert (two["held"], two["held_same_label"], two["flips"]) == (1.0, 0.0, 0)
    js = [{"calibrated_effective": True, "c": (0.5, 0.45, 0.6), "joint": {"c": (0.9, 0.8, 0.95)}}] * 2
    assert C._hyb({"g": lo, "full": hi}, js)[0] == "joint only"
    assert C._hyb({"g": lo, "full": hi}, js, joint=False)[0] == PARTIAL
    old = {"verdict": INCONCL, "reason": "joint possible"}
    assert C._why_changed(old, {"verdict": PARTIAL, "reason": ""}) == "guard removed"
    assert C._why_changed(old, {"verdict": "joint only", "reason": ""}) == "certificate gained"
