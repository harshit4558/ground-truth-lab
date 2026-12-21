"""D-151 joint-only rule: conditional guess and hybrid verdict; P10 known answers."""

import math

import numpy as np

from gt.analysis import joint as J
from gt.analysis import validation_joint as VJ
from gt.analysis.estimators import IDENT, INCONCL, JOINT, NOT_IDENT, PARTIAL

CAL = [{"calibrated": True, "c": (0.05, 0.0, 0.1), "joint": None}]


def test_p10_closed_form():
    t = VJ.JointRegimes().truth
    assert np.allclose(t["cond_c"][[0, 2, 4]], [0.90, 0.90, 0.70], atol=1e-9)
    assert np.allclose(t["loading"][[0, 2]], [0.30, 0.15], atol=1e-9)
    assert t["verdict"][0::2] == [JOINT, JOINT, NOT_IDENT, PARTIAL]
    assert abs(abs(t["corr"][6]) - 0.80) < 1e-3 and abs(t["cond_c"][6] - 0.90) < 1e-9  # B4 at the cluster cut-off
    assert VJ.acceptable(VJ.JointRegimes(), 6) == (JOINT, PARTIAL)
    assert t["verdict_old"][2] == NOT_IDENT and t["verdict_old"][4] == JOINT  # the two rules disagree on B2, B3
    # Monte Carlo check of B1's conditional c: regress a on (y, b) by least squares (the Bayes predictor is linear)
    p = VJ.JointRegimes()
    T, Y = p.simulate(200_000, np.random.default_rng(1))
    X = np.c_[Y[:, 0], T[:, 1]]
    beta = np.linalg.lstsq(X, T[:, 0], rcond=None)[0]
    assert abs(1 - np.mean((T[:, 0] - X @ beta) ** 2) - 0.90) < 0.005


def test_uniform_conditional_matches_closed_form_limit():
    # wide uniform, small noise: c ≈ 1 − σ²/(W²/12)
    c = VJ._cond_uniform(0.0, 3.0, 0.05, n=20000)
    assert abs(c - (1 - 0.05**2 / (9 / 12))) < 0.002


def test_conditional_guess_is_a_lower_bound_on_p10():
    p = VJ.JointRegimes()
    T, Y = p.simulate(6000, np.random.default_rng(7))
    for j in (0, 2, 4):
        c, _ = J.conditional_guess(Y[:5000], T[:5000], Y[5000:], T[5000:], j, [j + 1], p.prior_var, seed=3)
        assert c[0] <= p.truth["cond_c"][j] + 0.03, (j, c)
        assert c[0] >= p.truth["cond_c"][j] - 0.05, (j, c)


def test_hybrid_d151_rule():
    pair = {"members": [0, 1], "c": (0.98, 0.97, 0.99), "w": [0.29, 0.96]}
    assert J.hybrid_verdict_d151((0.3, 0.27, 0.33), pair, (0.9, 0.88, 0.92), CAL)[0] == JOINT  # loading < 0.3 ok
    # combination certified, conditional guess not: inconclusive ("joint possible"), never a marginal verdict
    assert J.hybrid_verdict_d151((0.3, 0.27, 0.33), pair, (0.76, 0.74, 0.78), CAL) == (INCONCL, "joint possible")
    assert J.hybrid_verdict_d151((0.05, 0.0, 0.1), pair, None, CAL) == (INCONCL, "joint possible")
    assert J.hybrid_verdict_d151((0.3, 0.27, 0.33), None, (0.9, 0.88, 0.92), CAL)[0] != JOINT  # no pair
    weak = {**pair, "c": (0.76, 0.74, 0.78)}
    assert J.hybrid_verdict_d151((0.3, 0.27, 0.33), weak, (0.9, 0.88, 0.92), CAL)[0] != JOINT  # pair lower < .75
    assert J.hybrid_verdict_d151((0.9, 0.8, 0.95), None, None, CAL)[0] == IDENT
    # without a joint certificate the rest of D-142 applies unchanged (calibration needed)
    assert J.hybrid_verdict_d151((0.3, 0.27, 0.33), None, None, [{**CAL[0], "calibrated": False}])[0] == INCONCL
    assert J.needs_conditional((0.3, 0.27, 0.33), pair) and not J.needs_conditional((0.9, 0.8, 0.95), pair)


def test_p2_p7_conditional_truths():
    from gt.analysis.validation_problems import AsymmetricProduct, ProductAmbiguity

    p2, p7 = ProductAmbiguity(), AsymmetricProduct()
    assert VJ.verdict_d151(p2) == [JOINT, JOINT]
    ct = VJ.cond_truth(p7)
    assert 0.75 < ct[1][0] < 0.79 and math.isclose(ct[0][0], 0.9946, abs_tol=0.002)
    assert VJ.verdict_d151(p7) == [IDENT, JOINT]


def test_p11_narrow_partner_below_threshold():
    p = VJ.NarrowPartner()
    ct = VJ.cond_truth(p)
    assert p.name == "P11" and 0.68 < ct[1][0] < 0.72 and abs(p.truth["corr"]) > 0.8
    assert VJ.verdict_d151(p) == [IDENT, NOT_IDENT]


def test_conditional_guess_uses_the_formula():
    p = VJ.NarrowPartner()
    T, Y = p.simulate(3000, np.random.default_rng(5))
    _, chosen = J.conditional_guess(
        Y[:2500], T[:2500], Y[2500:], T[2500:], 0, [1], p.prior_var, *p.bounds, seed=1, formulas=p.formulas()
    )
    assert chosen in ("ridge2", "mlp", "formula0")
