"""Round-3 known-answer problems: exact truths agree with independent analytic approximations."""

import functools
import math

import numpy as np

from gt.analysis import validation_problems as V


@functools.cache
def _r3():
    return {p.name: p for p in V.round3_problems()}


def test_p5_truths_match_analytic_approximations():
    p = _r3()["P5"]
    c = p.truth["c"]
    assert abs(c[0] - (1 - 0.07**2 / (4 / 12))) < 0.005  # narrow likelihood: posterior variance ≈ σ²
    assert abs(c[8] - 1 / (1 + 0.35**2)) < 1e-12  # Gaussian-Gaussian, exact
    assert np.all(c[[3, 4, 5, 6, 7, 9, 10, 11]] == 0)
    assert 0.40 < c[1] < 0.60 and c[2] > 0.9


def test_p6_strong_truth_matches_delta_method():
    p = _r3()["P6"]
    W = p.HI - p.LO
    e_inv_m2 = (math.exp(-2 * p.LO) - math.exp(-2 * p.HI)) / (2 * W)  # E[1/m²], log-uniform m
    approx = 1 - (p.SIGMAS[0] / p.G) ** 2 * e_inv_m2 / (W**2 / 12)  # ignores truncation: a lower bound on c
    assert approx - 0.002 < p.truth["c"][0] < approx + 0.02


def test_p7_wide_partner_absorbs_the_product():
    p = _r3()["P7"]
    va = (p.HI[1] - p.LO[1]) ** 2 / 12 + p.SIGMA**2  # Var(a | s) ≈ Var(b) + σ²
    assert abs(p.truth["c"][0] - (1 - va / p.prior_var[0])) < 0.01
    assert p.truth["c"][1] < 0.15 and p.truth["verdict"][1] == V.NOT_IDENT
    assert p.truth["comb_dir"][1] < 0.3  # narrow partner loads < 0.3: the joint rule must not fire


def test_round3_truths_clear_of_thresholds():
    """Every true c is clear of the thresholds, except P8's deliberate near-threshold stress coordinate."""
    for p in _r3().values():
        for name, c in zip(p.var_names, np.atleast_1d(p.truth["c"]), strict=True):
            if p.name == "P8" and name.startswith("r (stress"):
                assert 0.62 < c < 0.72
                continue
            assert abs(c - 0.25) > 0.15 and abs(c - 0.75) > 0.12, (p.name, name, c)


def test_p8_truths_match_independent_approximations():
    p = _r3()["P8"]
    c = p.truth["c"]
    # log m: delta method with E[1/(κ m)²] for log-uniform m and uniform κ (ignores truncation and abort info)
    W = p.HI[0] - p.LO[0]
    e_inv_m2 = (math.exp(-2 * p.LO[0]) - math.exp(-2 * p.HI[0])) / (2 * W)
    e_inv_k2 = (1 / 0.6 - 1 / 1.4) / 0.8
    approx = 1 - (p.S_F / p.G) ** 2 * e_inv_m2 * e_inv_k2 / p.prior_var[0]
    # the delta method overstates the variance of light objects (σ_log m ≈ 0.85 at m = .06, κ = .6, wider than
    # the prior allows), so it is a lower bound on c; truncation recovers about 0.02
    assert approx - 0.002 < c[0] < approx + 0.03
    # log μ_s: Var(log μ_s | data) ≈ Var(log μ_T) + σ² + the leftover log-m variance (the P7 mechanism plus m)
    v1 = p.prior_var[2] + p.S_LOG**2 + (1 - c[0]) * p.prior_var[0]
    assert abs(c[1] - (1 - v1 / p.prior_var[1])) < 0.03
    assert c[2] < 0.15 and p.truth["verdict"][2] == V.NOT_IDENT
    # masked partial: no information when aborted (~30%), so c is clearly below an unmasked fit
    assert 0.25 < p.truth["abort_rate"] < 0.35 and 0.4 < c[3] < 0.6
    assert np.all(c[5:] == 0)


def test_p9_mixing_preserves_the_exact_posterior():
    p = _r3()["P9"]
    assert np.linalg.cond(p.Q) < 10
    assert 0.45 < p.truth["c"][0] < 0.65 and p.truth["verdict"][0] == V.PARTIAL
