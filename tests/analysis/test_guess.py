"""The guessing test (D-142): lower-bound validity, formulas, cluster rule, hybrid verdict branches."""

import numpy as np
import pytest

from gt.analysis import estimators as E
from gt.analysis import guess as G
from gt.analysis import validation_problems as V


def _run(prob, n=6000, seed=0, predictors=("ridge2",)):
    rng = np.random.default_rng(seed)
    T, Y = prob.simulate(n, rng)
    Ttr, Ytr, Tte, Yte = T[:5000], Y[:5000], T[5000:], Y[5000:]
    if prob.categorical:
        g = G.GuessTest(categorical=True, prior_p=prob.prior_p, seed=seed, predictors=predictors)
    else:
        lo, hi = prob.bounds if prob.bounds is not None else (None, None)
        fm = prob.formulas() if hasattr(prob, "formulas") else None
        g = G.GuessTest(prob.prior_var, lo, hi, formulas=fm, seed=seed, predictors=predictors)
    return g.fit(Ytr, Ttr).score(Yte, Tte, seed=seed, n_boot=300)


def test_linear_gaussian_bound_is_tight_and_valid():
    """P1 is linear-Gaussian: the posterior mean is linear, so ridge reaches the true c up to sampling error."""
    prob = V.LinearGaussian()
    r = _run(prob)
    for j, ct in enumerate(np.atleast_1d(prob.truth["c"])):
        est, lo, hi = r.c[j]
        assert lo <= ct + 0.01, (j, r.c[j], ct)
        assert hi >= ct - 0.02, (j, r.c[j], ct)  # tight: the CI reaches the truth


def test_uninformed_coordinates_near_zero():
    prob = V.BoundedMix()
    r = _run(prob)
    for j, name in enumerate(prob.var_names):
        if "null" in name:
            assert r.c[j][0] < 0.06, (name, r.c[j])  # below zero is sampling noise on the safe side
            assert r.c[j][2] < 0.25, (name, r.c[j])


def test_formula_guesser_reported_and_valid():
    """P6: log m = log(F / g) is a no-parameter formula; its score is a lower bound too."""
    prob = V.Heteroscedastic()
    r = _run(prob)
    ct = np.atleast_1d(prob.truth["c"])
    assert set(r.formula) == {0, 1}
    for j in (0, 1):
        assert r.formula[j][1] <= ct[j] + 0.01
    assert r.formula[0][0] > 0.9  # strong coordinate: the physics formula alone recovers it


def test_categorical_brier_bound():
    prob = V.Categorical3("P3a", 5.0, 5.0, E.IDENT)
    r = _run(prob, predictors=("mlp",))
    ct = float(np.atleast_1d(prob.truth["c"])[0])
    assert r.c[0][1] <= ct + 0.01
    assert r.c[0][0] > 0.75


def test_cluster_found_for_strong_product_correlation():
    """P7: posterior corr(log a, log b) = −0.86, so the residual cluster forms and the combination is strong."""
    prob = V.AsymmetricProduct()
    r = _run(prob)
    assert r.pairs[0] is not None and sorted(r.pairs[0]["members"]) == [0, 1]
    assert r.pairs[0]["c"][1] >= 0.75


def test_no_cluster_without_correlation():
    prob = V.BoundedMix()
    r = _run(prob)
    assert all(p is None for p in r.pairs)


J_CAL_LOW = {"calibrated": True, "c": (0.05, 0.0, 0.2)}
J_CAL_MID = {"calibrated": True, "c": (0.5, 0.4, 0.6)}
J_CAL_HIGH = {"calibrated": True, "c": (0.8, 0.7, 0.9)}
J_UNCAL = {"calibrated": False, "c": (0.05, 0.0, 0.2)}
J_UNCAL_HIGH = {"calibrated": False, "c": (0.3, 0.1, 0.5)}
J_JOINT = {"calibrated": False, "c": (0.5, 0.4, 0.6), "joint": (0.85, 0.7, 0.95)}


@pytest.mark.parametrize(
    ("g", "pair", "judges", "expected"),
    [
        ((0.9, 0.8, 0.95), None, [J_UNCAL, J_UNCAL], E.IDENT),  # lower bound needs no calibration
        ((0.3, 0.2, 0.4), {"c": (0.9, 0.8, 0.95), "w": [0.7, 0.7]}, [J_UNCAL], E.JOINT),
        ((0.3, 0.2, 0.4), {"c": (0.9, 0.8, 0.95), "w": [0.1, 0.99]}, [J_CAL_MID], E.INCONCL),  # j doesn't load
        ((0.0, -0.05, 0.05), None, [J_UNCAL, J_UNCAL], E.INCONCL),  # no calibrated upper evidence
        ((0.0, -0.05, 0.05), None, [J_CAL_LOW, J_UNCAL], E.NOT_IDENT),
        ((0.0, -0.05, 0.05), None, [J_CAL_LOW, J_CAL_MID], E.INCONCL),  # most generous judge decides
        ((0.5, 0.4, 0.6), None, [J_CAL_MID], E.PARTIAL),
        ((0.5, 0.4, 0.6), None, [J_CAL_HIGH], E.INCONCL),
        ((0.3, 0.2, 0.4), None, [J_CAL_LOW], E.INCONCL),  # guess lower ≤ 0.25 and upper > 0.25: straddle
        ((0.0, -0.05, 0.05), None, [J_CAL_LOW, J_UNCAL_HIGH], E.INCONCL),  # uncalibrated judges count for u
        ((0.5, 0.4, 0.6), None, [J_CAL_MID, J_JOINT], E.INCONCL),  # a judge's joint evidence blocks "partial"
    ],
)
def test_hybrid_verdict_branches(g, pair, judges, expected):
    assert G.hybrid_verdict(g, pair, judges)[0] == expected
