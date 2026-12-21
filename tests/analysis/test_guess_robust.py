"""``robust=True`` guessing test (D-148, F-38): heavy-tailed summaries must not wreck the bound."""

import numpy as np
import pytest

from gt.analysis import guess as G
from gt.analysis import validation_problems as V


def _heavy(n, seed):
    """θ ~ N(0, 1) observed with noise (c = 0.8); a null θ0 ~ N(0, 1); plus a Cauchy nuisance feature."""
    rng = np.random.default_rng(seed)
    th = rng.normal(size=n)
    null = rng.normal(size=n)
    Y = np.c_[th + 0.5 * rng.normal(size=n), rng.standard_cauchy(n)]
    return Y, np.c_[th, null]


@pytest.mark.parametrize("predictors", [("ridge2",), ("mlp",)])
def test_robust_survives_out_of_range_rows(predictors):
    Y, T = _heavy(6000, 1)
    Ytr, Ttr, Yte, Tte = Y[:5000], T[:5000], Y[5000:], T[5000:]
    Yte = Yte.copy()
    Yte[:3, 1] = np.abs(Ytr[:, 1]).max() * 50  # three test rows far outside the training range
    pv = np.ones(2)
    rob = G.GuessTest(pv, predictors=predictors, robust=True).fit(Ytr, Ttr).score(Yte, Tte, n_boot=200)
    assert abs(rob.c[0][0] - 0.8) < 0.05, rob.c[0]
    assert rob.c[1][0] > -0.05, rob.c[1]  # the null coordinate stays near 0 instead of collapsing
    assert rob.c[0][1] <= 0.8 + 0.02  # still a lower bound


def test_ridge2_default_unchanged_and_breaks_on_outliers():
    """robust=False keeps the frozen behaviour, including its failure mode (reproducibility of E0b v2 / E0b-T)."""
    Y, T = _heavy(6000, 2)
    Ytr, Ttr, Yte = Y[:5000], T[:5000], Y[5000:].copy()
    Yte[:3, 1] = np.abs(Ytr[:, 1]).max() * 50
    m = G._Ridge2().fit(Ytr, Ttr)
    Z = (Yte - Ytr.mean(0)) / (Ytr.std(0) + 1e-12)
    F = np.hstack([np.ones((len(Z), 1)), Z, Z**2 - 1])
    np.testing.assert_allclose(m.predict(Yte), F @ m.B)  # plain quadratic ridge, no clamping
    assert np.abs(m.predict(Yte[:3])).max() > 10 * np.abs(Ttr).max()


def test_robust_equals_default_inside_training_range():
    """Training rows (clamp is a no-op by construction; held-out rows: test below) give identical predictions."""
    Y, T = _heavy(6000, 3)
    Ytr, Ttr = Y[:5000], T[:5000]
    a, b = G._Ridge2().fit(Ytr, Ttr), G._Ridge2(robust=True).fit(Ytr, Ttr)
    inside = Ytr[:500]
    pa, pb = a.predict(inside), b.predict(inside)
    ok = np.all((pa >= Ttr.min(0)) & (pa <= Ttr.max(0)), axis=1)
    np.testing.assert_allclose(pa[ok], pb[ok])


@pytest.mark.parametrize("prob", [V.LinearGaussian(), V.BoundedMix()])
def test_robust_keeps_lower_bound_on_known_answers(prob):
    rng = np.random.default_rng(0)
    T, Y = prob.simulate(6000, rng)
    lo, hi = prob.bounds if prob.bounds is not None else (None, None)
    g = G.GuessTest(prob.prior_var, lo, hi, robust=True, predictors=("ridge2",))
    r = g.fit(Y[:5000], T[:5000]).score(Y[5000:], T[5000:], n_boot=300)
    for j, ct in enumerate(np.atleast_1d(prob.truth["c"])):
        assert r.c[j][1] <= ct + 0.01, (j, r.c[j], ct)


def test_guess_sentinel_gate():
    truth = {"s_pos": 0.917, "s_null": 0.0, "s_unull": 0.0, "s_mid": 0.803}
    good = {"s_pos": 0.91, "s_null": -0.02, "s_unull": 0.01, "s_mid": 0.79}
    assert G.guess_sentinels_ok(good, truth)
    assert not G.guess_sentinels_ok({**good, "s_pos": 0.69}, truth)  # F-38, T1 box drop F
    assert not G.guess_sentinels_ok({**good, "s_null": -1.4}, truth)
    assert not G.guess_sentinels_ok({**good, "s_mid": 0.70}, truth)
    assert G.guess_sentinels_ok({**good, "s_null": -0.10}, truth)  # edge of the band


# ---------------------------------------------------------------- review 11, finding 4: default == old code
def _old():
    import importlib.util
    import sys
    from pathlib import Path

    p = Path(__file__).with_name("_guess_1fbbf4f.py")  # verbatim copy of guess.py at commit 1fbbf4f
    spec = importlib.util.spec_from_file_location("guess_1fbbf4f", p)
    m = importlib.util.module_from_spec(spec)
    sys.modules["guess_1fbbf4f"] = m  # dataclasses resolve their module by name
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize("prob", [V.LinearGaussian(), V.BoundedMix(), V.Heteroscedastic()])
def test_default_matches_commit_1fbbf4f(prob):
    """robust=False reproduces the frozen guess bit for bit (both predictors, formula and cluster paths)."""
    old = _old()
    rng = np.random.default_rng(5)
    T, Y = prob.simulate(3000, rng)
    lo, hi = prob.bounds if prob.bounds is not None else (None, None)
    fm = prob.formulas() if hasattr(prob, "formulas") else None
    kw = dict(formulas=fm, seed=3)
    a = G.GuessTest(prob.prior_var, lo, hi, **kw).fit(Y[:2500], T[:2500]).score(Y[2500:], T[2500:], n_boot=100)
    b = old.GuessTest(prob.prior_var, lo, hi, **kw).fit(Y[:2500], T[:2500]).score(Y[2500:], T[2500:], n_boot=100)
    assert a.c == b.c and a.chosen == b.chosen and a.formula == b.formula
    assert [p and p["c"] for p in a.pairs] == [p and p["c"] for p in b.pairs]


def test_default_matches_commit_1fbbf4f_categorical():
    old = _old()
    prob = next(p for p in V.round3_problems() if p.categorical)
    T, Y = prob.simulate(3000, np.random.default_rng(6))
    kw = dict(categorical=True, prior_p=prob.prior_p, seed=4)
    a = G.GuessTest(**kw).fit(Y[:2500], T[:2500]).score(Y[2500:], T[2500:], n_boot=100)
    b = old.GuessTest(**kw).fit(Y[:2500], T[:2500]).score(Y[2500:], T[2500:], n_boot=100)
    assert a.c == b.c and a.chosen == b.chosen


@pytest.mark.parametrize("cls", ["ridge2", "mlp"])
def test_robust_equals_default_on_heldout_rows_inside_range(cls):
    """Held-out rows strictly inside the training range, predictions inside the target range: no change."""
    rng = np.random.default_rng(7)
    T = rng.normal(size=(4000, 1))
    Y = T + 0.5 * rng.normal(size=(4000, 1))
    Ytr, Ttr, Yte = Y[:3000], T[:3000], Y[3000:]
    inside = (Yte[:, 0] > np.quantile(Ytr, 0.05)) & (Yte[:, 0] < np.quantile(Ytr, 0.95))
    mk = (lambda r: G._Ridge2(robust=r)) if cls == "ridge2" else (lambda r: G._MLPReg(seed=0, max_epochs=30, robust=r))
    pa, pb = mk(False).fit(Ytr, Ttr).predict(Yte[inside]), mk(True).fit(Ytr, Ttr).predict(Yte[inside])
    ok = np.all((pa >= Ttr.min(0)) & (pa <= Ttr.max(0)), axis=1)
    assert ok.mean() > 0.9
    np.testing.assert_array_equal(pa[ok], pb[ok])
