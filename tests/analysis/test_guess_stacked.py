"""StackedGuessTest (D-159 C): shrinks to the prior mean on noise, still learns, stays a lower bound."""

import numpy as np

from gt.analysis.guess import GuessTest, StackedGuessTest


def _problem(n=1200, seed=0, junk=40):
    """θ0 ~ N(0, 1) seen with noise 0.3; θ1 ~ U(2, 4) never seen; θ2 ~ U(−1, 1) seen exactly by a formula."""
    rng = np.random.default_rng(seed)
    T = np.c_[rng.normal(size=n), rng.uniform(2, 4, n), rng.uniform(-1, 1, n)]
    Y = np.c_[T[:, 0] + 0.3 * rng.normal(size=n), T[:, 2] ** 3, rng.normal(size=(n, junk))]
    return Y, T


def _fit(cls, Y, T, k=900):
    g = cls([1, 1 / 3, 1 / 3], [-np.inf, 2, -1], [np.inf, 4, 1], formulas={2: lambda A: np.cbrt(A[:, 1])}, robust=True)
    return g.fit(Y[:k], T[:k])


def test_unseen_property_falls_back_to_prior_mean():
    Y, T = _problem()
    ideal = 1 - np.mean((T[900:, 1] - 3) ** 2) * 3
    new = _fit(StackedGuessTest, Y, T).score(Y[900:], T[900:]).c[1][0]
    old = _fit(GuessTest, Y, T).score(Y[900:], T[900:]).c[1][0]
    assert abs(new - ideal) < 0.03
    assert old < ideal - 0.05  # the problem it fixes: the old test overfits noise


def test_learnable_properties_reach_but_do_not_exceed_the_truth():
    Y, T = _problem()
    c = _fit(StackedGuessTest, Y, T).score(Y[900:], T[900:]).c
    ideal = 1 - np.mean((T[900:, 0] - Y[900:, 0] / 1.09) ** 2)
    assert ideal - 0.08 < c[0][0] < ideal + 0.02
    assert c[2][0] > 0.999


def test_fit_ignores_test_rows_and_is_reproducible():
    Y, T = _problem()
    a = _fit(StackedGuessTest, Y, T)
    Y2, T2 = Y.copy(), T.copy()
    Y2[900:], T2[900:] = 99, 99
    b = _fit(StackedGuessTest, Y2, T2)
    assert np.array_equal(a._pred(Y[900:]), b._pred(Y[900:]))


def test_cluster_of_jointly_known_pair():
    rng = np.random.default_rng(3)
    T = rng.uniform(-1, 1, (1500, 2))
    Y = np.c_[T.sum(1), rng.normal(size=1500)]
    r = (
        StackedGuessTest([1 / 3, 1 / 3], [-1, -1], [1, 1], robust=True)
        .fit(Y[:1200], T[:1200])
        .score(Y[1200:], T[1200:])
    )
    assert r.pairs[0]["c"][1] > 0.9 and r.c[0][1] < 0.75
