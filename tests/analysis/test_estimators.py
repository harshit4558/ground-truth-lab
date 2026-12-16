import numpy as np

from gt.analysis.estimators import MDN, ABCReg, contraction, sbc


def _numgrad_check(categorical):
    rng = np.random.default_rng(0)
    m = MDN(n_components=3, hidden=5, categorical=categorical)
    Y = rng.normal(size=(7, 4))
    if categorical:
        T = rng.integers(0, 3, 7)
        m.C = 3
        n_out = 3
    else:
        T = rng.normal(size=(7, 2))
        m.D = 2
        n_out = m.K + 2 * m.K * m.D
    from gt.analysis.estimators import _MLP

    m.net = _MLP([4, 5, 5, n_out], rng)
    _, g = m._loss_grad(m.net.forward(Y), T)
    grads = m.net.backward(g)
    for p, gp in zip(m.net.params, grads, strict=True):
        for idx in [tuple(rng.integers(0, s) for s in p.shape) for _ in range(6)]:
            old = p[idx]
            p[idx] = old + 1e-6
            lp, _ = m._loss_grad(m.net.forward(Y), T)
            p[idx] = old - 1e-6
            lm, _ = m._loss_grad(m.net.forward(Y), T)
            p[idx] = old
            assert abs((lp - lm) / 2e-6 - gp[idx]) < 1e-5 * max(1, abs(gp[idx]))


def test_mdn_gradients_match_finite_differences():
    _numgrad_check(categorical=False)
    _numgrad_check(categorical=True)


def test_linear_gaussian_contraction_recovered_by_both_estimators():
    rng = np.random.default_rng(1)
    n = 4000
    T = rng.normal(size=(n, 2))
    Y = np.c_[T[:, 0] + 0.3 * rng.normal(size=n), rng.normal(size=n)]  # θ0 informative, θ1 not
    c_true = [1 - 1 / (1 + 1 / 0.09), 0.0]
    tr, te = slice(0, 3500), slice(3500, None)
    for est in (MDN(seed=0).fit(Y[tr], T[tr]), ABCReg(k=150).fit(Y[tr], T[tr])):
        post = est.posterior(Y[te], T[te])
        c = contraction(post, np.ones(2))
        assert abs(c[0][0] - c_true[0]) < 0.05 and abs(c[1][0] - c_true[1]) < 0.08
        assert sbc(post, T[te])[0]["coverage90"] > 0.8


def test_sbc_coverage_is_unbiased_for_an_exact_posterior():
    """Regression test for the round-1 test-design bug (percentile intervals from 99 draws cover ~0.87)."""
    from gt.analysis.estimators import Posterior

    rng = np.random.default_rng(5)
    n, L = 20000, 99
    theta = rng.normal(size=(n, 1))
    y = theta[:, 0] + rng.normal(size=n)  # posterior N(y/2, 1/2)
    samples = (y / 2)[:, None, None] + np.sqrt(0.5) * rng.normal(size=(n, L, 1))
    res = sbc(Posterior(None, None, samples), theta)[0]
    assert abs(res["coverage90"] - 0.90) < 0.01
    assert res["chi2_p"] > 0.001
