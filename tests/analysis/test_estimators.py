import numpy as np

from gt.analysis import estimators as E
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


# ---------------------------------------------------------------- round-3 options (E0b-0 round 3)
def test_bounded_probit_round_trip_and_support():
    lo, hi = np.array([-1.0, 2.0, -np.inf]), np.array([1.0, 5.0, np.inf])
    b = E.Bounded(None, lo, hi)
    T = np.array([[0.3, 2.5, -7.0], [-0.99, 4.9, 3.0]])
    np.testing.assert_allclose(b.from_z(b.to_z(T)), T, atol=1e-9)
    Z = np.random.default_rng(0).normal(0, 5, (100, 3))
    S = b.from_z(Z)
    assert (S[:, 0] >= -1).all() and (S[:, 0] <= 1).all() and (S[:, 1] >= 2).all() and (S[:, 1] <= 5).all()
    np.testing.assert_array_equal(S[:, 2], Z[:, 2])  # unbounded coordinate untouched


def test_bounded_abc_keeps_samples_inside_prior_and_recovers_contraction():
    rng = np.random.default_rng(3)
    n = 3000
    T = rng.uniform(-1, 1, (n, 2))
    Y = np.c_[T[:, 0] + 0.1 * rng.normal(size=n), rng.normal(size=(n, 3))]
    est = E.Bounded(E.ABCReg(k=100), np.array([-1.0, -1.0]), np.array([1.0, 1.0])).fit(Y[:2500], T[:2500])
    post = est.posterior(Y[2500:], T[2500:])
    assert (np.abs(post.samples) <= 1).all()
    c = E.contraction(post, np.full(2, 4 / 12))
    assert c[0][0] > 0.9 and abs(c[1][0]) < 0.1


def test_abc_defaults_unchanged_by_round3_options():
    rng = np.random.default_rng(4)
    T = rng.normal(size=(800, 2))
    Y = np.c_[T + 0.3 * rng.normal(size=(800, 2)), rng.normal(size=(800, 2))]
    a = E.ABCReg(k=50).fit(Y[:700], T[:700]).posterior(Y[700:], seed=2)
    b = E.ABCReg(k=50, projection=None).fit(Y[:700], T[:700]).posterior(Y[700:], seed=2)
    np.testing.assert_array_equal(a.samples, b.samples)


def test_abc_projection_runs_and_recovers_signal():
    rng = np.random.default_rng(5)
    n = 3000
    T = rng.normal(size=(n, 2))
    Y = np.c_[T[:, 0] + 0.2 * rng.normal(size=n), rng.normal(size=(n, 10))]
    for kw in ({"projection": "quad"}, {"projection": "quad_raw"}):
        post = E.ABCReg(k=100, **kw).fit(Y[:2500], T[:2500]).posterior(Y[2500:])
        c = E.contraction(post, np.ones(2))
        assert c[0][0] > 0.9 and abs(c[1][0]) < 0.15, kw


class _StdNormalPosterior:
    """Inner estimator stub: posterior N(0, 1) in z for every observation (i.e. the prior)."""

    def fit(self, Y, T):
        return self

    def posterior(self, Y, T_true=None, n_samples=99, seed=1):
        rng = np.random.default_rng(seed)
        n, d = len(Y), T_true.shape[1]
        S = rng.normal(size=(n, n_samples, d))
        logq = -0.5 * T_true**2 - 0.5 * np.log(2 * np.pi)
        return E.Posterior(np.zeros((n, d)), np.tile(np.eye(d), (n, 1, 1)), S, logq)


def test_bounded_log_jacobian_maps_standard_normal_to_uniform_density():
    lo, hi = np.array([-1.0, 2.0]), np.array([1.0, 6.0])
    b = E.Bounded(_StdNormalPosterior(), lo, hi)
    T = np.random.default_rng(1).uniform(lo, hi, (500, 2))
    post = b.posterior(np.zeros((500, 1)), T)
    np.testing.assert_allclose(post.logq_true, np.broadcast_to(-np.log(hi - lo), T.shape), atol=1e-6)
    c = E.contraction(post, (hi - lo) ** 2 / 12)  # prior-as-posterior: contraction ≈ 0 in original units
    assert all(abs(x[0]) < 0.02 for x in c)


def test_sbc_ranks_invariant_under_the_probit_back_map():
    lo, hi = np.array([0.0]), np.array([3.0])
    b = E.Bounded(None, lo, hi)
    rng = np.random.default_rng(2)
    Z = rng.normal(size=(300, 199, 1))
    zt = rng.normal(size=(300, 1))
    pz = E.Posterior(np.zeros((300, 1)), None, Z)
    pt = E.Posterior(np.zeros((300, 1)), None, b.from_z(Z))
    a, c = E.sbc(pz, zt)[0], E.sbc(pt, b.from_z(zt))[0]
    assert a["rank_counts"] == c["rank_counts"] and a["coverage90"] == c["coverage90"]


def test_defaults_match_round2_code(tmp_path):
    """With round-3 options off, the estimators reproduce the round-2 code (commit 31f4d98) exactly."""
    import importlib.util
    import subprocess

    src = subprocess.run(["git", "show", "31f4d98:src/gt/analysis/estimators.py"], capture_output=True, text=True)
    if src.returncode != 0:
        import pytest

        pytest.skip("round-2 code not available from git")
    f = tmp_path / "estimators_round2.py"
    f.write_text(src.stdout)
    spec = importlib.util.spec_from_file_location("estimators_round2", f)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    rng = np.random.default_rng(6)
    T = rng.normal(size=(900, 2))
    Y = np.c_[T + 0.3 * rng.normal(size=(900, 2)), rng.normal(size=(900, 3))]
    for new_est, old_est in (
        (E.ABCReg(seed=3), old.ABCReg(seed=3)),
        (E.MDN(seed=3, max_epochs=15), old.MDN(seed=3, max_epochs=15)),
    ):
        a = new_est.fit(Y[:800], T[:800]).posterior(Y[800:], T[800:], seed=2)
        b = old_est.fit(Y[:800], T[:800]).posterior(Y[800:], T[800:], seed=2)
        np.testing.assert_array_equal(a.samples, b.samples)
        np.testing.assert_array_equal(a.cov, b.cov)
