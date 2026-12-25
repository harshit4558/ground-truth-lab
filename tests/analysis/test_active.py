import numpy as np
import pytest

from gt.analysis import active as A


def _toy(n, rng, kind):
    """z ~ N(0, I₃). 'a' sees z0; 'b' sees z1; 'c' sees nothing; 'd' sees z2, but only clearly when z0 > 0."""
    z = rng.normal(size=(n, 3))
    e = rng.normal(size=(n, 2))
    sd = np.where(z[:, 0] > 0, 0.2, 3.0)
    X = {"a": np.c_[z[:, 0] + 0.3 * e[:, 0], e[:, 1]], "b": np.c_[z[:, 1] + 0.3 * e[:, 0], e[:, 1]], "c": e,
         "d": np.c_[z[:, 2] + sd * e[:, 0], e[:, 1]]}[kind]  # fmt: skip
    return z, X


@pytest.fixture(scope="module")
def acts():
    out = {}
    for i, k in enumerate("abcd"):
        rng = np.random.default_rng(i)
        z, X = _toy(6000, rng, k)
        c = np.zeros((6000, 1))
        out[k] = A.Action(k).fit(X[:3000], z[:3000], c[:3000], X[3000:], z[3000:], c[3000:])
    return out


def test_linear_gaussian_update_and_information_match_the_exact_answer(acts):
    P0, c, dr = np.eye(3), np.zeros(1), np.random.default_rng(0).normal(size=(64, 3))
    v = 0.09 / 1.09  # exact posterior variance of z0 after one reading with noise 0.3
    exact = 0.5 * np.log((1 + A.TOL**2) / (v + A.TOL**2))
    assert A.info(np.zeros(3), P0, acts["a"], c, [0, 1, 2], dr) == pytest.approx(exact, rel=0.1)
    x = np.array([1.0, 0.0])
    m, P = A.update(np.zeros(3), P0, acts["a"], acts["a"].summary(x)[0], c)
    assert m[0] == pytest.approx(1 / 1.09, abs=0.08) and P[0, 0] == pytest.approx(v, rel=0.3)
    assert P[1, 1] > 0.9 and P[2, 2] > 0.9


def test_an_uninformative_action_is_worth_nothing(acts):
    dr = np.random.default_rng(0).normal(size=(32, 3))
    assert 0 <= A.info(np.zeros(3), np.eye(3), acts["c"], np.zeros(1), [0, 1, 2], dr) < 0.03


def test_choice_adapts_to_what_was_learned(acts):
    """'d' reveals z2 only when z0 > 0, so its value must depend on what 'a' showed."""
    dr, c = np.random.default_rng(0).normal(size=(64, 3)), np.zeros(1)
    val = {}
    for x0 in (-1.5, 1.5):
        m, P = A.update(np.zeros(3), np.eye(3), acts["a"], acts["a"].summary(np.array([x0, 0.0]))[0], c)
        val[x0] = A.info(m, P, acts["d"], c, [0, 1, 2], dr)
    assert val[1.5] > 3 * val[-1.5]


def test_beliefs_are_calibrated_on_the_toy(acts):
    rng, hit, n = np.random.default_rng(9), [], 200
    z = rng.normal(size=(n, 3))
    for i in range(n):
        m, P = np.zeros(3), np.eye(3)
        for k, j in (("a", 0), ("b", 1)):
            x = np.array([z[i, j] + 0.3 * rng.normal(), rng.normal()])
            m, P = A.update(m, P, acts[k], acts[k].summary(x)[0], np.zeros(1))
        hit.append(np.abs(m - z[i]) < 1.645 * np.sqrt(np.diag(P)))
    assert np.all(np.abs(np.mean(hit, 0) - 0.90) < 0.07)


def test_jacobian_matches_finite_differences(acts):
    z, c, h = np.array([0.3, -0.5, 0.8]), np.array([0.7]), 1e-5
    _, J, _ = acts["d"].predict(z, c)
    num = [(acts["d"].predict(z + h * e, c)[0] - acts["d"].predict(z - h * e, c)[0]) / (2 * h) for e in np.eye(3)]
    assert np.allclose(J, np.array(num).T, atol=1e-6)


def test_relation_information_is_right_at_the_extremes():
    """A summary that shows one of two fair yes/no relations perfectly carries log 2; a blind one carries nothing."""
    rng = np.random.default_rng(0)
    K = rng.integers(0, 4, 8000)
    dr, p = rng.normal(size=(400, 3)), np.full(4, 0.25)
    see = np.c_[(K // 2) + 0.02 * rng.normal(size=8000), rng.normal(size=8000)]
    blind = rng.normal(size=(8000, 2))
    a = A.Relation().fit(see[:4000], K[:4000], see[4000:], K[4000:])
    b = A.Relation().fit(blind[:4000], K[:4000], blind[4000:], K[4000:])
    assert a.info(p, dr) == pytest.approx(np.log(2), abs=0.05) and abs(b.info(p, dr)) < 0.03
    assert a.info(np.array([0.5, 0.5, 0, 0]), dr) < 0.05  # already known: nothing left to learn
