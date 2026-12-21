"""Sample-ideal sentinel targets (E0b-G2)."""

import numpy as np

from gt.analysis import sentinels as S


def _draw(n, seed, sigma=0.3):
    rng = np.random.default_rng(seed)
    s = {"s_pos": rng.normal(size=n), "s_null": rng.normal(size=n), "s_unull": rng.uniform(-1, 1, n),
         "s_mid": rng.uniform(-1, 1, n)}  # fmt: skip
    return s, s["s_pos"] + sigma * rng.normal(size=n), s["s_mid"] + sigma * rng.normal(size=n)


def test_ideal_converges_to_population_values():
    s, yp, ym = _draw(100_000, 0)
    c = S.ideal_c(s, yp, ym, 0.3)
    assert abs(c["s_pos"] - 1 / 1.09) < 0.004  # 0.917
    assert abs(c["s_null"]) < 0.015 and abs(c["s_unull"]) < 0.015  # SD ≈ 0.0045
    assert abs(c["s_mid"] - 0.803) < 0.006


def test_ideal_tracks_the_sample():
    """A wide null draw lowers the achievable c: the gate must not blame the guess for it (F-42)."""
    s, yp, ym = _draw(2000, 1)
    s["s_null"] = s["s_null"] * 1.05
    c = S.ideal_c(s, yp, ym, 0.3)
    assert c["s_null"] < -0.05
    g = dict(c)
    assert S.sentinels_ok(g, c)
    assert not S.sentinels_ok({**g, "s_null": c["s_null"] - 0.06}, c)
    assert not S.sentinels_ok({**g, "s_pos": c["s_pos"] + 0.04}, c)
    assert abs(S.worst_gap({**g, "s_mid": c["s_mid"] - 0.02}, c) + 0.02) < 1e-12


def test_uniform_posterior_mean_matches_closed_form():
    """E[u | y] for u ~ U(−1, 1), y = u + σε: y + σ(φ(a) − φ(b)) / (Φ(b) − Φ(a)), a = (−1 − y)/σ, b = (1 − y)/σ."""
    from scipy.stats import norm

    sig = 0.3
    y = np.linspace(-2.0, 2.0, 401)
    a, b = (-1 - y) / sig, (1 - y) / sig
    exact = y + sig * (norm.pdf(a) - norm.pdf(b)) / (norm.cdf(b) - norm.cdf(a))
    assert np.max(np.abs(S._uniform_post_mean(y, sig) - exact)) < 1e-3
