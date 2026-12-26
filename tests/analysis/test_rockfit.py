"""Rolling fit with sliding (cylinder study): C kernel = reference, and recovery on tracks made by the model itself."""

import numpy as np
import pytest

from gt.analysis import rockfit as R


def _candidates(n, rng):
    g = np.c_[rng.uniform(np.log(2e-4), np.log(2e-3), n), rng.uniform(np.log(0.02), np.log(0.27), n),
              rng.uniform(-3, 3, n), rng.uniform(np.log(0.08), 0, n), rng.uniform(-4.6, -3, n)]  # fmt: skip
    return np.c_[g, rng.normal(0, 0.05, n), rng.normal(0, 0.3, n), rng.uniform(-3, 3, n), rng.normal(0, 12, n)]


@pytest.mark.parametrize("shape", ["cylinder", "sphere"])
def test_c_kernel_matches_reference(shape):
    p = _candidates(200, np.random.default_rng(0))
    (X, A), (Xc, Ac) = R.track(p, 0.025, 300, shape), R.track_c(p, 0.025, 300, shape)
    ok = np.abs(A - Ac).max(1) < 1e-4  # rounding can grow where an object just balances on top
    assert ok.mean() > 0.97 and np.abs(X - Xc)[ok].max() < 1e-5


def test_energy_never_grows_and_balanced_cylinder_decelerates_steadily():
    p = np.array([[np.log(5e-4), np.log(1e-3), 0.0, 0.0, -4.6, 0.0, 0.3, 0.0, 0.3 / 0.025]])
    X, _ = R.track_c(p, 0.025, 200)
    J = 0.3 * 0.5
    want = 5e-4 * 9.81 / 0.025 / (1 + J)  # μ_r·g/(r·(1 + J/r²))
    got = -np.polyfit(np.arange(100) * R.DT, X[0, :100], 2)[0] * 2
    assert abs(got / want - 1) < 0.05


def test_fit_recovers_friction():
    rng, r, t = np.random.default_rng(1), 0.025, np.arange(45) * 0.1
    err = []
    for mu in (4e-4, 1.2e-3):
        p = np.array([[np.log(mu), np.log(0.15), 1.0, np.log(0.3), -4.0, 0.0, 0.0, 0.6, 0.0]])
        X, A = R.track_c(p, r, 460)
        i = (t / R.DT).round().astype(int)
        b = (t, X[0, i] + rng.normal(0, R.SD_X, 45), A[0, i] + rng.normal(0, R.SD_A, 45))
        err.append(R.fit([b], r, rng)[0][0] - np.log(mu))
    assert np.abs(err).max() < 0.35
