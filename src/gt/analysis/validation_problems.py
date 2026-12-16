"""Known-answer problems for estimator validation (safeguard S1, study E0b-0).

Each problem has an exactly computable posterior, so the true contraction,
best-combination contraction, mutual information (where computed) and the
correct verdict are known before any estimator is run.

* P1 linear-Gaussian, 3 continuous variables: strong / weak / absent signal.
* P2 product ambiguity log m + log μ observed (force ∝ m·μ): joint-only.
* P3a / P3b categorical (3 classes): well separated / partly overlapping.
* P4 non-smooth threshold: an object slides only if μ < μ*; above it the
  observation is flat (stick/slip-type non-smoothness).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import stats
from scipy.special import logsumexp

from gt.analysis.estimators import IDENT, JOINT, NOT_IDENT, PARTIAL


@dataclass
class Problem:
    name: str
    description: str
    var_names: list[str]
    categorical: bool
    prior_var: np.ndarray | None = None  # continuous
    prior_entropy: np.ndarray | None = None  # continuous, nats
    prior_p: np.ndarray | None = None  # categorical
    truth: dict = field(default_factory=dict)

    def simulate(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


# ------------------------------------------------------------------ P1
class LinearGaussian(Problem):
    A_GAINS = (math.sqrt(19.0), 1.0, 0.0)  # c = g²/(1+g²): 0.95, 0.5, 0
    DIM_Y = 8

    def __init__(self):
        super().__init__(
            "P1", "linear-Gaussian, θ ~ N(0, I3), y = Q·(Aθ) + N(0, I8)", ["θ1 strong", "θ2 weak", "θ3 absent"], False
        )
        self.prior_var = np.ones(3)
        self.prior_entropy = np.full(3, 0.5 * math.log(2 * math.pi * math.e))
        A = np.zeros((self.DIM_Y, 3))
        for j, g in enumerate(self.A_GAINS):
            A[j, j] = g
        Q, _ = np.linalg.qr(np.random.default_rng(12345).normal(size=(self.DIM_Y, self.DIM_Y)))
        self.A = Q @ A  # info spread over all 8 dims; isotropic noise stays isotropic
        Sigma = np.linalg.inv(np.eye(3) + self.A.T @ self.A)
        c = 1 - np.diag(Sigma)
        self.truth = {
            "c": c,
            "c_comb": 1 - np.linalg.eigvalsh(Sigma)[0],
            "mi": -0.5 * np.log(1 - c),
            "verdict": [IDENT, PARTIAL, NOT_IDENT],
        }

    def simulate(self, n, rng):
        T = rng.normal(size=(n, 3))
        return T, T @ self.A.T + rng.normal(size=(n, self.DIM_Y))


# ------------------------------------------------------------------ P2
class ProductAmbiguity(Problem):
    LO, HI = math.log(0.05), math.log(1.0)
    SIGMA = 0.05
    G = math.log(9.81)

    def __init__(self):
        super().__init__(
            "P2",
            "log m, log μ ~ U[log .05, log 1]; y1 = log m + log μ + log g + N(0, .05²), 3 pure-noise dims",
            ["log m", "log μ"],
            False,
        )
        W = self.HI - self.LO
        self.prior_var = np.full(2, W**2 / 12)
        self.prior_entropy = np.full(2, math.log(W))
        self.truth = self._truth()

    def simulate(self, n, rng):
        T = rng.uniform(self.LO, self.HI, (n, 2))
        y1 = T.sum(1) + self.G + rng.normal(0, self.SIGMA, n)
        return T, np.c_[y1, rng.normal(size=(n, 3))]

    def _truth(self, n=20000):
        """Exact via the sufficient statistic s = a + b: a | s is uniform on a known segment."""
        rng = np.random.default_rng(777)
        T, Y = self.simulate(n, rng)
        lo, hi, W = self.LO, self.HI, self.HI - self.LO
        s = np.linspace(2 * lo, 2 * hi, 3001)[1:-1]
        prior_s = W - np.abs(s - (lo + hi))  # triangular, unnormalised
        a_lo, a_hi = np.maximum(lo, s - hi), np.minimum(hi, s - lo)
        m_a, v_a = (a_lo + a_hi) / 2, (a_hi - a_lo) ** 2 / 12
        covs = np.zeros((n, 2, 2))
        for i0 in range(0, n, 2000):
            y = Y[i0 : i0 + 2000, :1]
            lw = np.log(prior_s) + stats.norm.logpdf(y - self.G - s, scale=self.SIGMA)
            w = np.exp(lw - logsumexp(lw, axis=1, keepdims=True))
            Ea, Eb = w @ m_a, w @ (s - m_a)
            Eaa = w @ (m_a**2 + v_a)
            Ebb = w @ ((s - m_a) ** 2 + v_a)
            Eab = w @ (m_a * (s - m_a) - v_a)
            covs[i0 : i0 + 2000] = np.stack(
                [np.c_[Eaa - Ea**2, Eab - Ea * Eb], np.c_[Eab - Ea * Eb, Ebb - Eb**2]], axis=1
            )
        C = covs.mean(0)
        c = 1 - np.diag(C) / self.prior_var
        S = C / np.sqrt(np.outer(self.prior_var, self.prior_var))
        return {"c": c, "c_comb": 1 - np.linalg.eigvalsh(S)[0], "mi": None, "verdict": [JOINT, JOINT]}


# ------------------------------------------------------------------ P3
class Categorical3(Problem):
    PRIOR = np.array([0.5, 0.3, 0.2])

    def __init__(self, name, sep01: float, sep12: float, verdict: str):
        super().__init__(
            name,
            f"z ∈ {{0,1,2}}, prior (.5,.3,.2); y = μ_z + N(0, I4), μ0=0, μ1=({sep01},0,0,0), μ2=({sep01},{sep12},0,0)",
            ["z"],
            True,
        )
        self.prior_p = self.PRIOR
        self.means = np.array([[0, 0, 0, 0], [sep01, 0, 0, 0], [sep01, sep12, 0, 0]])
        self.truth = self._truth(verdict)

    def simulate(self, n, rng):
        z = rng.choice(3, size=n, p=self.PRIOR)
        return z, self.means[z] + rng.normal(size=(n, 4))

    def exact_posterior(self, Y):
        lp = np.log(self.PRIOR) - 0.5 * ((Y[:, None, :] - self.means[None]) ** 2).sum(2)
        return np.exp(lp - logsumexp(lp, axis=1, keepdims=True))

    def _truth(self, verdict, n=400000):
        z, Y = self.simulate(n, np.random.default_rng(778))
        p = self.exact_posterior(Y)
        g0 = 1 - np.sum(self.PRIOR**2)
        c = 1 - (1 - np.sum(p**2, 1)).mean() / g0
        h0 = -np.sum(self.PRIOR * np.log(self.PRIOR))
        mi = h0 + np.mean(np.log(p[np.arange(n), z]))
        return {"c": np.array([c]), "c_comb": None, "mi": np.array([mi]), "verdict": [verdict]}


# ------------------------------------------------------------------ P4
class Threshold(Problem):
    LO, HI, MU_STAR = 0.1, 0.9, 0.3
    D_MAX, SIGMA = 0.05, 0.003

    def __init__(self):
        super().__init__(
            "P4",
            "μ ~ U[0.1, 0.9]; slides only if μ < 0.3: y1 = 0.05·(0.3-μ)/0.3 + N(0, 3 mm²) else noise; 2 noise dims",
            ["μ"],
            False,
        )
        W = self.HI - self.LO
        self.prior_var = np.array([W**2 / 12])
        self.prior_entropy = np.array([math.log(W)])
        self.truth = self._truth()

    def disp(self, mu):
        return np.where(mu < self.MU_STAR, self.D_MAX * (self.MU_STAR - mu) / self.MU_STAR, 0.0)

    def simulate(self, n, rng):
        mu = rng.uniform(self.LO, self.HI, (n, 1))
        y1 = self.disp(mu[:, 0]) + rng.normal(0, self.SIGMA, n)
        return mu, np.c_[y1, rng.normal(size=(n, 2))]

    def _truth(self, n=20000):
        T, Y = self.simulate(n, np.random.default_rng(779))
        grid = np.linspace(self.LO, self.HI, 4001)
        dg = grid[1] - grid[0]
        var, ent = np.zeros(n), np.zeros(n)
        for i0 in range(0, n, 1000):
            lw = stats.norm.logpdf(Y[i0 : i0 + 1000, :1] - self.disp(grid)[None], scale=self.SIGMA)
            w = np.exp(lw - logsumexp(lw, axis=1, keepdims=True))
            m = w @ grid
            var[i0 : i0 + 1000] = w @ grid**2 - m**2
            dens = w / dg
            ent[i0 : i0 + 1000] = -np.sum(w * np.log(np.clip(dens, 1e-300, None)), axis=1)
        c = 1 - var.mean() / self.prior_var[0]
        mi = self.prior_entropy[0] - ent.mean()
        return {"c": np.array([c]), "c_comb": c, "mi": np.array([mi]), "verdict": [PARTIAL]}


def all_problems() -> list[Problem]:
    return [
        LinearGaussian(),
        ProductAmbiguity(),
        Categorical3("P3a", 5.0, 5.0, IDENT),
        Categorical3("P3b", 3.0, 0.6, PARTIAL),
        Threshold(),
    ]
