"""Known-answer problems for estimator validation (safeguard S1, study E0b-0).

Each problem has an exactly computable posterior, so the true contraction,
best-combination contraction, mutual information (where computed) and the
correct verdict are known before any estimator is run.

* P1 linear-Gaussian, 3 continuous variables: strong / weak / absent signal.
* P2 product ambiguity log m + log μ observed (force ∝ m·μ): joint-only.
* P3a / P3b categorical (3 classes): well separated / partly overlapping.
* P4 non-smooth threshold: an object slides only if μ < μ*; above it the
  observation is flat (stick/slip-type non-smoothness).

Round 3 (E0b-0 round 3, added 2026-12-20 for the regimes E0b visited and E0b-0 did not):

* P5 bounded mix, 12 θ / 28-D y: uniform priors that are strongly, partly, nonlinearly or not at
  all informed, plus two Gaussian coordinates (catches F-20).
* P6 heteroscedastic strong: a weight-type force observation whose log-scale error depends on the
  value (the log m from force type; catches F-21).
* P7 asymmetric product: log a + log b observed with prior widths 2.3 vs 0.3 (the μ_s·μ_T and m·g
  type, F-23).
* P8 E0b-scale, 12 θ / 33-D y (added after the pre-freeze review): a context-modulated heteroscedastic mass,
  a 3-way product m·μ_s·μ_T with a narrow μ_T, an abort switch that masks a partial coordinate, a
  marginalised nuisance, a near-threshold stress coordinate (c ≈ 0.67), uniform nulls, and every continuous
  feature mixed through a random invertible matrix (features load on several θ; correlated noise).
* P9 binary relation, 33-D y (E0b-R type): the target relation is masked by a nuisance relation, there is
  an abort feature, a continuous nuisance confounds a feature, and the signal is context-modulated.

``bounds`` gives each coordinate's uniform-prior support (±inf for Gaussian priors).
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
    bounds: tuple[np.ndarray, np.ndarray] | None = None  # (lo, hi) per coordinate; ±inf = Gaussian prior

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
        self.bounds = (np.full(3, -np.inf), np.full(3, np.inf))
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
        self.bounds = (np.full(2, self.LO), np.full(2, self.HI))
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
        self.bounds = (np.array([self.LO]), np.array([self.HI]))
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


# ------------------------------------------------------------------ round 3 helpers
def _verdict_exact(c: float, joint: bool = False) -> str:
    """The verdict the rule gives on the exact contraction (no CI): used to define known verdicts."""
    if c >= 0.75:
        return IDENT
    if joint:
        return JOINT
    if c <= 0.25:
        return NOT_IDENT
    return PARTIAL


def _grid_1d(y: np.ndarray, f, lo: float, hi: float, sigma, n_grid=4001) -> tuple[np.ndarray, np.ndarray]:
    """Exact posterior variance and entropy of θ ~ U[lo, hi] given y = f(θ) + N(0, sigma(θ)²), on a grid."""
    grid = np.linspace(lo, hi, n_grid)
    dg = grid[1] - grid[0]
    sg = np.broadcast_to(np.asarray(sigma(grid) if callable(sigma) else sigma, float), grid.shape)
    var, ent = np.zeros(len(y)), np.zeros(len(y))
    for i0 in range(0, len(y), 1000):
        lw = stats.norm.logpdf(y[i0 : i0 + 1000, None] - f(grid)[None], scale=sg[None])
        w = np.exp(lw - logsumexp(lw, axis=1, keepdims=True))
        m = w @ grid
        var[i0 : i0 + 1000] = w @ grid**2 - m**2
        ent[i0 : i0 + 1000] = -np.sum(w * np.log(np.clip(w / dg, 1e-300, None)), axis=1)
    return var, ent


# ------------------------------------------------------------------ P5
class BoundedMix(Problem):
    """12 θ, 28-D y. Each informative feature depends on one θ, so marginal posteriors are exact in 1-D."""

    N_NOISE = 24
    LO = np.array([-1.0, -1.0, 0.0, -1, -1, -1, -1, -1, -np.inf, -np.inf, 0.0, 0.0])
    HI = np.array([1.0, 1.0, 2.0, 1, 1, 1, 1, 1, np.inf, np.inf, 1.0, 1.0])
    S_STRONG, S_PART, S_NL, S_GAUSS = 0.07, 0.6, 0.06, 0.35

    def __init__(self):
        names = ["u strong", "u partial", "u nonlinear"] + [f"u null{i}" for i in range(5)]
        names += ["g observed", "g null", "u null5", "u null6"]
        super().__init__(
            "P5",
            "12 θ (10 uniform, 2 Gaussian); y: θ1 + N(0,.07²), θ2 + N(0,.6²), tanh(3(θ3−1)) + N(0,.06²), "
            "θ9 + N(0,.35²), plus 24 pure-noise dims; 7 uniform coordinates uninformed",
            names,
            False,
        )
        b = np.isfinite(self.LO)
        W = np.where(b, self.HI - self.LO, 1.0)
        self.prior_var = np.where(b, W**2 / 12, 1.0)
        self.prior_entropy = np.where(b, np.log(W), 0.5 * math.log(2 * math.pi * math.e))
        self.bounds = (self.LO.copy(), self.HI.copy())
        self.truth = self._truth()

    @staticmethod
    def nl(t):
        return np.tanh(3 * (t - 1))

    def formulas(self):
        """Measurement formulas (no fitted parameters): read θ off its feature, inverting the known map."""
        return {
            0: lambda Y: Y[:, 0],
            1: lambda Y: Y[:, 1],
            2: lambda Y: 1 + np.arctanh(np.clip(Y[:, 2], -0.999, 0.999)) / 3,
            8: lambda Y: Y[:, 3],
        }

    def simulate(self, n, rng):
        b = np.isfinite(self.LO)
        T = np.where(
            b, rng.uniform(np.where(b, self.LO, 0), np.where(b, self.HI, 1), (n, 12)), rng.normal(size=(n, 12))
        )
        Y = np.c_[
            T[:, 0] + rng.normal(0, self.S_STRONG, n),
            T[:, 1] + rng.normal(0, self.S_PART, n),
            self.nl(T[:, 2]) + rng.normal(0, self.S_NL, n),
            T[:, 8] + rng.normal(0, self.S_GAUSS, n),
            rng.normal(size=(n, self.N_NOISE)),
        ]
        return T, Y

    def _truth(self, n=20000):
        T, Y = self.simulate(n, np.random.default_rng(780))
        c, mi = np.zeros(12), np.zeros(12)
        for j, col, f, sg in ((0, 0, lambda t: t, self.S_STRONG), (1, 1, lambda t: t, self.S_PART),
                              (2, 2, self.nl, self.S_NL)):  # fmt: skip
            var, ent = _grid_1d(Y[:, col], f, self.LO[j], self.HI[j], sg)
            c[j] = 1 - var.mean() / self.prior_var[j]
            mi[j] = self.prior_entropy[j] - ent.mean()
        g = 1 / (1 + self.S_GAUSS**2)  # Gaussian-Gaussian: posterior variance σ²/(1+σ²)
        c[8], mi[8] = g, -0.5 * math.log(1 - g)
        return {"c": c, "c_comb": None, "mi": mi, "verdict": [_verdict_exact(x) for x in c]}


# ------------------------------------------------------------------ P6
class Heteroscedastic(Problem):
    """Weight-type force: y = g·exp(θ) + N(0, σ²), θ = log m ~ U[log .08, log 2]. Log-scale error ∝ 1/m."""

    LO, HI, G = math.log(0.08), math.log(2.0), 9.81
    SIGMAS = (0.3, 4.0)
    N_NOISE = 18

    def __init__(self):
        super().__init__(
            "P6",
            "θ1, θ2 = log m ~ U[log .08, log 2]; y1 = 9.81·m1 + N(0, .3²) (strong), y2 = 9.81·m2 + N(0, 4²) "
            "(weak); 18 pure-noise dims",
            ["log m strong", "log m weak"],
            False,
        )
        W = self.HI - self.LO
        self.prior_var = np.full(2, W**2 / 12)
        self.prior_entropy = np.full(2, math.log(W))
        self.bounds = (np.full(2, self.LO), np.full(2, self.HI))
        self.truth = self._truth()

    def simulate(self, n, rng):
        T = rng.uniform(self.LO, self.HI, (n, 2))
        Y = np.c_[
            self.G * np.exp(T) + rng.normal(size=(n, 2)) * np.array(self.SIGMAS), rng.normal(size=(n, self.N_NOISE))
        ]
        return T, Y

    def formulas(self):
        """Physics: weight force F = m·g, so log m = log(F / g)."""
        return {j: (lambda Y, j=j: np.log(np.clip(Y[:, j], 1e-3, None) / self.G)) for j in range(2)}

    def _truth(self, n=20000):
        T, Y = self.simulate(n, np.random.default_rng(781))
        c, mi = np.zeros(2), np.zeros(2)
        for j, sg in enumerate(self.SIGMAS):
            var, ent = _grid_1d(Y[:, j], lambda t: self.G * np.exp(t), self.LO, self.HI, sg)
            c[j] = 1 - var.mean() / self.prior_var[j]
            mi[j] = self.prior_entropy[j] - ent.mean()
        return {"c": c, "c_comb": None, "mi": mi, "verdict": [_verdict_exact(x) for x in c]}


# ------------------------------------------------------------------ P7
class AsymmetricProduct(Problem):
    """log a ~ U[log .1, log 1] (wide), log b ~ U[log .85, log 1.15] (narrow); y1 = log a + log b + N(0, .05²)."""

    LO = np.array([math.log(0.1), math.log(0.85)])
    HI = np.array([math.log(1.0), math.log(1.15)])
    SIGMA = 0.05

    def __init__(self):
        super().__init__(
            "P7",
            "log a ~ U[log .1, log 1], log b ~ U[log .85, log 1.15]; y1 = log a + log b + N(0, .05²); 3 noise dims",
            ["log a (wide)", "log b (narrow)"],
            False,
        )
        W = self.HI - self.LO
        self.prior_var = W**2 / 12
        self.prior_entropy = np.log(W)
        self.bounds = (self.LO.copy(), self.HI.copy())
        self.truth = self._truth()

    def simulate(self, n, rng):
        T = rng.uniform(self.LO, self.HI, (n, 2))
        return T, np.c_[T.sum(1) + rng.normal(0, self.SIGMA, n), rng.normal(size=(n, 3))]

    def formulas(self):
        """log a = log(a·b) − typical log b (the narrow partner's prior midpoint)."""
        return {0: lambda Y: Y[:, 0] - 0.5 * (self.LO[1] + self.HI[1])}

    def _truth(self, n=20000):
        """Exact via s = a + b: a | s is uniform on [max(lo_a, s − hi_b), min(hi_a, s − lo_b)]."""
        T, Y = self.simulate(n, np.random.default_rng(782))
        (la, lb), (ha, hb) = self.LO, self.HI
        s = np.linspace(la + lb, ha + hb, 6001)[1:-1]
        a_lo, a_hi = np.maximum(la, s - hb), np.minimum(ha, s - lb)
        prior_s = np.clip(a_hi - a_lo, 1e-12, None)  # density of s ∝ length of the feasible a segment
        m_a, v_a = (a_lo + a_hi) / 2, (a_hi - a_lo) ** 2 / 12
        covs = np.zeros((n, 2, 2))
        for i0 in range(0, n, 2000):
            y = Y[i0 : i0 + 2000, :1]
            lw = np.log(prior_s) + stats.norm.logpdf(y - s, scale=self.SIGMA)
            w = np.exp(lw - logsumexp(lw, axis=1, keepdims=True))
            Ea, Eb = w @ m_a, w @ (s - m_a)
            Eaa, Ebb = w @ (m_a**2 + v_a), w @ ((s - m_a) ** 2 + v_a)
            Eab = w @ (m_a * (s - m_a) - v_a)
            covs[i0 : i0 + 2000] = np.stack(
                [np.c_[Eaa - Ea**2, Eab - Ea * Eb], np.c_[Eab - Ea * Eb, Ebb - Eb**2]], axis=1
            )
        C = covs.mean(0)
        c = 1 - np.diag(C) / self.prior_var
        S = C / np.sqrt(np.outer(self.prior_var, self.prior_var))
        ev, V = np.linalg.eigh(S)
        d = np.abs(V[:, 0])
        corr = C[0, 1] / math.sqrt(C[0, 0] * C[1, 1])
        joint = 1 - ev[0] >= 0.75 and (d >= 0.3).all() and abs(corr) > 0.8
        verdict = [_verdict_exact(c[j], joint and c[j] < 0.75) for j in range(2)]
        return {"c": c, "c_comb": 1 - ev[0], "mi": None, "verdict": verdict, "comb_dir": d, "corr": corr}


# ------------------------------------------------------------------ P8
def _mixer(n: int, seed: int) -> np.ndarray:
    """Random invertible, non-orthogonal mixing matrix (condition number ≈ 4): correlated noise dims."""
    rng = np.random.default_rng(seed)
    Q1, _ = np.linalg.qr(rng.normal(size=(n, n)))
    Q2, _ = np.linalg.qr(rng.normal(size=(n, n)))
    return Q1 @ np.diag(np.linspace(0.5, 2.0, n)) @ Q2


class E0bScale(Problem):
    """12 θ / 33-D y. Exact answers: the mixing matrix is invertible, so the posterior equals that from the
    unmixed base features; (log m, log μ_s, log μ_T) are exact on a 2-D grid over (log m, s = log μ_s + log μ_T)
    with μ_s | s uniform on a segment; the masked partial and the stress coordinate are exact on 1-D grids."""

    G = 9.81
    LO = np.array([math.log(0.06), math.log(0.12), math.log(0.82), -1, -1, 0, 0, -2, -1, 0, 1, -np.inf])
    HI = np.array([math.log(2.5), math.log(0.9), math.log(1.22), 1, 1, 1, 1, 2, 1, 3, 5, np.inf])
    S_F, S_LOG, ABORT_AT, S_P, S_R = 0.3, 0.06, 8.0, 0.25, 0.42
    N_NOISE = 27  # base continuous features: 4 informative + 27 noise = 31, mixed; + context + abort = 33

    def __init__(self):
        names = ["log m", "log μ_s", "log μ_T (narrow)", "p (masked by abort)", "r (stress, c≈0.67)"]
        names += [f"u null{i}" for i in range(6)] + ["g null"]
        super().__init__(
            "P8",
            "E0b-scale 12 θ / 33 y: κ·g·m + N(0,.3²) with observed κ ~ U[.6,1.4]; log m + log μ_s + log μ_T + "
            "N(0,.06²); abort = 1[g·m + N(0,1) > 8]; p + η/2 + N(0,.25²) (η ~ U[−1,1] nuisance) unless aborted; "
            "r + N(0,.42²); 27 noise dims; the 31 continuous features mixed by a random invertible matrix",
            names,
            False,
        )
        b = np.isfinite(self.LO)
        W = np.where(b, self.HI - self.LO, 1.0)
        self.prior_var = np.where(b, W**2 / 12, 1.0)
        self.prior_entropy = np.where(b, np.log(W), 0.5 * math.log(2 * math.pi * math.e))
        self.bounds = (self.LO.copy(), self.HI.copy())
        self.Q = _mixer(4 + self.N_NOISE, 4242)
        self.truth = self._truth()

    def _base(self, n, rng):
        b = np.isfinite(self.LO)
        T = np.where(
            b, rng.uniform(np.where(b, self.LO, 0), np.where(b, self.HI, 1), (n, 12)), rng.normal(size=(n, 12))
        )
        kappa = rng.uniform(0.6, 1.4, n)
        m = np.exp(T[:, 0])
        abort = (self.G * m + rng.normal(size=n) > self.ABORT_AT).astype(float)
        eta = rng.uniform(-1, 1, n)
        b4 = np.where(abort > 0, 0.0, T[:, 3] + 0.5 * eta + rng.normal(0, self.S_P, n))
        base = np.c_[
            kappa * self.G * m + rng.normal(0, self.S_F, n),
            T[:, 0] + T[:, 1] + T[:, 2] + rng.normal(0, self.S_LOG, n),
            b4,
            T[:, 4] + rng.normal(0, self.S_R, n),
            rng.normal(size=(n, self.N_NOISE)),
        ]
        return T, base, kappa, abort

    def simulate(self, n, rng):
        T, base, kappa, abort = self._base(n, rng)
        return T, np.c_[base @ self.Q.T, kappa, abort]

    def _truth(self, n=6000):
        T, base, kappa, abort = self._base(n, np.random.default_rng(783))
        lm = np.linspace(self.LO[0], self.HI[0], 1500)
        (l1, l2), (h1, h2) = self.LO[1:3], self.HI[1:3]
        s = np.linspace(l1 + l2, h1 + h2, 500)
        a_lo, a_hi = np.maximum(l1, s - h2), np.minimum(h1, s - l2)
        log_ps = np.log(np.clip(a_hi - a_lo, 1e-12, None))
        m1, v1 = (a_lo + a_hi) / 2, (a_hi - a_lo) ** 2 / 12  # μ_s | s
        p_ab = stats.norm.cdf(self.G * np.exp(lm) - self.ABORT_AT)
        mom = np.zeros((n, 9))  # E[x], E[y], E[z], E[x²], E[y²], E[z²], E[xy], E[xz], E[yz]
        for i in range(n):
            l1v = stats.norm.logpdf(base[i, 0] - kappa[i] * self.G * np.exp(lm), scale=self.S_F)
            l1v += np.log(np.clip(p_ab if abort[i] else 1 - p_ab, 1e-300, None))
            lw = l1v[:, None] + log_ps[None] + stats.norm.logpdf(base[i, 1] - lm[:, None] - s[None], scale=self.S_LOG)
            w = np.exp(lw - logsumexp(lw))
            wx, ws = w.sum(1), w.sum(0)
            ey, eyy = ws @ m1, ws @ (m1**2 + v1)
            ez, ezz = ws @ (s - m1), ws @ ((s - m1) ** 2 + v1)
            eyz = ws @ (m1 * (s - m1) - v1)
            mom[i] = [wx @ lm, ey, ez, wx @ lm**2, eyy, ezz, lm @ w @ m1, lm @ w @ (s - m1), eyz]
        E1, E2 = mom[:, :3], mom[:, 3:6]
        C = np.zeros((3, 3))
        C[np.diag_indices(3)] = (E2 - E1**2).mean(0)
        for (a, b_), col in (((0, 1), 6), ((0, 2), 7), ((1, 2), 8)):
            C[a, b_] = C[b_, a] = (mom[:, col] - E1[:, a] * E1[:, b_]).mean(0)
        c = np.zeros(12)
        c[:3] = 1 - np.diag(C) / self.prior_var[:3]
        # masked partial p: prior when aborted; else likelihood with η/2 ~ U[−.5, .5] marginalised
        ok = abort == 0
        f = lambda t: t  # noqa: E731
        grid = np.linspace(-1, 1, 4001)
        var_p = np.full(n, self.prior_var[3])
        y4 = base[ok, 2]
        lik = stats.norm.cdf((y4[:, None] - grid + 0.5) / self.S_P) - stats.norm.cdf(
            (y4[:, None] - grid - 0.5) / self.S_P
        )
        w = lik / lik.sum(1, keepdims=True)
        mp = w @ grid
        var_p[ok] = w @ grid**2 - mp**2
        c[3] = 1 - var_p.mean() / self.prior_var[3]
        vr, _ = _grid_1d(base[:, 3], f, -1.0, 1.0, self.S_R)
        c[4] = 1 - vr.mean() / self.prior_var[4]
        # exact verdicts with the cluster joint rule on the exact mean covariance
        corr = C / np.sqrt(np.outer(np.diag(C), np.diag(C)))
        verdict = [_verdict_exact(x) for x in c]
        for j in range(3):
            S = [j] + [k for k in range(3) if k != j and abs(corr[j, k]) > 0.8]
            if len(S) >= 2 and c[j] < 0.75:
                sd = np.sqrt(self.prior_var[S])
                ev, V = np.linalg.eigh(C[np.ix_(S, S)] / np.outer(sd, sd))
                d = np.abs(V[:, 0])
                if 1 - ev[0] >= 0.75 and d[0] >= 0.3 and (d >= 0.3).sum() >= 2:
                    verdict[j] = JOINT
        return {"c": c, "c_comb": None, "mi": None, "verdict": verdict, "corr3": corr, "abort_rate": abort.mean()}


# ------------------------------------------------------------------ P9
class BinaryRelation(Problem):
    """Binary target z (attached-type), masked by nuisance z2 (pinned-type); 33-D y. Exact by enumerating z2
    and integrating the Gaussian nuisance u analytically."""

    P_ABORT = {(0, 0): 0.05, (1, 0): 0.35, (0, 1): 0.85, (1, 1): 0.85}  # P(abort | z, z2)
    A1, A4 = 3.5, 1.5  # signal gains: f1 (context-modulated, masked when z2 = 1) and f4 (confounded by u)
    N_NOISE = 27

    def __init__(self):
        super().__init__(
            "P9",
            "z, z2 ~ Bern(.5), u ~ N(0,1), κ ~ U[.5,1.5] observed; abort ~ Bern(P(z,z2)); f1 = 3.5κ·z·(1−z2) + N(0,1); "
            "f2 = 1.2·z2 + N(0,1); f3 = u + N(0,.6²); f4 = 1.5z + u + N(0,1); 27 noise dims; 31 continuous mixed",
            ["z (target)"],
            True,
        )
        self.prior_p = np.array([0.5, 0.5])
        self.Q = _mixer(4 + self.N_NOISE, 4343)
        self.truth = self._truth()

    def _base(self, n, rng):
        z, z2 = rng.integers(0, 2, n), rng.integers(0, 2, n)
        u, kappa = rng.normal(size=n), rng.uniform(0.5, 1.5, n)
        pa = np.array([self.P_ABORT[(a, b)] for a, b in zip(z, z2, strict=True)])
        abort = (rng.random(n) < pa).astype(float)
        base = np.c_[
            self.A1 * kappa * z * (1 - z2) + rng.normal(size=n),
            1.2 * z2 + rng.normal(size=n),
            u + rng.normal(0, 0.6, n),
            self.A4 * z + u + rng.normal(size=n),
            rng.normal(size=(n, self.N_NOISE)),
        ]
        return z, base, kappa, abort

    def simulate(self, n, rng):
        z, base, kappa, abort = self._base(n, rng)
        return z, np.c_[base @ self.Q.T, kappa, abort]

    def exact_posterior(self, base, kappa, abort):
        cov34 = np.array([[1 + 0.36, 1.0], [1.0, 2.0]])  # (f3, f4) | z: mean (0, A4·z)
        lp = np.zeros((len(base), 2))
        for zv in (0, 1):
            terms = []
            for z2 in (0, 1):
                pa = self.P_ABORT[(zv, z2)]
                t = np.log(np.where(abort > 0, pa, 1 - pa)) + np.log(0.5)
                t += stats.norm.logpdf(base[:, 0] - self.A1 * kappa * zv * (1 - z2))
                t += stats.norm.logpdf(base[:, 1] - 1.2 * z2)
                terms.append(t)
            lp[:, zv] = logsumexp(np.stack(terms), axis=0) + np.log(0.5)
            lp[:, zv] += stats.multivariate_normal(mean=[0.0, self.A4 * zv], cov=cov34).logpdf(base[:, 2:4])
        return np.exp(lp - logsumexp(lp, axis=1, keepdims=True))

    def _truth(self, n=400000):
        z, base, kappa, abort = self._base(n, np.random.default_rng(784))
        p = self.exact_posterior(base, kappa, abort)
        g0 = 1 - np.sum(self.prior_p**2)
        c = 1 - (1 - np.sum(p**2, 1)).mean() / g0
        mi = math.log(2) + np.mean(np.log(p[np.arange(n), z]))
        return {"c": np.array([c]), "c_comb": None, "mi": np.array([mi]), "verdict": [_verdict_exact(c)]}


def all_problems() -> list[Problem]:
    return [
        LinearGaussian(),
        ProductAmbiguity(),
        Categorical3("P3a", 5.0, 5.0, IDENT),
        Categorical3("P3b", 3.0, 0.6, PARTIAL),
        Threshold(),
    ]


def round3_problems() -> list[Problem]:
    """Round 3 runs every round-1/2 problem again plus P5–P9."""
    return all_problems() + [BoundedMix(), Heteroscedastic(), AsymmetricProduct(), E0bScale(), BinaryRelation()]
