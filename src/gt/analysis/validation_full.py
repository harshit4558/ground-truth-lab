"""Known answers for the full-conditional joint rule (E0c-1).

Truths: the exact marginal verdict from c(j | y), and separately whether c(j | y, θ_-j) ≥ 0.75.

New P13 "multi-way products": sums over 3 or 5 variables, where every pairwise posterior correlation is only
−1/(n−1)-like (≈ −0.5 or −0.25), so rules that form clusters from pairwise correlations miss them.
 - M1 three-way, Gaussian, c(j | rest) = 0.90: joint;
 - M2 three-way, Gaussian, c(j | rest) = 0.70: a certificate is wrong;
 - M3 five-way, Gaussian, c(j | rest) = 0.85: joint;
 - M4 three-way, uniform priors on [−1, 1], noise σ = 0.2: joint (bounded, non-Gaussian).

New P14 "nonlinear products" (review 22, finding 2): the raw force 9.81·m·μ_s·μ_T + N(0, 0.1²) with E0b's priors, and
y = a·b + N(0, 0.1²) with Gaussian a, b. The other joint problems are linear in θ, which a
quadratic ridge nearly solves.
"""

from __future__ import annotations

import math

import numpy as np

from gt.analysis import validation_joint as VJ
from gt.analysis.estimators import JOINT
from gt.analysis.validation_problems import Problem

HI_THR = 0.75


class MultiWay(Problem):
    BLOCKS = (("M1 3-way", 3, 0.90, "n"), ("M2 3-way cond 0.70", 3, 0.70, "n"),
              ("M3 5-way", 5, 0.85, "n"), ("M4 3-way uniform", 3, 0.2, "u"))  # fmt: skip
    N_NOISE = 5

    def __init__(self):
        names = [f"{b}: {i}" for b, n, *_ in self.BLOCKS for i in range(n)]
        super().__init__("P13", "multi-way sums: 3-way c(j|rest) 0.90; 3-way 0.70; 5-way 0.85; 3-way uniform "
                         "[-1,1] σ 0.2; 5 noise columns", names, False)  # fmt: skip
        self.kind = [k for _, n, _, k in self.BLOCKS for _ in range(n)]
        u = np.array([k == "u" for k in self.kind])
        self.u = u
        self.prior_var = np.where(u, 4 / 12, 1.0)
        self.prior_entropy = np.where(u, math.log(2.0), 0.5 * math.log(2 * math.pi * math.e))
        self.bounds = (np.where(u, -1.0, -np.inf), np.where(u, 1.0, np.inf))
        self.truth = self._truth()

    def sigma(self, b) -> float:
        """Noise SD of the block's unit-weight sum: Gaussian blocks from c(j | rest) = 1/(1 + σ²)."""
        return b[2] if b[3] == "u" else math.sqrt(1 / b[2] - 1)

    def simulate(self, n, rng):
        D = len(self.kind)
        T = np.where(self.u, rng.uniform(-1, 1, (n, D)), rng.normal(size=(n, D)))
        ys, i = [], 0
        for b in self.BLOCKS:
            ys.append(T[:, i : i + b[1]].sum(1) + rng.normal(0, self.sigma(b), n))
            i += b[1]
        return T, np.c_[np.stack(ys, 1), rng.normal(size=(n, self.N_NOISE))]

    def _truth(self) -> dict:
        c, cond = [], []
        for b in self.BLOCKS:
            n, s = b[1], self.sigma(b)
            if b[3] == "n":
                cj, cd = 1 / (n + s * s), 1 / (1 + s * s)
            else:
                cj, cd = _uniform_sum_c(n, s), VJ._cond_uniform(-1.0, 1.0, s, seed=906)
            c += [cj] * n
            cond += [cd] * n
        verdict = [JOINT if a < HI_THR <= f else VJ._marginal(a) for a, f in zip(c, cond, strict=True)]
        return {"c": np.array(c), "cond_full": np.array(cond), "verdict": verdict, "c_comb": None, "mi": None}


def _uniform_sum_c(n: int, sigma: float, h: float = 0.005) -> float:
    """Exact c of one U[−1, 1] variable given the sum of n such variables + N(0, σ²), by discrete convolution."""
    m = int(round(1 / h))
    box = np.ones(2 * m + 1)
    box[[0, -1]] = 0.5
    box /= box.sum()
    k = int(round(6 * sigma / h))
    rest = np.exp(-0.5 * (np.arange(-k, k + 1) * h / sigma) ** 2)
    rest /= rest.sum()
    for _ in range(n - 1):
        rest = np.convolve(rest, box)
    x = np.arange(-m, m + 1) * h
    p0, p1, p2 = (np.convolve(rest, box * x**q) for q in (0, 1, 2))
    ok = p0 > 1e-14
    var = (p2[ok] - p1[ok] ** 2 / p0[ok]).sum()
    return float(1 - var / (4 / 12))


def full_truth(prob) -> np.ndarray | None:
    """Exact c(j | y, θ_-j) per variable (None for categorical problems)."""
    if prob.categorical:
        return None
    if prob.name in ("P13", "P14"):
        return prob.truth["cond_full"]
    if prob.name in ("P10", "P12"):  # independent two-variable blocks: the rest is the block partner
        return np.asarray(prob.truth["cond_c"], float)
    c = np.atleast_1d(prob.truth["c"]).astype(float).copy()
    if prob.name in ("P2", "P7", "P11"):
        for j, (cc, _) in VJ.cond_truth(prob).items():
            c[j] = cc
    if prob.name == "P8":  # μ_s, μ_T: seen through the 3-way sum with N(0, S_LOG²) once the others are known
        for j in (1, 2):
            c[j] = VJ._cond_uniform(prob.LO[j], prob.HI[j], prob.S_LOG, seed=907 + j)
        # log m: identifiable marginally, so its conditional never decides a verdict; keep the marginal as a bound
    return c  # P1, P4, P5, P6: posteriors factorise, so conditioning changes nothing


class Nonlinear(Problem):
    N_NOISE, SF = 20, 0.1

    def __init__(self):
        super().__init__("P14", "raw force 9.81·m·μ_s·μ_T + N(0, .1²), E0b priors; a·b + N(0, .1²); 20 noise columns",
                         ["log m", "log μ_s", "log μ_T", "a", "b"], False)  # fmt: skip
        lo = [math.log(0.05), math.log(0.1), math.log(0.8), -np.inf, -np.inf]
        hi = [math.log(1.5), math.log(0.8), math.log(1.2), np.inf, np.inf]
        self.bounds = (np.array(lo), np.array(hi))
        W = np.r_[self.bounds[1][:3] - self.bounds[0][:3], 1.0, 1.0]
        self.prior_var = np.r_[W[:3] ** 2 / 12, 1.0, 1.0]
        self.prior_entropy = np.r_[np.log(W[:3]), np.full(2, 0.5 * math.log(2 * math.pi * math.e))]
        self.truth = self._truth()

    def _signal(self, T):
        return 9.81 * np.exp(T[:, :3].sum(1)), T[:, 3] * T[:, 4]

    def simulate(self, n, rng):
        T = np.c_[rng.uniform(self.bounds[0][:3], self.bounds[1][:3], (n, 3)), rng.normal(size=(n, 2))]
        f, ab = self._signal(T)
        ys = np.c_[f + rng.normal(0, self.SF, n), ab + rng.normal(0, self.SF, n)]
        return T, np.c_[ys, rng.normal(size=(n, self.N_NOISE))]

    def _truth(self, n=2_000_000, n_bins=2000):
        """Marginal: Var(E[θ | y1]) by quantile bins (each θ depends on one scalar feature). Conditional: 1-D grids
        for the force block; Gaussian closed form E[1 − b²/(b² + σ²)] for a given b."""
        T, Y = self.simulate(n, np.random.default_rng(908))
        c = np.zeros(5)
        for j in range(5):
            y = Y[:, 0 if j < 3 else 1]
            q = np.searchsorted(np.quantile(y, np.linspace(0, 1, n_bins + 1)[1:-1]), y)
            cnt = np.bincount(q, minlength=n_bins)
            m1, m2 = np.bincount(q, T[:, j]) / cnt, np.bincount(q, T[:, j] ** 2) / cnt
            c[j] = 1 - np.average((m2 - m1**2) * cnt / (cnt - 1), weights=cnt) / self.prior_var[j]
        cond, k = np.zeros(5), 20_000
        for j in range(3):
            g = np.linspace(self.bounds[0][j], self.bounds[1][j], 1001)
            rest = 9.81 * np.exp(T[:k, :3].sum(1) - T[:k, j])
            v = np.zeros(k)
            for i in range(0, k, 2000):
                lw = -0.5 * ((Y[i : i + 2000, :1] - rest[i : i + 2000, None] * np.exp(g)[None]) / self.SF) ** 2
                w = np.exp(lw - lw.max(1, keepdims=True))
                w /= w.sum(1, keepdims=True)
                v[i : i + 2000] = w @ g**2 - (w @ g) ** 2
            cond[j] = 1 - v.mean() / self.prior_var[j]
        cond[3] = cond[4] = float(np.mean(T[:, 4] ** 2 / (T[:, 4] ** 2 + self.SF**2)))
        verdict = [JOINT if a < HI_THR <= f else VJ._marginal(a) for a, f in zip(c, cond, strict=True)]
        return {"c": c, "cond_full": cond, "verdict": verdict, "c_comb": None, "mi": None}


def marginal_truth(prob) -> list[str]:
    """Exact verdict on c(j | y) alone."""
    if prob.categorical:
        return list(prob.truth["verdict"])
    return [VJ._marginal(a) for a in np.atleast_1d(prob.truth["c"]).astype(float)]


def joint_truth(prob) -> list[bool]:
    """Whether c(j | y, θ_-j) ≥ 0.75 exactly (single-variable and categorical problems: marginal only)."""
    return [False] if prob.categorical else [bool(f >= HI_THR) for f in full_truth(prob)]
