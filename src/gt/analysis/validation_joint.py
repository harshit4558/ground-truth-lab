"""Known answers for the D-151 joint-only rule (conditional guess).

* Exact conditional contractions c(j | y, θ_partners) for the round-3 problems with a cluster (P2, P7).
* P10 "joint regimes": three independent Gaussian blocks, each seen through one noisy linear observation, built
  so that the old loading rule and the conditional rule are tested where they matter:
    - B1 knife-edge (the ζ–τ type, F-44): a loads exactly 0.30 on the identifiable combination; c(a | y, b) = 0.90;
    - B2 low loading (0.15) but c(a | y, b) = 0.90: joint only under D-151, not under the loading rule;
    - B3 loading 0.33 but c(a | y, b) = 0.70 < 0.75: not joint under D-151, joint under the loading rule;
    - B4 cluster cut-off: c(a | y, b) = 0.90 but the exact |corr| is 0.80, on the cluster rule's own cut-off (the
      knife-edge D-151 keeps, review 17 finding 2). For a, JOINT and the marginal verdict (partial, c = 0.72) both
      count as correct; b (c 0.20, c(b | y, a) = 0.711) is not identifiable.
* P11 "narrow partner, below threshold": P7 with σ = 0.06, so c(log b | y, log a) ≈ 0.70 < 0.75 (bounded priors):
  a false JOINT for log b would be wrong (review 17 finding 3).
  Prior N(0, 1) per coordinate, so every quantity is closed form: for a block with weights w and noise σ,
  Σ = I − wwᵀ/(σ² + |w|²); c_j = w_j²/(σ² + |w|²); c(j | y, θ_k) = w_j²/(σ² + w_j²); the combination's c is
  |w|²/(σ² + |w|²) along w/|w|.

Truth under D-151: identifiable if c ≥ 0.75; joint only if the exact cluster ({j} ∪ {k: |corr| > 0.8}) exists, its
combination has c ≥ 0.75 and c(j | y, θ_partners) ≥ 0.75; otherwise the exact marginal verdict.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats
from scipy.special import logsumexp

from gt.analysis.estimators import IDENT, JOINT, NOT_IDENT, PARTIAL
from gt.analysis.validation_problems import AsymmetricProduct, Problem

HI_THR, CORR_THR, LOAD_THR = 0.75, 0.8, 0.3


def _marginal(c: float) -> str:
    if c >= HI_THR:
        return IDENT
    return NOT_IDENT if c <= 0.25 else PARTIAL


def _cond_uniform(lo: float, hi: float, sigma: float, n: int = 20000, seed: int = 0, n_grid: int = 4001) -> float:
    """Exact c of θ ~ U[lo, hi] given z = θ + N(0, σ²) (z = y − partner contribution), by grid quadrature."""
    rng = np.random.default_rng(seed)
    th = rng.uniform(lo, hi, n)
    z = th + rng.normal(0, sigma, n)
    grid = np.linspace(lo, hi, n_grid)
    var = np.zeros(n)
    for i0 in range(0, n, 2000):
        lw = stats.norm.logpdf(z[i0 : i0 + 2000, None] - grid[None], scale=sigma)
        w = np.exp(lw - logsumexp(lw, axis=1, keepdims=True))
        m = w @ grid
        var[i0 : i0 + 2000] = w @ grid**2 - m**2
    return float(1 - var.mean() / ((hi - lo) ** 2 / 12))


def cond_truth(prob) -> dict:
    """{j: (exact c(j | y, θ_partners), partners)} for the variables whose exact cluster exists; {} otherwise."""
    if prob.name == "P2":  # y1 = a + b + g + N(0, .05²); partner known → a seen with N(0, .05²)
        c = _cond_uniform(prob.LO, prob.HI, prob.SIGMA, seed=901)
        return {0: (c, [1]), 1: (c, [0])}
    if prob.name == "P7":
        (la, lb), (ha, hb) = prob.LO, prob.HI
        return {0: (_cond_uniform(la, ha, prob.SIGMA, seed=902), [1]),
                1: (_cond_uniform(lb, hb, prob.SIGMA, seed=903), [0])}  # fmt: skip
    if prob.name == "P10":
        return {j: (prob.truth["cond_c"][j], prob.truth["partners"][j]) for j in range(len(prob.var_names))}
    if prob.name == "P11":
        (la, lb), (ha, hb) = prob.LO, prob.HI
        return {0: (_cond_uniform(la, ha, prob.SIGMA, seed=904), [1]),
                1: (_cond_uniform(lb, hb, prob.SIGMA, seed=905), [0])}  # fmt: skip
    return {}


def verdict_d151(prob) -> list[str]:
    """Known verdicts under the D-151 definition. Equal to the round-3 truths except P7 log b (narrow): c = 0.058 but
    c(b | y, log a) = 0.769 ≥ 0.75, so it is *joint only* under D-151 (round 3: not identifiable; loading 0.13)."""
    t = prob.truth
    c = np.atleast_1d(t["c"]).astype(float)
    if prob.name == "P10":
        return list(t["verdict"])
    ct = cond_truth(prob)
    out = list(t["verdict"])
    if prob.name == "P2":  # exact cluster {a, b} (posterior corr ≈ −1), combination c = 0.998
        out = [JOINT if ct[j][0] >= HI_THR else _marginal(c[j]) for j in range(2)]
    elif prob.name in ("P7", "P11"):  # exact corr −0.859 (P7), combination c ≥ 0.99
        assert abs(t["corr"]) > CORR_THR and t["c_comb"] >= HI_THR
        out = [_marginal(c[j]) if c[j] >= HI_THR or ct[j][0] < HI_THR else JOINT for j in range(2)]
    return out


class JointRegimes(Problem):
    """P10: three Gaussian blocks (a_k, b_k), y_k = w_k·(a_k, b_k) + N(0, σ_k²), plus N_NOISE pure-noise columns."""

    BLOCKS = (  # (name, w_a, w_b, σ); designed values in the module docstring
        ("B1 knife-edge", 0.30, math.sqrt(1 - 0.09), 0.10),
        ("B2 low loading", 0.15, math.sqrt(1 - 0.0225), 0.05),
        ("B3 cond 0.70", 0.2 * math.sqrt(0.7 / 0.3), 0.2 * math.sqrt(19.0), 0.20),
        ("B4 corr 0.80", 0.2 * 3.0, 0.2 * math.sqrt(0.64 / 0.9 / (1 - 0.64 / 0.9)), 0.20),
    )
    EITHER = {6: (JOINT, PARTIAL)}  # B4 a: at the cluster cut-off both verdicts are correct
    N_NOISE = 5

    def __init__(self):
        names = []
        for b, *_ in self.BLOCKS:
            names += [f"{b}: a", f"{b}: b"]
        super().__init__(
            "P10",
            "joint regimes: 4 Gaussian blocks y_k = w_k·θ_k + N(0, σ_k²) (B1 loading 0.30, B2 loading 0.15, "
            "B3 c(a|b) = 0.70, B4 |corr| = 0.80 with c(a|b) = 0.90), 5 noise columns",
            names,
            False,
        )
        D = 2 * len(self.BLOCKS)
        self.prior_var = np.ones(D)
        self.prior_entropy = np.full(D, 0.5 * math.log(2 * math.pi * math.e))
        self.bounds = (np.full(D, -np.inf), np.full(D, np.inf))
        self.truth = self._truth()

    def simulate(self, n, rng):
        T = rng.normal(size=(n, 2 * len(self.BLOCKS)))
        ys = [wa * T[:, 2 * k] + wb * T[:, 2 * k + 1] + rng.normal(0, s, n)
              for k, (_, wa, wb, s) in enumerate(self.BLOCKS)]  # fmt: skip
        return T, np.c_[np.stack(ys, 1), rng.normal(size=(n, self.N_NOISE))]

    def _truth(self) -> dict:
        c, cond, comb, corr, load, partners, verdict, verdict_old = [], [], [], [], [], [], [], []
        for k, (_, wa, wb, s) in enumerate(self.BLOCKS):
            w = np.array([wa, wb])
            Sig = np.eye(2) - np.outer(w, w) / (s**2 + w @ w)
            r = Sig[0, 1] / math.sqrt(Sig[0, 0] * Sig[1, 1])
            cc = w @ w / (s**2 + w @ w)
            d = np.abs(w) / np.linalg.norm(w)
            for j in range(2):
                cj = 1 - Sig[j, j]
                cdj = w[j] ** 2 / (s**2 + w[j] ** 2)
                c.append(cj)
                cond.append(cdj)
                comb.append(cc)
                corr.append(r)
                load.append(d[j])
                partners.append([2 * k + 1 - j])
                cluster = abs(r) > CORR_THR and cc >= HI_THR and cj < HI_THR
                verdict.append(JOINT if cluster and cdj >= HI_THR else _marginal(cj))
                lt = LOAD_THR - 1e-9  # B1's designed loading is exactly 0.30
                verdict_old.append(JOINT if cluster and d[j] >= lt and d[1 - j] >= lt else _marginal(cj))
        return {"c": np.array(c), "cond_c": np.array(cond), "c_comb": np.array(comb), "corr": np.array(corr),
                "loading": np.array(load), "partners": partners, "verdict": verdict, "verdict_old": verdict_old,
                "mi": None}  # fmt: skip


class NarrowPartner(AsymmetricProduct):
    """P11: P7 with σ = 0.06; the narrow partner's conditional c falls just below 0.75 (bounded priors)."""

    SIGMA = 0.06

    def __init__(self):
        super().__init__()
        self.name = "P11"
        self.description = self.description.replace("N(0, .05²)", "N(0, .06²)")


def acceptable(prob, j: int) -> tuple[str, ...]:
    """Verdicts counted as correct for variable j (a tuple; usually one verdict)."""
    if prob.name == "P10" and j in JointRegimes.EITHER:
        return JointRegimes.EITHER[j]
    return (verdict_d151(prob)[j],)
