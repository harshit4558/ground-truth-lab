"""Known answers for the screened joint rule (E0c-0, screen 0.6).

Truth under the screened rule: identifiable if c ≥ 0.75; joint only if the exact cluster
{j} ∪ {k : |posterior corr| > 0.6} exists, its combination has c ≥ 0.75 and c(j | y, θ_partners) ≥ 0.75;
otherwise the exact marginal verdict.

Changes against the D-151 truths (`validation_joint.verdict_d151`):
* P10 B4 (|corr| = 0.80, now inside the screen): a is **joint only** (c(a | y, b) = 0.90; no longer "either");
  b stays not identifiable (c(b | y, a) = 0.711).
* Every other round-3, P10 and P11 truth is unchanged: their exact correlations are > 0.8 or < 0.6, except P8's
  log m–log μ_s (−0.708), where both variables are identifiable (asserted in the tests).
* New P12 "screen regimes", two-variable Gaussian blocks with σ = 0.2. For a block, ρ² = c(a|y,b)·c(b|y,a) and
  c(a | y, b) = 1 − (1 − c_a)(1 − ρ²), so each block is set by (ρ, c_a):
    - C1 mid correlation, joint: |ρ| = 0.70, c_a = 0.65 → c(a|y,b) = 0.8215 (the 0.8 gate never forms it);
    - C2 at the screen: |ρ| = 0.60, c_a = 0.65 → c(a|y,b) = 0.776; JOINT and partial both count as correct for a;
    - C3 mid correlation, conditional below the bar: |ρ| = 0.70, c(a|y,b) = 0.70 → c_a = 0.412; JOINT is wrong;
    - C4 just above the screen (review 20, finding 3): |ρ| = 0.64, c_a = 0.72 → c(a|y,b) = 0.835; JOINT, and a
      partial verdict is **wrong** (tests the judges' 0.8 guard against the 0.6 definition, and the guard band);
    - C5 just below the screen: |ρ| = 0.55, c_a = 0.72 → c(a|y,b) = 0.805; truth partial.
* Tolerance band: where the exact |ρ| is in (GUARD, SCREEN] = (0.5, 0.6], c < 0.75 and c(j | y, θ_k) ≥ 0.75, JOINT is
  also accepted (j is identifiable once its partner is known; only the cut-off calls it marginal). This covers C2 a
  and C5 a. Above 0.6 there is no tolerance: a marginal verdict for a joint-only truth is wrong.
"""

from __future__ import annotations

import math

import numpy as np

from gt.analysis import validation_joint as VJ
from gt.analysis.estimators import JOINT
from gt.analysis.screen import GUARD, SCREEN

HI_THR = 0.75
SIGMA = 0.2


def block_weights(rho: float, c_a: float, sigma: float = SIGMA) -> tuple[float, float]:
    """(w_a, w_b) of y = w_a·a + w_b·b + N(0, σ²), a, b ~ N(0, 1), with posterior |corr| ρ and marginal c_a."""
    cond_a = 1 - (1 - c_a) * (1 - rho**2)
    cond_b = rho**2 / cond_a
    wa = sigma * math.sqrt(cond_a / (1 - cond_a))
    wb = sigma * math.sqrt(cond_b / (1 - cond_b))
    assert abs(wa**2 / (sigma**2 + wa**2 + wb**2) - c_a) < 1e-9
    return wa, wb


def gaussian_blocks_truth(blocks, thr: float) -> dict:
    """Exact quantities and verdicts for independent two-variable Gaussian blocks (name, w_a, w_b, σ)."""
    c, cond, comb, corr, partners, verdict, either = [], [], [], [], [], [], []
    for k, (_, wa, wb, s) in enumerate(blocks):
        w = np.array([wa, wb])
        Sig = np.eye(2) - np.outer(w, w) / (s**2 + w @ w)
        r = Sig[0, 1] / math.sqrt(Sig[0, 0] * Sig[1, 1])
        cc = w @ w / (s**2 + w @ w)
        for j in range(2):
            cj = 1 - Sig[j, j]
            cdj = w[j] ** 2 / (s**2 + w[j] ** 2)
            c.append(cj)
            cond.append(cdj)
            comb.append(cc)
            corr.append(r)
            partners.append([2 * k + 1 - j])
            cluster = abs(r) > thr and cc >= HI_THR and cj < HI_THR
            v = JOINT if cluster and cdj >= HI_THR else VJ._marginal(cj)
            verdict.append(v)
            band = GUARD < abs(r) <= thr + 1e-9 and cc >= HI_THR and cj < HI_THR and cdj >= HI_THR
            either.append((v, JOINT) if band and v != JOINT else (v,))
    return {"c": np.array(c), "cond_c": np.array(cond), "c_comb": np.array(comb), "corr": np.array(corr),
            "partners": partners, "verdict": verdict, "acceptable": either, "mi": None}  # fmt: skip


class ScreenRegimes(VJ.JointRegimes):
    """P12: three Gaussian blocks around the 0.6 screen, plus N_NOISE pure-noise columns."""

    DESIGN = (("C1 mid corr joint", 0.70, 0.65), ("C2 at screen", 0.60, 0.65), ("C3 mid corr cond 0.70", 0.70, None),
              ("C4 above screen", 0.64, 0.72), ("C5 below screen", 0.55, 0.72))  # fmt: skip

    def __init__(self):
        blocks = []
        for name, rho, c_a in self.DESIGN:
            if c_a is None:  # C3: set by c(a|y,b) = 0.70
                c_a = 1 - 0.30 / (1 - rho**2)
            blocks.append((name, *block_weights(rho, c_a), SIGMA))
        self.BLOCKS = tuple(blocks)
        super().__init__()
        self.name = "P12"
        self.description = (
            "screen regimes: 5 Gaussian blocks (C1 |ρ| 0.70 c(a|b) 0.82; C2 |ρ| 0.60 c(a|b) 0.78; "
            "C3 |ρ| 0.70 c(a|b) 0.70; C4 |ρ| 0.64 c(a|b) 0.835; C5 |ρ| 0.55 c(a|b) 0.805), 5 noise columns"
        )

    def _truth(self) -> dict:
        return gaussian_blocks_truth(self.BLOCKS, SCREEN)


def verdict_screen(prob) -> list[str]:
    """Known verdicts under the screened rule."""
    if prob.name in ("P10", "P12"):
        return list(gaussian_blocks_truth(prob.BLOCKS, SCREEN)["verdict"])
    return VJ.verdict_d151(prob)


def cond_truth(prob) -> dict:
    """{j: (exact c(j | y, θ_partners), partners)} where the exact screened cluster exists."""
    if prob.name == "P12":
        t = prob.truth
        return {j: (t["cond_c"][j], t["partners"][j]) for j in range(len(prob.var_names))}
    return VJ.cond_truth(prob)


def acceptable(prob, j: int) -> tuple[str, ...]:
    """Verdicts counted as correct under the screened rule (the tolerance band applies to P10 and P12)."""
    if prob.name in ("P10", "P12"):
        return gaussian_blocks_truth(prob.BLOCKS, SCREEN)["acceptable"][j]
    return (verdict_screen(prob)[j],)


def acceptable_d151(prob, j: int) -> tuple[str, ...]:
    """Verdicts counted as correct under D-151 (cut-off 0.8; P10 B4 a either, as in E0b-J)."""
    if prob.name == "P12":
        return (gaussian_blocks_truth(prob.BLOCKS, VJ.CORR_THR)["verdict"][j],)
    return VJ.acceptable(prob, j)
