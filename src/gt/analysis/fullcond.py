"""Cut-off-free joint rule (D-154 B, E0c-1): two separate answers per variable.

1. **Marginal verdict**, a statement about c(j | y) only: identifiable, partial, not identifiable or inconclusive
   (D-142: guess lower bound plus calibrated judges; no joint guard, because it makes no joint claim).
2. **Joint certificate**, shown or not shown: a guess of j from (y, the true values of **all other** estimated
   variables) has lower CI ≥ 0.75. The guess only bounds c(j | y, θ_-j) from below, so "not shown" never means
   "not joint" (review 22, finding 1).

No cluster, no correlation screen, no guard band. For a **Gaussian** posterior with precision P,
Var(θ_j | y, θ_-j) = 1/P_jj is also the posterior variance of θ_j + Σ_k (P_jk / P_jj) θ_k, so the certificate then
says that a combination with unit loading on j is known to within 25% of j's prior variance. For other posteriors it
means only what it says: j is identifiable once every other variable is known. Priors are independent across
variables, so θ_-j alone says nothing about θ_j.
"""

from __future__ import annotations

from gt.analysis import guess as G
from gt.analysis import joint as J

HI_THR = 0.75


def full_conditional(Ytr, Ttr, Yte, Tte, j: int, real, prior_var, lo=None, hi=None, seed: int = 0,
                     robust: bool = True, formulas: dict | None = None) -> tuple | None:  # fmt: skip
    """Conditional guess (est, lo, hi) of θ_j from (y, θ_k for every k in ``real`` except j); None if j is alone."""
    P = [k for k in real if k != j]
    if not P:
        return None
    return J.conditional_guess(Ytr, Ttr, Yte, Tte, j, P, prior_var, lo, hi, seed=seed, robust=robust,
                               formulas=formulas)[0]  # fmt: skip


def certificate(g, full, hi_thr: float = HI_THR) -> str:
    """'IDENT', 'JOINT' or '' (no certificate)."""
    if g[1] >= hi_thr:
        return "IDENT"
    return "JOINT" if full is not None and full[1] >= hi_thr else ""


def marginal_verdict(g, judges, hi_thr: float = HI_THR) -> tuple[str, str]:
    """The D-142 verdict on c(j | y) alone (no pair, and the judges' joint guard switched off)."""
    return G.hybrid_verdict(g, None, [{**j, "joint": None} for j in judges], hi_thr=hi_thr)
