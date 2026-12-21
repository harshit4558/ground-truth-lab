"""Joint-only rule by conditional guess (D-151; replaces the guess-side loading cut-off of D-142, F-44).

A variable j is **joint only** if
  * its marginal guess lower CI is < 0.75 (not identifiable alone),
  * the cluster combination's lower CI is ≥ 0.75 (as in D-142: the cluster is {j} ∪ {k : |residual corr| > 0.8}),
  * a guess of j from (y, true values of its cluster partners) has lower CI ≥ 0.75:
    j is identifiable **once its partners are known**.

The conditional guess is a regression of θ_j on (y, θ_partners), so its contraction is a lower bound on
c(j | y, θ_partners) = 1 − E[Var(θ_j | y, θ_partners)] / Var(θ_j), exactly as the marginal guess bounds c(j | y).
No loading cut-off is used. If the cluster combination is certified (lower CI ≥ 0.75) but the conditional guess is not,
the verdict is **inconclusive ("joint possible")**: a failed lower bound does not show c(j | y, θ_partners) < 0.75
(/code-review finding). Otherwise the rest of the D-142 hybrid rule is unchanged (`guess.hybrid_verdict`, no pair).
"""

from __future__ import annotations

import numpy as np

from gt.analysis import guess as G
from gt.analysis.estimators import IDENT, INCONCL, JOINT

HI_THR = 0.75


def conditional_guess(Ytr, Ttr, Yte, Tte, j: int, partners, prior_var, lo=None, hi=None, seed: int = 0,
                      robust: bool = False, formulas: dict | None = None) -> tuple:  # fmt: skip
    """Guessing-test contraction (est, lo, hi) of θ_j from (y, θ_partners); same predictors and selection as
    `GuessTest` (ridge2, mlp and, if given, j's physics formula on the y columns; 90/10 validation split), scored on
    the test rows with a bootstrap CI. Returns ((est, lo, hi), chosen predictor)."""
    P = list(partners)
    assert j not in P and P, (j, P)
    Xtr, Xte = np.c_[Ytr, Ttr[:, P]], np.c_[Yte, Tte[:, P]]
    lo_j = None if lo is None else np.asarray(lo, float)[[j]]
    hi_j = None if hi is None else np.asarray(hi, float)[[j]]
    ny = Ytr.shape[1]
    fm = None
    if formulas and j in formulas:
        f = formulas[j]
        fm = {0: lambda X, f=f: f(X[:, :ny])}  # the marginal formula, reading only the y columns
    gt = G.GuessTest(np.asarray(prior_var, float)[[j]], lo_j, hi_j, formulas=fm, seed=seed + 300 + j, robust=robust)
    g = gt.fit(Xtr, Ttr[:, [j]]).score(Xte, Tte[:, [j]], seed=seed + 300 + j)
    return tuple(float(x) for x in g.c[0]), g.chosen[0]


def hybrid_verdict_d151(g, pair, cond, judges, hi_thr: float = HI_THR) -> tuple[str, str]:
    """D-142 hybrid verdict with the D-151 joint-only rule.

    ``g``: marginal guess (est, lo, hi). ``pair``: the guess cluster {"members", "c", "w"} or None.
    ``cond``: conditional guess (est, lo, hi) of j given its cluster partners, or None when there is no pair.
    """
    if g[1] >= hi_thr:
        return IDENT, ""
    if pair is not None and pair["c"][1] >= hi_thr:
        if cond is not None and cond[1] >= hi_thr:
            return JOINT, ""
        return INCONCL, "joint possible"
    return G.hybrid_verdict(g, None, judges, hi_thr=hi_thr)


def needs_conditional(g, pair, hi_thr: float = HI_THR) -> bool:
    """The conditional guess can change the verdict only here (saves fits)."""
    return g[1] < hi_thr and pair is not None and pair["c"][1] >= hi_thr
