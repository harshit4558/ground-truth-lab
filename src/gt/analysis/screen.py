"""Screened joint rule (D-152 (2), E0c-0): the D-151 conditional-guess rule with a lower partner screen.

D-151 forms a variable's cluster from the partners whose residual correlation exceeds 0.8 (a point estimate).
In E0b the physics correlations (μ_s–m, ζ–τ) sit at |corr| 0.80–0.82, so a sentinel redraw decides whether the
cluster forms, and with it whether a JOINT certificate exists (F-48). Here the cluster is
S_j = {j} ∪ {k : |residual corr| > SCREEN}, with SCREEN = 0.6; the rest of D-151 is unchanged:
JOINT iff marginal lower CI < 0.75, the cluster combination's lower CI ≥ 0.75 and the conditional guess of j given
the true values of its partners has lower CI ≥ 0.75 (`joint.hybrid_verdict_d151`).

Why a lower screen is safe for the JOINT decision: the conditional guess, not the screen, certifies. A larger
partner set can only raise c(j | y, θ_P) and, on the validation split, the combination's c (a smallest eigenvalue over
a larger set; on the test split it is re-scored, so only approximately), so
adding a weakly correlated partner cannot create a false certificate; it can only cost power ("joint possible").
For a two-variable Gaussian posterior, c(j | y, θ_k) = 1 − (1 − c_j)(1 − ρ²): at |ρ| ≤ 0.6, JOINT needs c_j ≥ 0.61,
so what the screen decides at its own cut-off is limited to variables already near the identifiable bar.

`ScreenedGuess` is `GuessTest` plus the validation residual-correlation matrix (stored, D-152) and `recluster`,
so the same fit is scored at 0.8 (integrity against frozen results) and at the screen.
"""

from __future__ import annotations

import numpy as np

from gt.analysis import guess as G
from gt.analysis import joint as J
from gt.analysis.estimators import INCONCL

SCREEN = 0.6


class ScreenedGuess(G.GuessTest):
    """`GuessTest` with the validation residual correlations kept and the cluster cut-off changeable after fit."""

    def fit(self, Y, T):
        super().fit(Y, T)
        if self.cat:
            self.resid_corr = None
            return self
        T = T.reshape(len(T), -1)
        idx = np.random.default_rng(self.seed + 11).permutation(len(Y))  # the parent's validation split
        va = idx[: int(self.VAL_FRAC * len(Y))]
        self._rs = (self._pred(Y[va]) - T[va]) / np.sqrt(self.pv)
        D = T.shape[1]
        self.resid_corr = np.corrcoef(self._rs.T) if D > 1 else np.ones((1, 1))
        self._check(self.CORR_THR)
        return self

    def _clusters(self, thr: float) -> list:
        Rs, Rc, out = self._rs, self.resid_corr, []
        D = Rc.shape[0]
        for j in range(D):
            S = [j] + [k for k in range(D) if k != j and abs(Rc[j, k]) > thr]
            if len(S) < 2:
                out.append(None)
                continue
            M = Rs[:, S].T @ Rs[:, S] / len(Rs)
            _, V = np.linalg.eigh(M)
            out.append((S, V[:, 0]))
        return out

    def _check(self, thr: float) -> None:
        """The recomputed clusters at the parent's cut-off must equal the parent's (same split, same residuals)."""
        mine = self._clusters(thr)
        assert len(mine) == len(self.clusters)
        for a, b in zip(mine, self.clusters, strict=True):
            assert (a is None) == (b is None)
            if a is not None:
                assert a[0] == b[0] and np.allclose(np.abs(a[1]), np.abs(b[1]))

    def recluster(self, thr: float) -> ScreenedGuess:
        """Rebuild the clusters at cut-off ``thr`` (marginal guesses are unaffected)."""
        assert not self.cat
        self.clusters = self._clusters(thr)
        return self


# ---------------------------------------------------------------- verdict with a guard band (review 20, finding 3)
GUARD = 0.5


def guard_band(resid_corr, j: int, lo: float = GUARD, hi: float = SCREEN) -> bool:
    """True if some other coordinate's |residual corr| with j lies in (lo, hi]: a cluster at the screen may exist
    in truth although the estimate missed it, so a marginal verdict could contradict a joint-only truth."""
    r = np.abs(np.asarray(resid_corr, float)[j])
    return bool(any(lo < r[k] <= hi for k in range(len(r)) if k != j))


def hybrid_verdict_screen(g, pair, cond, judges, guard: bool, hi_thr: float = 0.75) -> tuple[str, str]:
    """D-151 with the screened cluster, plus two guards for a marginal lower CI < 0.75 and no certified cluster:
    a partner in the guard band (0.5, 0.6] → inconclusive ("joint possible, guard band"); a screened cluster whose
    combination's upper CI ≥ 0.75 → inconclusive ("joint possible"). The judges' own joint guard still uses 0.8 and
    cannot protect a joint-only truth at |ρ| in (0.5, 0.8)."""
    certified_pair = pair is not None and pair["c"][1] >= hi_thr
    if g[1] < hi_thr and not certified_pair:
        if guard:
            return INCONCL, "joint possible (guard band)"
        # a screened cluster whose combination may still reach 0.75 (upper CI ≥ 0.75): the judges' guard sees only
        # their 0.8 cluster, so a marginal verdict could contradict a joint-only truth (/code-review finding 1)
        if pair is not None and pair["c"][2] >= hi_thr:
            return INCONCL, "joint possible"
    return J.hybrid_verdict_d151(g, pair, cond, judges, hi_thr=hi_thr)
