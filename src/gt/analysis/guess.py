"""The guessing test: calibration-free lower bounds on identifiability (D-142).

Law of total variance: Var(θ) = E[Var(θ | y)] + Var(E[θ | y]), so posterior contraction
c = 1 − E[Var(θ|y)] / Var(θ) is the share of θ's variance explained by the posterior mean. The posterior
mean minimises expected squared error, so for **any** predictor f, E[(θ − f(y))²] ≥ E[Var(θ|y)] and

    c_lb = 1 − MSE_test(f) / Var_prior(θ)  ≤  c   (in expectation).

For a categorical θ, the Brier score of any probability forecast q(y) is at least the expected Gini impurity
of the true posterior (Brier is a proper scoring rule), so 1 − Brier / Gini_prior lower-bounds the Gini
contraction.

The bound needs no calibration: it can only understate learnability. Selection (which predictor, which
combination direction) is made on a validation split of the training data, never on test data, so the
held-out estimate keeps its lower-bound property; sampling error is a bootstrap CI over test rows.

Predictors: ``ridge2`` (ridge on [1, y, y² − 1]), ``mlp`` (2×64 tanh network, squared loss / softmax), and
optional **formula guessers**: physics formulas f(y) with no fitted parameters (e.g. log m = log(F / g)),
clipped to the prior support. Formula results are also reported on their own, for explainability.

``robust=True`` (D-148, F-38) guards the fitted predictors against heavy-tailed summaries: standardised inputs
are clamped to the per-column range seen in training, and continuous predictions are clipped to the training
targets' range. Both are fixed functions of the training data, so the lower-bound property is unchanged. The
default (False) reproduces the frozen E0b v2 / E0b-T results exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import nnls
from scipy.special import logsumexp

from gt.analysis.estimators import _MLP, bootstrap_ci


# ---------------------------------------------------------------- predictors
def _std(Y):
    return Y.mean(0), Y.std(0) + 1e-12


class _Robust:
    """Input clamping and output clipping fitted on the training rows (``robust=True``; F-38)."""

    def _fit_bounds(self, Z, T, categorical=False):
        self.zl, self.zh = (Z.min(0), Z.max(0)) if self.robust else (None, None)
        self.tl, self.th = (T.min(0), T.max(0)) if self.robust and not categorical else (None, None)

    def _clamp(self, Z):
        return Z if self.zl is None else np.clip(Z, self.zl, self.zh)

    def _clip_out(self, P):
        return P if self.tl is None else np.clip(P, self.tl, self.th)


class _Ridge2(_Robust):
    def __init__(self, lam=1e-3, robust=False):
        self.lam, self.robust, self.zl = lam, robust, None

    def _f(self, Y):
        Z = self._clamp((Y - self.m) / self.s)
        return np.hstack([np.ones((len(Y), 1)), Z, Z**2 - 1])

    def fit(self, Y, T):
        self.m, self.s = _std(Y)
        self._fit_bounds((Y - self.m) / self.s, T)
        F = self._f(Y)
        A = F.T @ F + self.lam * len(F) * np.diag(np.r_[0.0, np.ones(F.shape[1] - 1)])
        self.B = np.linalg.solve(A, F.T @ T)
        return self

    def predict(self, Y):
        return self._clip_out(self._f(Y) @ self.B)


class _MLPReg(_Robust):
    """2×64 tanh MLP, squared loss (continuous) or softmax cross-entropy (categorical: T is one-hot)."""

    def __init__(self, seed=0, categorical=False, lr=2e-3, max_epochs=400, patience=25, batch=256, robust=False):
        self.seed, self.cat, self.lr, self.max_epochs, self.patience, self.batch = (
            seed, categorical, lr, max_epochs, patience, batch,
        )  # fmt: skip
        self.robust, self.zl = robust, None

    def _out(self, X):
        o = self.net.forward(X)
        return np.exp(o - logsumexp(o, axis=1, keepdims=True)) if self.cat else o

    def fit(self, Y, T):
        rng = np.random.default_rng(self.seed)
        self.ym, self.ys = _std(Y)
        X = (Y - self.ym) / self.ys
        self._fit_bounds(X, T, categorical=self.cat)
        if self.cat:
            Tn = T
        else:
            self.tm, self.ts = _std(T)
            Tn = (T - self.tm) / self.ts
        self.net = _MLP([X.shape[1], 64, 64, Tn.shape[1]], rng)
        idx = rng.permutation(len(X))
        nv = max(1, len(X) // 10)
        va, tr = idx[:nv], idx[nv:]
        best, st, bad = np.inf, self.net.state(), 0
        for _ in range(self.max_epochs):
            perm = rng.permutation(tr)
            for s in range(0, len(perm), self.batch):
                b = perm[s : s + self.batch]
                out = self._out(X[b])
                g = (out - Tn[b]) / len(b) if self.cat else 2 * (out - Tn[b]) / len(b)
                self.net.adam(self.net.backward(g), self.lr)
            p = self._out(X[va])
            vl = -np.mean(np.log(np.clip((p * Tn[va]).sum(1), 1e-12, None))) if self.cat else np.mean((p - Tn[va]) ** 2)
            if vl < best - 1e-5:
                best, st, bad = vl, self.net.state(), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load(st)
        return self

    def predict(self, Y):
        out = self._out(self._clamp((Y - self.ym) / self.ys))
        return out if self.cat else self._clip_out(out * self.ts + self.tm)


# ---------------------------------------------------------------- the test
@dataclass
class GuessResult:
    """Per-coordinate lower bounds (est, lo, hi) with the chosen predictor, plus formula-only bounds."""

    c: list[tuple[float, float, float]]
    chosen: list[str]
    formula: dict[int, tuple[float, float, float]] = field(default_factory=dict)
    pairs: list[dict | None] = field(default_factory=list)  # cluster combination per coordinate (None: no cluster)


class GuessTest:
    """Fit predictors on 90% of the training rows; choose per coordinate on the other 10%; score on test.

    ``formulas``: {coordinate index: f(Y) -> θ_j guess}, used as extra candidates and reported on their own.
    ``lo``/``hi``: prior support per coordinate (±inf for Gaussian priors); every guess is clipped to it.
    ``robust``: clamp inputs / clip outputs of the fitted predictors to their training ranges (module docstring).
    """

    VAL_FRAC = 0.1
    CORR_THR = 0.8

    def __init__(self, prior_var=None, lo=None, hi=None, formulas=None, categorical=False, prior_p=None, seed=0,
                 predictors=("ridge2", "mlp"), robust=False):  # fmt: skip
        self.pv = None if prior_var is None else np.atleast_1d(np.asarray(prior_var, float))
        self.prior_p = None if prior_p is None else np.asarray(prior_p, float)
        self.lo = None if lo is None else np.asarray(lo, float)
        self.hi = None if hi is None else np.asarray(hi, float)
        self.formulas = formulas or {}
        self.cat, self.seed, self.names, self.robust = categorical, seed, predictors, robust
        self.C = None if prior_p is None else len(self.prior_p)

    def _clip(self, P):
        if self.cat:
            P = np.clip(P, 0, None)
            return P / np.clip(P.sum(1, keepdims=True), 1e-12, None)
        if self.lo is None:
            return P
        return np.clip(
            P, np.where(np.isfinite(self.lo), self.lo, -np.inf), np.where(np.isfinite(self.hi), self.hi, np.inf)
        )

    def _make(self, name):
        if name == "ridge2":
            return _Ridge2(robust=self.robust)
        return _MLPReg(seed=self.seed, categorical=self.cat, robust=self.robust)

    def fit(self, Y, T):
        T = np.eye(self.C)[T.astype(int)] if self.cat else T.reshape(len(T), -1)
        rng = np.random.default_rng(self.seed + 11)
        idx = rng.permutation(len(Y))
        nv = int(self.VAL_FRAC * len(Y))
        va, tr = idx[:nv], idx[nv:]
        self.models = {n: self._make(n).fit(Y[tr], T[tr]) for n in self.names}
        val_pred = {n: self._clip(m.predict(Y[va])) for n, m in self.models.items()}
        if self.cat:
            loss = {n: np.mean(np.sum((p - T[va]) ** 2, 1)) for n, p in val_pred.items()}
            self.choice = [min(loss, key=loss.get)]
            return self
        D = T.shape[1]
        cand = {n: ((val_pred[n] - T[va]) ** 2).mean(0) for n in self.names}
        for j, f in self.formulas.items():
            col = np.full(D, np.inf)
            col[j] = np.mean((self._clip_col(f(Y[va]), j) - T[va, j]) ** 2)
            cand[f"formula{j}"] = col
        self.choice = [min(cand, key=lambda n: cand[n][j]) for j in range(D)]
        # cluster rule (as the judges'): S_j = {j} ∪ {k : |residual corr| > 0.8}, residuals standing in for the
        # posterior (for the posterior mean, residual covariance = E[Cov(θ|y)]). Cluster and direction are chosen
        # on the validation split, in prior-standardised units.
        self._find_clusters((self._pred(Y[va]) - T[va]) / np.sqrt(self.pv))
        return self

    def _find_clusters(self, Rs):
        D = Rs.shape[1]
        Rc = np.corrcoef(Rs.T) if D > 1 else np.ones((1, 1))
        self.clusters = []
        for j in range(D):
            S = [j] + [k for k in range(D) if k != j and abs(Rc[j, k]) > self.CORR_THR]
            if len(S) < 2:
                self.clusters.append(None)
                continue
            M = Rs[:, S].T @ Rs[:, S] / len(Rs)
            _, V = np.linalg.eigh(M)
            self.clusters.append((S, V[:, 0]))

    def _clip_col(self, x, j):
        if self.lo is None or not np.isfinite(self.lo[j]):
            assert self.hi is None or not np.isfinite(self.hi[j]), "half-bounded priors are not supported"
            return x
        return np.clip(x, self.lo[j], self.hi[j])

    def _pred(self, Y):
        out = np.zeros((len(Y), len(self.choice)))
        cache = {}
        for j, n in enumerate(self.choice):
            if n.startswith("formula"):
                out[:, j] = self._clip_col(self.formulas[int(n[7:])](Y), j)
            else:
                if n not in cache:
                    cache[n] = self._clip(self.models[n].predict(Y))
                out[:, j] = cache[n][:, j]
        return out

    def score(self, Y, T, seed=0, n_boot=1000) -> GuessResult:
        if self.cat:
            T1 = np.eye(self.C)[T.astype(int)]
            P = self._clip(self.models[self.choice[0]].predict(Y))
            g0 = 1 - np.sum(self.prior_p**2)
            brier = np.sum((P - T1) ** 2, 1)
            ci = bootstrap_ci(brier, lambda x: 1 - x.mean() / g0, n_boot=n_boot, seed=seed)
            return GuessResult([ci], self.choice)
        T = T.reshape(len(T), -1)
        P = self._pred(Y)
        se = (P - T) ** 2
        cs = [bootstrap_ci(se[:, j], lambda x, j=j: 1 - x.mean() / self.pv[j], n_boot=n_boot, seed=seed + j)
              for j in range(T.shape[1])]  # fmt: skip
        formula = {}
        for j, f in self.formulas.items():
            fe = (self._clip_col(f(Y), j) - T[:, j]) ** 2
            formula[j] = bootstrap_ci(fe, lambda x, j=j: 1 - x.mean() / self.pv[j], n_boot=n_boot, seed=seed + 100 + j)
        pairs = []
        Rs = (P - T) / np.sqrt(self.pv)
        for j, cl in enumerate(self.clusters):
            if cl is None:
                pairs.append(None)
                continue
            S, w = cl
            # unit direction in standardised units: prior variance 1 (independent priors across coordinates)
            e = (Rs[:, S] @ w) ** 2
            ci = bootstrap_ci(e, lambda x: 1 - x.mean(), n_boot=n_boot, seed=seed + 200 + j)
            pairs.append({"members": [int(k) for k in S], "w": np.abs(w).tolist(), "c": ci})
        return GuessResult(cs, self.choice, formula, pairs)


class StackedGuessTest(GuessTest):
    """GuessTest that can answer "unknown" (D-159 C): stacked predictors that shrink to the prior mean.

    Each predictor is fitted on 4/5 of the training rows and predicts the held-out fifth, five times. Per
    coordinate, guess = prior mean + Σ w_i · (prediction_i − prior mean), with w ≥ 0 fitted by least squares on
    those held-out predictions, so a predictor that learned only noise gets a weight near 0. New rows use the mean
    of the five fold models. Everything is fitted on training rows, so the lower-bound property holds.
    Continuous targets only. Gaussian priors (infinite support) must have mean 0.
    """

    FOLDS = 5

    def fit(self, Y, T):
        assert not self.cat, "stacking is for continuous targets"
        T = T.reshape(len(T), -1)
        n, D = T.shape
        lo = np.full(D, -np.inf) if self.lo is None else self.lo
        hi = np.full(D, np.inf) if self.hi is None else self.hi
        fin = np.isfinite(lo) & np.isfinite(hi)
        self.mean = np.where(fin, (np.where(fin, lo, 0.0) + np.where(fin, hi, 0.0)) / 2, 0.0)
        fold = np.random.default_rng(self.seed + 11).permutation(n) % self.FOLDS
        oof = {m: np.zeros((n, D)) for m in self.names}
        self.folds = []
        for k in range(self.FOLDS):
            out = fold == k
            self.folds.append({m: self._make(m).fit(Y[~out], T[~out]) for m in self.names})
            for m, f in self.folds[-1].items():
                oof[m][out] = self._clip(f.predict(Y[out]))
        self.w = [nnls(self._cols(oof, Y, j), T[:, j] - self.mean[j])[0] for j in range(D)]
        labels = [[*self.names, *([f"formula{j}"] if j in self.formulas else [])] for j in range(D)]
        self.choice = ["+".join(f"{w:.2f}{m}" for w, m in zip(self.w[j], labels[j], strict=True) if w > 0) or "prior"
                       for j in range(D)]  # fmt: skip
        self._find_clusters((self._combine(oof, Y) - T) / np.sqrt(self.pv))
        return self

    def _cols(self, P, Y, j):
        """Candidate guesses for coordinate j, as deviations from the prior mean."""
        cols = [P[m][:, j] for m in self.names]
        if j in self.formulas:
            cols.append(self._clip_col(self.formulas[j](Y), j))
        return np.stack(cols, 1) - self.mean[j]

    def _combine(self, P, Y):
        return self._clip(np.stack([self.mean[j] + self._cols(P, Y, j) @ w for j, w in enumerate(self.w)], 1))

    def _pred(self, Y):
        return self._combine({m: np.mean([self._clip(f[m].predict(Y)) for f in self.folds], 0) for m in self.names}, Y)


# ---------------------------------------------------------------- hybrid verdict (D-142)
def hybrid_verdict(g, pair, judges, hi_thr=0.75, lo_thr=0.25) -> tuple[str, str]:
    """Verdict from the guessing test (primary) and the calibrated judges (upper-side support).

    ``g``: guessing-test (est, lo, hi). ``pair``: the cluster combination {"members": [j, ...], "c": (est, lo,
    hi), "w": |loadings|} (members[0] is j), or None when no residual correlation exceeds 0.8.
    ``judges``: list of {"calibrated": bool, "c": (est, lo, hi), "joint": (est, lo, hi) | None}, δ-widened.

    * identifiable: guess lower CI ≥ 0.75 (a lower bound needs no calibration);
    * joint only: marginal guess lower CI < 0.75, the cluster combination's lower CI ≥ 0.75, j loads ≥ 0.3 on
      it together with at least one other member (mirrors ``estimators.verdict``);
    * otherwise at least one judge must be calibrated (else inconclusive: calibration); if any judge's cluster
      combination has upper CI ≥ 0.75, inconclusive (a joint-only truth is possible); with u = the largest
      upper CI over **all** judges (the most generous upper evidence). The guess adds no upper-side evidence
      (its upper CI is that of a lower bound), so these verdicts rest on the judges:
      not identifiable if guess upper CI ≤ 0.25 and u ≤ 0.25; partial if guess lower CI > 0.25 and u < 0.75;
    * otherwise inconclusive (straddle).
    Returns (verdict, reason); reason is "" for definite verdicts.
    """
    from gt.analysis.estimators import IDENT, INCONCL, JOINT, NOT_IDENT, PARTIAL

    if g[1] >= hi_thr:
        return IDENT, ""
    if pair is not None and pair["c"][1] >= hi_thr:
        loads = np.asarray(pair["w"]) >= 0.3
        if loads[0] and loads.sum() >= 2:
            return JOINT, ""
    if not any(j["calibrated"] for j in judges):
        return INCONCL, "calibration"
    # a joint-only truth must never end as partial / not identifiable: if any judge (calibrated or not) sees a
    # cluster combination that may reach 0.75, the marginal verdicts are withheld (review 3, finding 1)
    if any(j.get("joint") is not None and j["joint"][2] >= hi_thr for j in judges):
        return INCONCL, "joint possible"
    u = max(j["c"][2] for j in judges)  # most generous upper CI over all judges (review 3, finding 3)
    if g[2] <= lo_thr and u <= lo_thr:
        return NOT_IDENT, ""
    if g[1] > lo_thr and u < hi_thr:
        return PARTIAL, ""
    return INCONCL, "straddle"


# ---------------------------------------------------------------- guess-level sentinel gate (D-148, F-38)
GUESS_SENTINEL_TOL = 0.05  # |guess − truth| for the observed sentinels
GUESS_NULL_BAND = 0.10  # |guess| for the unobserved (c = 0) sentinels


def guess_sentinels_ok(g_est: dict[str, float], truth: dict[str, float]) -> bool:
    """The guess's point estimates on the sentinels: observed ones (truth > 0) within ±0.05 of the truth,
    unobserved ones (truth = 0) within ±0.10 of 0.

    A guess far *below* a known truth means its predictors have broken down (F-38: test rows outside the
    training range). The bound is still valid then, but uninformative, so the fit's guess-based verdicts
    should not be read. The judge-based gate (``fit_sentinel_ok``) cannot see this.
    """
    for name, c in truth.items():
        tol = GUESS_NULL_BAND if c == 0 else GUESS_SENTINEL_TOL
        if abs(g_est[name] - c) > tol:
            return False
    return True
