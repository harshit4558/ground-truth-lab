"""Posterior estimators and identifiability statistics (docs/planning/18 §3.2-3.3).

Two independent estimators of q(θ | y), so conclusions don't hinge on one:

* :class:`MDN` - a small mixture-density network (diagonal Gaussian components)
  for continuous θ, or a softmax classifier for one categorical variable.
  Pure numpy (manual backprop, Adam): Phase 0 avoids a deep-learning dependency
  (docs/planning/13). These are *statistical instruments* trained only on study
  samples, not the project's world model.
* :class:`ABCReg` - non-parametric k-nearest-neighbour rejection with
  Epanechnikov weights and local-linear regression adjustment (the regression
  adjustment of Beaumont, Zhang & Balding 2002).

Statistics: posterior contraction with bootstrap CIs, simulation-based
calibration (SBC; Talts et al. 2018), mutual information (Barber-Agakov lower
bound from the MDN; Kraskov-Stögbauer-Grassberger kNN estimate for ABC), the
best-contracted linear combination (joint identifiability), and the
pre-registered three-way verdict.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.spatial import cKDTree
from scipy.special import digamma, logsumexp

LOG2PI = float(np.log(2 * np.pi))


# ---------------------------------------------------------------- MLP + Adam
class _MLP:
    def __init__(self, sizes: list[int], rng: np.random.Generator):
        self.W = [rng.normal(0, np.sqrt(1.0 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:], strict=True)]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.params = [*self.W, *self.b]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._acts = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b, strict=True)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.tanh(x)
            self._acts.append(x)
        return x

    def backward(self, g: np.ndarray) -> list[np.ndarray]:
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        for i in range(len(self.W) - 1, -1, -1):
            a_in = self._acts[i]
            gW[i] = a_in.T @ g
            gb[i] = g.sum(0)
            if i > 0:
                g = (g @ self.W[i].T) * (1 - self._acts[i] ** 2)
        return [*gW, *gb]

    def adam(self, grads: list[np.ndarray], lr: float, b1=0.9, b2=0.999, eps=1e-8, wd: float = 0.0) -> None:
        self.t += 1
        if wd:  # decoupled weight decay (AdamW) on weight matrices only; wd = 0 reproduces round 2
            for W in self.W:
                W *= 1 - lr * wd
        for p, g, m, v in zip(self.params, grads, self.m, self.v, strict=True):
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * g * g
            p -= lr * (m / (1 - b1**self.t)) / (np.sqrt(v / (1 - b2**self.t)) + eps)

    def state(self):
        return [p.copy() for p in self.params]

    def load(self, st):
        for p, s in zip(self.params, st, strict=True):
            p[...] = s


@dataclass
class Posterior:
    """Per-observation posterior summaries, in original θ units."""

    mean: np.ndarray  # (N, D) or class probabilities (N, C) for categorical
    cov: np.ndarray | None  # (N, D, D); None for categorical
    samples: np.ndarray  # (N, L, D) or (N, L) class draws
    logq_true: np.ndarray | None = None  # (N, D) marginal log q(θ_j | y) at true θ (continuous)


class MDN:
    """Mixture-density network q(θ|y) (continuous) or softmax classifier (categorical)."""

    def __init__(self, n_components=8, hidden=64, lr=2e-3, batch=256, max_epochs=400, patience=25, seed=0,
                 categorical=False, weight_decay=0.0):  # fmt: skip
        self.K, self.H, self.lr, self.batch = n_components, hidden, lr, batch
        self.max_epochs, self.patience, self.seed, self.categorical = max_epochs, patience, seed, categorical
        self.wd = weight_decay

    # -- parameter heads
    def _split(self, out):
        K, D = self.K, self.D
        logits = out[:, :K]
        mu = out[:, K : K + K * D].reshape(-1, K, D)
        logs = np.clip(out[:, K + K * D :].reshape(-1, K, D), -7.0, 3.0)
        return logits, mu, logs

    def _loss_grad(self, out, t):
        if self.categorical:
            lp = out - logsumexp(out, axis=1, keepdims=True)
            nll = -lp[np.arange(len(t)), t]
            g = np.exp(lp)
            g[np.arange(len(t)), t] -= 1
            return nll.mean(), g / len(t)
        logits, mu, logs = self._split(out)
        lpi = logits - logsumexp(logits, axis=1, keepdims=True)
        sig = np.exp(logs)
        z = (t[:, None, :] - mu) / sig
        lk = lpi + np.sum(-0.5 * z**2 - logs - 0.5 * LOG2PI, axis=2)
        ll = logsumexp(lk, axis=1)
        r = np.exp(lk - ll[:, None])
        g_logits = np.exp(lpi) - r
        g_mu = -r[:, :, None] * z / sig
        g_logs = r[:, :, None] * (1 - z**2)
        raw_logs = out[:, self.K + self.K * self.D :].reshape(-1, self.K, self.D)
        g_logs = g_logs * ((raw_logs > -7.0) & (raw_logs < 3.0))
        g = np.concatenate([g_logits, g_mu.reshape(len(t), -1), g_logs.reshape(len(t), -1)], axis=1)
        return -ll.mean(), g / len(t)

    def fit(self, Y: np.ndarray, T: np.ndarray) -> MDN:
        rng = np.random.default_rng(self.seed)
        self.ym, self.ys = Y.mean(0), Y.std(0) + 1e-12
        Yn = (Y - self.ym) / self.ys
        if self.categorical:
            T = T.astype(int)
            self.C = int(T.max()) + 1
            Tn, n_out = T, self.C
        else:
            T = T.reshape(len(T), -1)
            self.D = T.shape[1]
            self.tm, self.ts = T.mean(0), T.std(0) + 1e-12
            Tn = (T - self.tm) / self.ts
            n_out = self.K + 2 * self.K * self.D
        self.net = _MLP([Y.shape[1], self.H, self.H, n_out], rng)
        idx = rng.permutation(len(Y))
        nv = max(1, len(Y) // 10)
        va, tr = idx[:nv], idx[nv:]
        best, best_state, bad = np.inf, self.net.state(), 0
        self.best_epoch = 0
        for ep in range(self.max_epochs):
            perm = rng.permutation(tr)
            for s in range(0, len(perm), self.batch):
                bi = perm[s : s + self.batch]
                _, g = self._loss_grad(self.net.forward(Yn[bi]), Tn[bi])
                self.net.adam(self.net.backward(g), self.lr, wd=self.wd)
            vl, _ = self._loss_grad(self.net.forward(Yn[va]), Tn[va])
            if vl < best - 1e-4:
                best, best_state, bad = vl, self.net.state(), 0
                self.best_epoch = ep + 1
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load(best_state)
        self.val_nll = float(best)
        return self

    def posterior(self, Y: np.ndarray, T_true: np.ndarray | None = None, n_samples=99, seed=1) -> Posterior:
        rng = np.random.default_rng(seed)
        out = self.net.forward((Y - self.ym) / self.ys)
        N = len(Y)
        if self.categorical:
            p = np.exp(out - logsumexp(out, axis=1, keepdims=True))
            cum = p.cumsum(1)
            draws = (rng.random((N, n_samples, 1)) > cum[:, None, :]).sum(2)
            return Posterior(p, None, draws)
        logits, mu, logs = self._split(out)
        pi = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
        mu = mu * self.ts + self.tm
        sig = np.exp(logs) * self.ts
        mean = np.einsum("nk,nkd->nd", pi, mu)
        second = np.einsum("nk,nkd,nke->nde", pi, mu, mu) + np.einsum("nk,nkd->nd", pi, sig**2)[:, :, None] * np.eye(
            self.D
        )
        cov = second - mean[:, :, None] * mean[:, None, :]
        comp = (rng.random((N, n_samples, 1)) > pi.cumsum(1)[:, None, :]).sum(2).clip(0, self.K - 1)
        ar = np.arange(N)[:, None]
        samples = mu[ar, comp] + sig[ar, comp] * rng.standard_normal((N, n_samples, self.D))
        logq = None
        if T_true is not None:
            t = T_true.reshape(N, -1)
            z = (t[:, None, :] - mu) / sig
            lk = np.log(pi)[:, :, None] - 0.5 * z**2 - np.log(sig) - 0.5 * LOG2PI
            logq = logsumexp(lk, axis=1)  # marginal per dimension (diagonal components)
        return Posterior(mean, cov, samples, logq)


class ABCReg:
    """kNN rejection ABC with Epanechnikov weights and local-linear regression adjustment."""

    K_GRID = (25, 50, 100, 200)
    PILOT = 0.2  # fraction of the training rows used only to fit the projection

    def __init__(self, k: int | str = "cv", categorical=False, ridge=1e-3, dof_correction=True, seed=0,
                 projection: str | None = None):  # fmt: skip
        """``projection`` (round 3): nearest neighbours and the adjustment work in a fitted summary, a ridge
        regression of θ on [1, y, y²] (semi-automatic ABC, Fearnhead & Prangle 2012), instead of raw y.
        'quad' standardises the projected summary; 'quad_raw' keeps it in θ units. Default None
        reproduces round 2 exactly."""
        self.k, self.categorical, self.ridge, self.dof = k, categorical, ridge, dof_correction
        self.seed, self.projection = seed, projection

    def fit(self, Y: np.ndarray, T: np.ndarray) -> ABCReg:
        if self.k == "cv":  # R2-d: choose k by held-out predictive log score
            rng = np.random.default_rng(self.seed)
            idx = rng.permutation(len(Y))
            nv = len(Y) // 10
            va, tr = idx[:nv], idx[nv:]
            scores = {}
            for k in self.K_GRID:
                sub = ABCReg(k, self.categorical, self.ridge, self.dof, seed=self.seed, projection=self.projection)
                sub._fit(Y[tr], T[tr])
                scores[k] = sub.log_score(Y[va], T[va])
            self.k_scores = scores
            self.k_chosen = max(scores, key=scores.get)
        else:
            self.k_chosen = int(self.k)
        return self._fit(Y, T)

    def log_score(self, Y, T) -> float:
        post = self.posterior(Y, n_samples=1)
        if self.categorical:
            return float(np.mean(np.log(np.clip(post.mean[np.arange(len(T)), T.astype(int)], 1e-6, 1))))
        t = T.reshape(len(T), -1)
        D = t.shape[1]
        cov = post.cov + 1e-9 * np.eye(D)
        d = t - post.mean
        sol = np.linalg.solve(cov, d[:, :, None])[:, :, 0]
        return float(np.mean(-0.5 * np.sum(d * sol, 1) - 0.5 * np.linalg.slogdet(cov)[1] - 0.5 * D * LOG2PI))

    def _fit(self, Y: np.ndarray, T: np.ndarray) -> ABCReg:
        if not hasattr(self, "k_chosen"):
            self.k_chosen = int(self.k)
        T = T.astype(int) if self.categorical else T.reshape(len(T), -1)
        self.B = None
        if self.projection in ("quad", "quad_raw"):
            # Fit the projection on a disjoint pilot split (Fearnhead & Prangle 2012), so the reference
            # table's projected summaries are out-of-sample; the reference table is the remaining rows.
            perm = np.random.default_rng(self.seed + 7).permutation(len(Y))
            n_p = int(self.PILOT * len(Y))
            pil, ref = perm[:n_p], perm[n_p:]
            self.y_m, self.y_s = Y[pil].mean(0), Y[pil].std(0) + 1e-12
            F = self._feat((Y[pil] - self.y_m) / self.y_s)
            tgt = np.eye(int(T.max()) + 1)[T[pil]] if self.categorical else T[pil].astype(float)
            A = F.T @ F + 1e-3 * len(F) * np.diag(np.r_[0.0, np.ones(F.shape[1] - 1)])
            self.B = np.linalg.solve(A, F.T @ tgt)
            Y, T = Y[ref], T[ref]
        self.T = T
        Z = self._summ(Y)
        self.ym, self.ys = Z.mean(0), Z.std(0) + 1e-12
        if self.projection == "quad_raw":  # keep θ units: weakly informed projections barely move distances
            self.ys = np.ones_like(self.ys)
        self.Yn = (Z - self.ym) / self.ys
        self.tree = cKDTree(self.Yn)
        if self.categorical:
            self.C = int(self.T.max()) + 1
        return self

    @staticmethod
    def _feat(Yn: np.ndarray) -> np.ndarray:
        return np.hstack([np.ones((len(Yn), 1)), Yn, Yn**2 - 1])  # squares centred (Yn is standardised)

    def _summ(self, Y: np.ndarray) -> np.ndarray:
        if self.B is None:
            return Y
        return self._feat((Y - self.y_m) / self.y_s) @ self.B

    def posterior(self, Y: np.ndarray, T_true=None, n_samples=99, seed=1) -> Posterior:
        rng = np.random.default_rng(seed)
        Yq = (self._summ(Y) - self.ym) / self.ys
        k = self.k_chosen
        dist, idx = self.tree.query(Yq, k=k)
        h = dist[:, -1:] * 1.0001 + 1e-12
        w = 1 - (dist / h) ** 2
        w /= w.sum(1, keepdims=True)
        N = len(Y)
        if self.categorical:
            p = np.zeros((N, self.C))
            for c in range(self.C):
                p[:, c] = (w * (self.T[idx] == c)).sum(1)
            draws = (rng.random((N, n_samples, 1)) > p.cumsum(1)[:, None, :]).sum(2).clip(0, self.C - 1)
            return Posterior(p, None, draws)
        D = self.T.shape[1]
        means = np.zeros((N, D))
        covs = np.zeros((N, D, D))
        samples = np.zeros((N, n_samples, D))
        for i in range(N):
            X = self.Yn[idx[i]] - Yq[i]
            Xa = np.hstack([np.ones((k, 1)), X])
            Wd = w[i][:, None]
            A = Xa.T @ (Wd * Xa) + self.ridge * np.eye(Xa.shape[1])
            beta = np.linalg.solve(A, Xa.T @ (Wd * self.T[idx[i]]))
            adj = self.T[idx[i]] - X @ beta[1:]
            means[i] = w[i] @ adj
            if self.dof:  # R2-c: undo the variance shrinkage from fitting p regression parameters
                n_eff, p = 1 / np.sum(w[i] ** 2), Xa.shape[1]
                adj = means[i] + (adj - means[i]) * np.sqrt(n_eff / max(n_eff - p, 1.0))
            dlt = adj - means[i]
            covs[i] = (w[i][:, None] * dlt).T @ dlt / (1 - np.sum(w[i] ** 2))
            pick = rng.choice(k, size=n_samples, p=w[i])
            samples[i] = adj[pick]
        return Posterior(means, covs, samples)


class Ensemble:
    """Equal-weight mixture of independently seeded estimators (round 3, R3-d candidate)."""

    def __init__(self, make, n: int = 5, seed: int = 0):
        self.members = [make(seed * 101 + i) for i in range(n)]

    def fit(self, Y: np.ndarray, T: np.ndarray) -> Ensemble:
        for m in self.members:
            m.fit(Y, T)
        return self

    def posterior(self, Y: np.ndarray, T_true=None, n_samples=99, seed=1) -> Posterior:
        n = len(self.members)
        per = -(-n_samples // n)
        ps = [m.posterior(Y, T_true, n_samples=per, seed=seed + i) for i, m in enumerate(self.members)]
        S = np.concatenate([p.samples for p in ps], axis=1)[:, :n_samples]
        mean = np.mean([p.mean for p in ps], axis=0)
        second = np.mean([p.cov + p.mean[:, :, None] * p.mean[:, None, :] for p in ps], axis=0)
        cov = second - mean[:, :, None] * mean[:, None, :]
        logq = None
        if all(p.logq_true is not None for p in ps):
            logq = logsumexp(np.stack([p.logq_true for p in ps]), axis=0) - np.log(n)
        return Posterior(mean, cov, S, logq)


class Bounded:
    """Run an estimator in probit coordinates for uniform-prior coordinates (round 3, R3-a).

    A coordinate uniform on [lo, hi] is mapped to z = Φ⁻¹((θ - lo) / (hi - lo)) ~ N(0, 1). Coordinates with
    a non-finite bound are left unchanged. The estimator is fitted and queried in z; posterior samples are
    mapped back, and mean, covariance and contraction are computed from the back-mapped samples, in
    original units. SBC ranks are invariant under this monotone map. ``logq_true`` gains the log-Jacobian,
    so the Barber-Agakov MI bound stays in original units.
    """

    EPS = 1e-6

    def __init__(self, est, lo: np.ndarray, hi: np.ndarray, n_samples: int = 199):
        self.est, self.lo, self.hi, self.n_samples = est, np.asarray(lo, float), np.asarray(hi, float), n_samples
        self.b = np.isfinite(self.lo) & np.isfinite(self.hi)
        self.lo0, self.w = np.where(self.b, self.lo, 0.0), np.where(self.b, self.hi - self.lo, 1.0)

    def _u(self, T):
        return (T - self.lo0) / self.w

    def to_z(self, T: np.ndarray) -> np.ndarray:
        return np.where(self.b, stats.norm.ppf(np.clip(self._u(T), self.EPS, 1 - self.EPS)), T)

    def from_z(self, Z: np.ndarray) -> np.ndarray:
        return np.where(self.b, self.lo0 + self.w * stats.norm.cdf(Z), Z)

    def fit(self, Y: np.ndarray, T: np.ndarray) -> Bounded:
        self.est.fit(Y, self.to_z(T.reshape(len(T), -1)))
        return self

    @property
    def k_chosen(self):
        return getattr(self.est, "k_chosen", None)

    def posterior(self, Y: np.ndarray, T_true=None, n_samples=None, seed=1) -> Posterior:
        L = n_samples or self.n_samples
        zt = None if T_true is None else self.to_z(T_true.reshape(len(T_true), -1))
        pz = self.est.posterior(Y, zt, n_samples=L, seed=seed)
        S = self.from_z(pz.samples)
        mean = S.mean(1)
        d = S - mean[:, None, :]
        cov = np.einsum("nld,nle->nde", d, d) / (S.shape[1] - 1)
        logq = None
        if pz.logq_true is not None and zt is not None:  # log q(θ) = log q(z) + log |dz/dθ|
            jac = -np.log(self.w) - stats.norm.logpdf(zt)
            logq = pz.logq_true + np.where(self.b, jac, 0.0)
        return Posterior(mean, cov, S, logq)


# ---------------------------------------------------------------- statistics
def bootstrap_ci(values: np.ndarray, fn, n_boot=1000, seed=0, alpha=0.05) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    est = float(fn(values))
    n = len(values)
    boots = np.array([fn(values[rng.integers(0, n, n)]) for _ in range(n_boot)])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return est, float(lo), float(hi)


BIAS_MARGIN = 0.05  # R2-b: systematic-error bound validated by V4 in E0b-0


def widen(ci: tuple, margin: float = BIAS_MARGIN) -> tuple:
    """Bootstrap CI widened by the validated estimator-bias bound (keeps any trailing items)."""
    return (ci[0], ci[1] - margin, ci[2] + margin, *ci[3:])


def contraction(post: Posterior, prior_var: np.ndarray, seed=0) -> list[tuple[float, float, float]]:
    """c_j = 1 - E[Var_post(θ_j)] / Var_prior(θ_j), with a bootstrap 95% CI over observations."""
    v = np.diagonal(post.cov, axis1=1, axis2=2)
    return [bootstrap_ci(v[:, j], lambda x, j=j: 1 - x.mean() / prior_var[j], seed=seed + j) for j in range(v.shape[1])]


def contraction_categorical(post: Posterior, prior_p: np.ndarray, seed=0) -> tuple[float, float, float]:
    """Gini-impurity contraction: 1 - E[1 - Σ p²] / (1 - Σ π²)."""
    g = 1 - np.sum(post.mean**2, axis=1)
    g0 = 1 - np.sum(prior_p**2)
    return bootstrap_ci(g, lambda x: 1 - x.mean() / g0, seed=seed)


def best_combination(post: Posterior, prior_sd: np.ndarray, seed=0, n_boot=500):
    """Linear combination (in prior-standardised units) with the largest contraction.

    Assumes independent priors, so every unit direction has prior variance 1.
    Returns (contraction est, lo, hi, direction).
    """
    S = post.cov / np.outer(prior_sd, prior_sd)

    def fn(Si):
        return 1 - np.linalg.eigvalsh(Si.mean(0))[0]

    est, lo, hi = bootstrap_ci(S, fn, n_boot=n_boot, seed=seed)
    w, V = np.linalg.eigh(S.mean(0))
    d = V[:, 0]
    return est, lo, hi, d * np.sign(d[np.argmax(np.abs(d))])


def mean_posterior_corr(post: Posterior) -> np.ndarray:
    C = post.cov.mean(0)
    s = np.sqrt(np.diag(C))
    return C / np.outer(s, s)


def sbc(post: Posterior, T_true: np.ndarray, n_bins=20) -> list[dict]:
    """Rank-based SBC per continuous variable: chi-square uniformity p and rank-based 90% coverage."""
    T = T_true.reshape(len(T_true), -1)
    rng = np.random.default_rng(0)
    out = []
    L = post.samples.shape[1]
    for j in range(T.shape[1]):
        s = post.samples[:, :, j]
        less = (s < T[:, j : j + 1]).sum(1)
        ties = (s == T[:, j : j + 1]).sum(1)
        ranks = less + rng.integers(0, ties + 1)
        counts = np.bincount((ranks * n_bins) // (L + 1), minlength=n_bins)
        p = float(stats.chisquare(counts).pvalue)
        # R2-a: central 90% of the L+1 possible ranks (exactly 0.90 expected if calibrated); a percentile
        # interval from L draws would cover only ~(L-2·0.05L)/(L+1) and is biased low for small L.
        r_lo = int(round(0.05 * (L + 1)))
        cov90 = float(np.mean((ranks >= r_lo) & (ranks <= L - r_lo)))
        out.append({"chi2_p": p, "coverage90": cov90, "rank_counts": counts.tolist()})
    return out


def calibration_categorical(post: Posterior, z_true: np.ndarray, n_bins=10) -> dict:
    """Expected calibration error over all (observation, class) probability pairs."""
    p = post.mean.ravel()
    y = (np.arange(post.mean.shape[1])[None, :] == z_true[:, None]).ravel().astype(float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return {"ece": float(ece)}


def mi_lower_bound(post: Posterior, prior_entropy: np.ndarray) -> np.ndarray:
    """Barber-Agakov bound I(θ_j; y) >= h(θ_j) + E[log q(θ_j | y)] (nats)."""
    return prior_entropy + post.logq_true.mean(0)


def mi_categorical_plugin(post: Posterior, z_true: np.ndarray, prior_p: np.ndarray) -> float:
    h0 = -np.sum(prior_p * np.log(prior_p))
    return float(h0 + np.mean(np.log(np.clip(post.mean[np.arange(len(z_true)), z_true], 1e-12, 1))))


def mi_ksg(x: np.ndarray, Y: np.ndarray, k=5) -> float:
    """Kraskov-Stögbauer-Grassberger (algorithm 1) estimate of I(x; Y) in nats; x scalar per sample."""
    x = ((x - x.mean()) / (x.std() + 1e-12))[:, None]
    Yn = (Y - Y.mean(0)) / (Y.std(0) + 1e-12)
    J = np.hstack([x, Yn])
    eps = cKDTree(J).query(J, k=k + 1, p=np.inf)[0][:, -1]
    r = np.nextafter(eps, 0)
    nx = cKDTree(x).query_ball_point(x, r, p=np.inf, return_length=True) - 1
    ny = cKDTree(Yn).query_ball_point(Yn, r, p=np.inf, return_length=True) - 1
    n = len(x)
    return float(digamma(k) + digamma(n) - np.mean(digamma(nx + 1) + digamma(ny + 1)))


# ---------------------------------------------------------------- verdict
IDENT, NOT_IDENT, JOINT, PARTIAL, INCONCL = "identifiable", "not identifiable", "joint only", "partial", "inconclusive"


def verdict(c_ci: tuple[float, float, float], calibrated: bool, joint: tuple[float, float, float, np.ndarray] | None,
            j: int, corr_row: np.ndarray | None, hi_thr=0.75, lo_thr=0.25) -> str:  # fmt: skip
    """Pre-registered rule (docs/planning/18 §3.3, joint-only rule revised in estimator_validation §1.4).

    Order: calibration -> identifiable -> joint only -> not identifiable -> partial -> inconclusive.
    Joint only: variable not identifiable marginally (lower CI < 0.75), the best linear combination has
    lower CI >= 0.75, the variable loads on it (|loading| >= 0.3) together with at least one other variable,
    and the variable's mean posterior |correlation| with some other variable exceeds 0.8.
    """
    if not calibrated:
        return INCONCL
    est, lo, hi = c_ci
    if lo >= hi_thr:
        return IDENT
    if joint is not None and corr_row is not None:
        jest, jlo, jhi, d = joint
        loads = np.abs(d) >= 0.3
        others = np.delete(np.abs(corr_row), j)
        if jlo >= hi_thr and loads[j] and loads.sum() >= 2 and others.size and others.max() > 0.8:
            return JOINT
    if hi <= lo_thr:
        return NOT_IDENT
    if lo > lo_thr and hi < hi_thr:
        return PARTIAL
    return INCONCL
