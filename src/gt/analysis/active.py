"""Choosing the next action by expected information (study E0c-A; docs/planning/06 §2-3, H4).

Plain statistics, no neural model. Every property is handled in coordinates z with a N(0, 1) prior (uniform priors go
through the probit map), so bounds hold by construction. For each action:

1. Summary s: a ridge estimate of z from the action's noisy features (fitted on one half of the training objects).
2. Response model s = h(z, size) + noise: h is quadratic in z, the noise scale depends on z (fitted on the other half,
   so the summary's overfitting shows up as noise).

The belief about one object is Gaussian, N(m, P). `update` is an iterated extended Kalman step. `info` is the expected
gain ½·log det(P_before / P_after) of a possible action, averaged over objects the belief still considers possible.
Precision beyond `TOL` (in prior SDs) is worth nothing: without this cap the chooser would keep refining one property
it already knows. Approximations (Gaussian belief, local linearity) are checked by calibration, not assumed.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtri

TOL = 0.2


def to_z(T, lo, hi):
    """Uniform[lo, hi] → N(0, 1)."""
    return ndtri(np.clip((np.asarray(T) - lo) / (np.asarray(hi) - lo), 1e-4, 1 - 1e-4))


def _ridge(X, Y, lams=(0.1, 1, 10, 100, 1000, 10000)):
    """Ridge with an intercept; penalty by generalised cross-validation, per output column."""
    mu, ym = X.mean(0), Y.mean(0)
    U, s, Vt = np.linalg.svd(X - mu, full_matrices=False)
    A = U.T @ (Y - ym)
    n, best = len(X), np.full(Y.shape[1], np.inf)
    W = np.zeros((X.shape[1], Y.shape[1]))
    for lam in lams:
        d = s**2 / (s**2 + lam)
        r = ((Y - ym - U @ (d[:, None] * A)) ** 2).sum(0) / (1 - (d.sum() + 1) / n) ** 2
        w = Vt.T @ ((s / (s**2 + lam))[:, None] * A)
        k = r < best
        W[:, k], best = w[:, k], np.minimum(best, r)
    return W, ym - mu @ W


class Action:
    def __init__(self, name: str, seconds: float = 1.0):
        self.name, self.seconds, self.inflate = name, seconds, 1.0

    def _phi_x(self, X):
        U = np.clip((X - self.xm) / self.xs, -5, 5)
        return np.hstack([U, U**2, np.tanh(2 * U)])

    def _phi_z(self, z, c):
        """[1, z, z_i·z_j (i ≤ j), size, size·z] for z (n, d), size (n, q)."""
        n, d = z.shape
        quad = z[:, self.iu[0]] * z[:, self.iu[1]]
        cz = (c[:, :, None] * z[:, None, :]).reshape(n, -1)
        return np.hstack([np.ones((n, 1)), z, quad, c, cz])

    def fit(self, X, Z, C, Xh, Zh, Ch):
        """X, Z, C: features, properties, visible sizes (standardised); the h-set fits the response model."""
        self.xm, self.xs = X.mean(0), X.std(0) + 1e-9
        self.W, self.b = _ridge(self._phi_x(X), Z)
        self.iu = np.triu_indices(Z.shape[1])
        S, F = self.summary(Xh), self._phi_z(Zh, Ch)
        B, b0 = _ridge(F[:, 1:], S)
        r = S - F[:, 1:] @ B - b0
        # keep only summary directions that respond to the object at all (at least one); the rest are constants
        self.keep = np.flatnonzero(S.std(0) >= min(0.02, S.std(0).max()))
        self.B = np.vstack([b0, B])[:, self.keep]
        r = r[:, self.keep] * np.sqrt(len(F) / max(len(F) - F.shape[1], len(F) // 4))
        G, g0 = _ridge(F[:, 1:], np.log(r**2 + 1e-8))
        self.G = np.vstack([g0, G])
        u = r / np.exp(0.5 * np.clip(F @ self.G, -18, 4))
        u /= np.clip(np.abs(u) / 6, 1, None)
        self.scale, self.R = u.std(0) + 1e-9, np.atleast_2d(np.corrcoef(u.T)) * 0.98
        self.R[np.diag_indices(len(self.keep))] = 1.0
        return self

    def summary(self, X):
        return self._phi_x(np.atleast_2d(X)) @ self.W + self.b

    def predict(self, z, c):
        """Mean (k,), Jacobian (k, d) and noise covariance (k, k) of the kept summary at one z."""
        d = len(z)
        f = self._phi_z(z[None], c[None])[0]
        J = np.zeros((d, len(f)))
        J[:, 1 : 1 + d] = np.eye(d)
        i, j = self.iu
        q = np.arange(len(i)) + 1 + d
        np.add.at(J, (i, q), z[j])
        np.add.at(J, (j, q), z[i])
        o = 1 + d + len(i) + len(c)
        for a in range(len(c)):
            J[np.arange(d), o + a * d + np.arange(d)] = c[a]
        sd = self.scale * np.exp(0.5 * np.clip(f @ self.G, -18, 4))
        return f @ self.B, (J @ self.B).T, self.inflate * self.R * np.outer(sd, sd)


def _gain(P, J, V):
    PJ = P @ J.T
    return np.linalg.solve(J @ PJ + V, PJ.T).T


def update(m, P, act: Action, s, c, n_iter=6):
    """Belief after seeing summary s of ``act``: iterated EKF, half steps."""
    s, z = np.asarray(s)[act.keep], m.copy()
    for _ in range(n_iter):
        h, J, V = act.predict(z, c)
        z = z + 0.5 * (m + _gain(P, J, V) @ (s - h - J @ (m - z)) - z)
        z = np.clip(z, -3.5, 3.5)
    _, J, V = act.predict(z, c)
    K = _gain(P, J, V)
    A = np.eye(len(m)) - K @ J
    return z, A @ P @ A.T + K @ V @ K.T


def tune_noise(acts, S, Z, C, ids, rng, grid=(1.0, 1.5, 2.0, 3.0, 5.0, 8.0)):
    """One noise factor per action, chosen on training objects: beliefs after random subsets of actions must predict
    the truth best (Gaussian log score). Repairs the overconfidence of the local-linear Gaussian update."""
    d, names = Z.shape[1], list(acts)
    subs = [(i, [names[j] for j in rng.permutation(len(names))[: rng.integers(1, len(names) + 1)]]) for i in ids]

    def loss(only=None):
        e = []
        for i, sub in subs:
            if only and only not in sub:
                continue
            m, P = np.zeros(d), np.eye(d)
            for a in sub:
                m, P = update(m, P, acts[a], S[a][i], C[i])
            v = np.diag(P) + 1e-6
            e.append(np.minimum(0.5 * ((m - Z[i]) ** 2 / v + np.log(v)), 10).sum())
        return np.mean(e) if e else 0.0

    for _ in range(2):
        for a in names:
            score = []
            for g in grid:
                acts[a].inflate = g
                score.append(loss(a))
            acts[a].inflate = grid[int(np.argmin(score))]
    return {a: acts[a].inflate for a in names}


class Relation:
    """Yes/no relations (attached, pinned) from one action: Gaussian class likelihoods for a linear summary.

    The belief is an exact table over the four combinations; `info` is mutual information by simulation."""

    def fit(self, X, K, Xh, Kh):
        """K: class 0-3 of each scene."""
        self.xm, self.xs = X.mean(0), X.std(0) + 1e-9
        self.W, self.b = _ridge(self._phi(X), np.eye(4)[K][:, :3])
        S = self.summary(Xh)
        self.mu = np.array([S[Kh == k].mean(0) for k in range(4)])
        self.L = [np.linalg.cholesky(np.cov(S[Kh == k].T) + 1e-6 * np.eye(3)) for k in range(4)]
        return self

    def _phi(self, X):
        return Action._phi_x(self, X)

    def summary(self, X):
        return self._phi(np.atleast_2d(X)) @ self.W + self.b

    def loglik(self, s):
        """(n, 4) log p(s | class) up to a constant."""
        out = []
        for m, L in zip(self.mu, self.L, strict=True):
            u = np.linalg.solve(L, (np.atleast_2d(s) - m).T)
            out.append(-0.5 * (u**2).sum(0) - np.log(np.diag(L)).sum())
        return np.array(out).T

    def info(self, p, draws):
        """Mutual information (nats) between the class (belief p) and this action's summary; draws (n, 3) normals."""
        g = 0.0
        for k in range(4):
            if p[k] > 1e-6:
                ll = self.loglik(self.mu[k] + draws @ self.L[k].T)
                top = ll.max(1, keepdims=True)
                g += p[k] * np.mean(ll[:, k] - top[:, 0] - np.log(np.exp(ll - top) @ p))
        return g


def _capped(P, target):
    Q = P[np.ix_(target, target)] + TOL**2 * np.eye(len(target))
    return np.linalg.slogdet(Q)[1]


def info(m, P, act: Action, c, target, draws):
    """Expected information (nats) about ``target``; ``draws``: standard-normal rows, shared between actions."""
    L, base = np.linalg.cholesky(P + 1e-10 * np.eye(len(m))), _capped(P, target)
    g = 0.0
    for e in draws:
        _, J, V = act.predict(np.clip(m + L @ e, -3.5, 3.5), c)
        g += 0.5 * (base - _capped(P - _gain(P, J, V) @ J @ P, target))
    return g / len(draws)


def run_object(acts, S, c, choose, d):
    """One object: apply actions in the order ``choose(m, P, left)`` gives. Returns names and (steps+1) beliefs."""
    m, P, left, order = np.zeros(d), np.eye(d), list(acts), []
    B = [(m, P)]
    while left:
        a = choose(m, P, left)
        left.remove(a)
        order.append(a)
        m, P = update(m, P, acts[a], S[a], c)
        B.append((m, P))
    return order, B
