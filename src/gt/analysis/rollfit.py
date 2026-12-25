"""Fit rolling friction and imbalance to a noisy rolling track (E0c-N).

Unbalanced ball, or cylinder on its side, rolling without slip (θ = x/r, contact plane fixed, per unit mass):
    M(θ)·θ'' = −r·c·sin θ·θ'² − g·c·sin θ − μ_r·g·sign(θ'),   M(θ) = J + r² + c² − 2·r·c·cos θ,
with radius r, CoM offset c and spin inertia J about the CoM. Rolling friction removes speed steadily; the offset
only makes the speed ripple once per turn, until the object is caught in a dip. J uses the generator's known mass
layout (30% uniform shell of the shape + 70% point weight, `builder.object_inertial`), as any estimator trained on
this simulator does implicitly. Gravity is taken as 9.81: a different g rescales both μ_r and c.
Both taps share (μ_r, c); each has its own start speed and phase. Uses noisy 10 Hz positions only, so an unknown
constant delay does not matter. Cross-entropy search.
"""

from __future__ import annotations

import numpy as np

DT, G0, W = 0.01, 9.81, 0.7
MU_RANGE, E_RANGE = (1e-4, 4e-3), (1e-3, 0.35)  # μ_r in m and c/r; wider than E0b's priors
K_SHAPE = {"sphere": 0.4, "cylinder": 0.5}


def _simulate(p, bout, r, n, k):
    """Displacement (n_candidates, n) at DT steps; p columns: log μ_r, log(c/r), then (v, phase) per bout."""
    mu, e, om, ph = np.exp(p[:, 0]) / r, np.exp(p[:, 1]), p[:, 2 + 2 * bout] / r, p[:, 3 + 2 * bout]
    J = (1 - W) * k + e**2 * ((1 - W) + W * (1 / W - 1) ** 2)
    g = G0 / r
    th, out = ph.copy(), np.empty((len(p), n))
    for i in range(n):
        out[:, i] = (th - ph) * r
        mid = th + 0.5 * DT * om  # midpoint angle: second order for the ripple
        s = np.sin(mid)
        M = J + 1 + e**2 - 2 * e * np.cos(mid)
        o1 = om - DT * (e * s * om**2 + g * e * s) / M
        dv = DT * mu * g / M
        om = np.where(np.abs(o1) <= dv, 0.0, o1 - np.sign(o1) * dv)  # exact Coulomb step: sticks if friction wins
        th = mid + 0.5 * DT * om
    return out


def fit_roll(bouts, r: float, shape: str, rng, n_cand=500, n_iter=14) -> np.ndarray:
    """``bouts``: [(t from release, x, sign of the tap)]. Returns (log μ_r, log c/r, their search SDs, rms residual)."""
    D = 2 + 2 * len(bouts)
    mu = np.r_[np.log(6e-4), np.log(0.05), [y for _, x, s in bouts for y in (s * 0.25, 0.0)]]
    sd = np.r_[0.9, 1.0, [y for _ in bouts for y in (0.12, 2.0)]]
    lo = np.r_[np.log(MU_RANGE[0]), np.log(E_RANGE[0]), [-9.0] * (D - 2)]
    hi = np.r_[np.log(MU_RANGE[1]), np.log(E_RANGE[1]), [9.0] * (D - 2)]
    best, pbest = np.inf, mu
    for _ in range(n_iter):
        p = np.clip(mu + sd * rng.normal(size=(n_cand, D)), lo, hi)
        p[0] = pbest
        sse, m = np.zeros(n_cand), 0
        for k, (t, x, _) in enumerate(bouts):
            if len(t) < 3:
                continue
            X = _simulate(p, k, r, int(t[-1] / DT) + 2, K_SHAPE[shape])
            j = np.minimum((t / DT).astype(int), X.shape[1] - 2)
            w = t / DT - j
            e = X[:, j] * (1 - w) + X[:, j + 1] * w - x
            sse += ((e - e.mean(1, keepdims=True)) ** 2).sum(1)
            m += len(t)
        o = np.argsort(sse)
        if sse[o[0]] < best:
            best, pbest = sse[o[0]], p[o[0]].copy()
        el = p[o[: n_cand // 12]]
        mu, sd = el.mean(0), el.std(0) * 1.15 + 1e-4
    return np.r_[pbest[:2], sd[:2], np.sqrt(best / max(m, 1))]


def bout(o, marks, k: int, ax: int, r: float, wall=0.35):
    """Track after tap k (from 0.1 s after the probe turns back), cut before the object reaches a wall."""
    t0 = marks[f"roll{k}"][0] + 0.2  # the pose stream can lag by up to 0.1 s
    m = (o["ti"] > t0) & (o["ti"] <= marks[f"watch{k}"][1])
    t, x = o["ti"][m] - t0, o["pos"][m, ax]
    hit = np.flatnonzero(np.abs(x) > wall - r - 0.012)
    cut = hit[0] if len(hit) else len(t)
    before = o["pos"][o["ti"] <= marks[f"push{k}"][0]][-1, ax]
    return t[:cut], x[:cut], 1.0 if x[: max(cut, 1)].mean() > before else -1.0
