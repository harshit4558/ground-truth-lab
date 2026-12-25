"""Rolling friction of a lopsided cylinder on its side, allowing it to slide (cylinder study, exploratory).

`rollfit` assumes rolling without slip and uses positions only. This model adds
 - sliding: speed x' and spin θ' are separate, coupled by table friction μ (known up to its prior range);
 - the seen rotation angle of the body, so the heavy side's direction is one shared unknown, not one per bout.
Unit mass, radius r, CoM offset c, contact plane fixed; heavy side straight down at θ = 0, rolling towards +x raises θ.
Contact follows MuJoCo's elliptic cone: sliding and rolling friction share one budget (Ft/μ)² + (τ/μ_r)² ≤ N².
J uses the generator's mass layout, as in `rollfit`. Gravity is taken as 9.81.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile
from functools import cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

DT, G0, W, K, D = 0.01, 9.81, 0.7, 0.5, 0.95
LO = np.r_[
    np.log(1e-4), np.log(1e-3), -np.inf, np.log(0.05), -4.7
]  # log μ_r (m), log c/r, heavy-side angle, log μ, log τ_contact
HI = np.r_[np.log(4e-3), np.log(0.35), np.inf, np.log(1.2), -2.9]
KAPPA = 0.041  # contact softness (1 − d)/d per contact point; set on noise-free tracks of study cylinders 0-239
NG = 5  # shared unknowns; then (x, v, angle, spin) at the start of each bout
SD_X, SD_A = 0.003, np.radians(3.0)


def track(p, x0, v0, a0, w0, r, n, soft=True):
    """Positions and body angles (n_candidates, n) every DT; p columns: log μ_r, log c/r, φ, log μ, log τ_contact.

    ``soft``: friction inside the cone removes speed at the finite rate b = 2/(D·τ_contact), as MuJoCo's contact does,
    so slow motion creeps instead of sticking. For rolling friction MuJoCo scales the softness by (μ/μ_r)², so slow
    rolling meets a weak, speed-proportional resistance and only fast rolling meets the full μ_r·N."""
    mr, c, ph, mu = np.exp(p[:, 0]), np.exp(p[:, 1]) * r, p[:, 2], np.exp(p[:, 3])
    b = (1 - np.exp(-2 * DT / (D * np.exp(p[:, 4])))) if soft else np.ones(len(p))  # share of speed removed per step
    dd = D if soft else 1.0
    e = c / r
    J = r**2 * ((1 - W) * K + e**2 * ((1 - W) + W * (1 / W - 1) ** 2))
    x, v, th, om = x0.copy(), v0.copy(), a0 + ph, w0.copy()
    X, A = np.empty((len(p), n)), np.empty((len(p), n))
    al, q = np.zeros(len(p)), np.zeros(len(p))
    for i in range(n):
        X[:, i], A[:, i] = x, th - ph
        th_m = th + 0.5 * DT * om
        s, k = np.sin(th_m), np.cos(th_m)
        N = np.maximum(G0 + c * s * al + c * k * om**2, 0.0)
        # generalised coordinates (x, θ): mass matrix [[1, -ck], [-ck, J + c²]], no contact friction yet
        d = J + c**2 - (c * k) ** 2
        f1, f2 = -c * s * om**2, -G0 * c * s
        dv, do = DT * ((J + c**2) * f1 + c * k * f2) / d, DT * (c * k * f1 + f2) / d
        # rolling friction: up to what the shared cone leaves (share from the last step's traction)
        M = J + r**2 + c**2 - 2 * r * c * k
        slide = v - r * om
        share = np.where(np.abs(q) < 1, np.sqrt(1 - np.minimum(q**2, 1)),
                         np.abs(mr * om) / np.sqrt((mu * slide) ** 2 + (mr * om) ** 2 + 1e-18))  # fmt: skip
        lim = DT * mr * N * share
        y = 1 / (1 + KAPPA * M * (mu / mr) ** 2) if soft else 1.0
        br = 1 - (1 - b) ** y if soft else b
        T = np.clip(-M * (br * om - y * DT * G0 * c * s / M), -lim, lim)
        dv, do = dv + c * k * T / d, do + T / d
        # table traction (along x, spin effect −r)
        iv, io = (J + c**2 - c * k * r) / d, (c * k - r) / d
        P = -dd * (b * slide + dv - r * do) / (iv - r * io)
        lim = np.maximum(mu * N * DT, 1e-12)
        q = np.clip(P / lim, -1, 1)
        v1, o1 = v + dv + iv * q * lim, om + do + io * q * lim
        al = (o1 - om) / DT
        x, th = x + 0.5 * DT * (v + v1), th + 0.5 * DT * (om + o1)
        v, om = v1, o1
    return X, A


@cache
def _lib():
    """`track` in C (rocktrack.c), compiled once per source version into the user's temporary folder."""
    src = Path(__file__).with_name("rocktrack.c")
    out = (
        Path(tempfile.gettempdir()) / f"rocktrack_{os.getuid()}_{hashlib.sha256(src.read_bytes()).hexdigest()[:16]}.so"
    )
    if not out.exists():
        tmp = out.with_suffix(f".{os.getpid()}")
        subprocess.run(["cc", "-O3", "-shared", "-fPIC", "-o", str(tmp), str(src), "-lm"], check=True)
        tmp.rename(out)
    f = ctypes.CDLL(str(out)).track
    arr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    f.argtypes, f.restype = (
        [arr, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_double, arr, arr],
        None,
    )
    return f


def track_c(p, r, n):
    """p: (m, 9) rows of 5 shared unknowns and (x, v, angle, spin) at the start."""
    p = np.ascontiguousarray(p, float)
    X, A = np.empty((len(p), n)), np.empty((len(p), n))
    _lib()(p, len(p), r, DT, n, KAPPA, X, A)
    return X, A


def body_angle(quat):
    """Rotation of a cylinder lying across the y direction: angle of its body x axis, in the model's convention."""
    R = Rotation.from_quat(np.roll(quat, -1, 1)).as_matrix()
    a = R[:, :, 2]
    t = np.c_[-a[:, 1], a[:, 0], 0 * a[:, 0]]
    t *= np.where(t[:, 1:2] < 0, -1, 1) / np.linalg.norm(t, axis=1, keepdims=True)
    return np.arctan2(-(R[:, :, 0] * t).sum(1), -R[:, 2, 0])


def residuals(p, bouts, r):
    """(n_candidates, 2·samples) errors in units of the sensor noise."""
    out = []
    for k, (t, x, a) in enumerate(bouts):
        T = int(t[-1] / DT) + 2
        X, A = track_c(np.c_[p[:, :NG], p[:, NG + 4 * k : NG + 4 + 4 * k]], r, T)
        j = np.minimum((t / DT).astype(int), T - 2)
        w = t / DT - j
        ea = (A[:, j] * (1 - w) + A[:, j + 1] * w - a + np.pi) % (2 * np.pi) - np.pi
        out += [(X[:, j] * (1 - w) + X[:, j + 1] * w - x) / SD_X, ea / SD_A]
    return np.hstack(out)


def chi2(p, bouts, r):
    """Misfit: squared near zero, linear beyond 4 SD, so one bad sample or a late slip cannot dominate."""
    u = np.abs(residuals(p, bouts, r))
    return np.where(u < 4, u**2, 8 * u - 16).sum(1)


def _polish(p, bouts, r, n_iter=8):
    """Levenberg-Marquardt from the search's answer; returns the answer and its SDs (weak priors on μ and τ)."""
    n = len(p)
    h = np.r_[1e-3, 1e-3, 1e-3, 1e-3, 1e-3, [1e-5, 1e-4, 1e-3, 1e-2] * (len(bouts))]
    prior = np.r_[1 / 3.0, 1 / 3.0, 0, 1 / 0.7, 1 / 0.5, np.zeros(n - NG)] ** 2
    lo, hi = (np.r_[b, np.full(n - NG, s * np.inf)] for b, s in ((LO, -1), (HI, 1)))
    best, lam = chi2(p[None], bouts, r)[0], 1.0
    for _ in range(n_iter):
        R = residuals(np.vstack([p, p + np.diag(h), p - np.diag(h)]), bouts, r)
        Jm = ((R[1 : n + 1] - R[n + 1 :]) / (2 * h[:, None])).T
        w = np.minimum(1, 4 / np.maximum(np.abs(R[0]), 1e-9))
        H, g = (Jm * w[:, None]).T @ Jm, (Jm * w[:, None]).T @ R[0]
        S = np.diag(H) + 1e-9
        lams = lam * np.array([0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
        q = np.array([np.clip(p - np.linalg.solve(H + np.diag(v * S), g), lo, hi) for v in lams])
        c = chi2(q, bouts, r)
        i = int(np.argmin(c))
        if c[i] >= best:
            break
        p, best, lam = q[i], c[i], max(lams[i], 1e-4)
    return p, np.sqrt(np.diag(np.linalg.inv(H + np.diag(prior + 1e-9)))), best


def _start(bout, r):
    t, x, a = bout
    n = min(3, len(t) - 1)
    v = (x[n] - x[0]) / (t[n] - t[0])
    return [x[0], v, a[0], v / r], [SD_X, 0.08, SD_A, 0.15 / r]


def _search(bouts, r, rng, mu, sd, n_iter, pb=None, n_cand=300):
    """Cross-entropy search from N(mu, sd²). Returns (mean, SD, lowest misfit, its candidate)."""
    lo, hi = (np.r_[b, np.full(len(mu) - NG, s * np.inf)] for b, s in ((LO, -1), (HI, 1)))
    cb = np.inf
    for _ in range(n_iter):
        p = np.clip(mu + sd * rng.normal(size=(n_cand, len(mu))), lo, hi)
        if pb is not None:
            p[0] = pb
        c = chi2(p, bouts, r)
        o = np.argsort(c)
        if c[o[0]] < cb:
            cb, pb = c[o[0]], p[o[0]].copy()
        el = p[o[: n_cand // 10]]
        mu, sd = 0.2 * mu + 0.8 * el.mean(0), 0.2 * sd + 0.8 * el.std(0) + 1e-5
    return mu, sd, cb, pb


def fit(bouts, r, rng, starts=4):
    """``bouts``: [(t, x, body angle)], the easiest one first: it is fitted alone, the others start from its answer,
    and a last search fits all of them together. Returns (log μ_r, log c/r, φ, log μ, log τ, χ² per sample,
    SDs of the first two)."""
    g0, s0 = np.array([np.log(6e-4), np.log(0.12), 0.0, np.log(0.3), -3.8]), np.array([0.8, 0.7, 0.7, 0.7, 0.5])
    b0, sb = _start(bouts[0], r)
    st = []
    for s in range(starts):  # the heavy-side angle is periodic: try separate quarters, then refine the best one
        g = g0 + np.eye(NG)[2] * 2 * np.pi * s / starts
        st.append(_search(bouts[:1], r, rng, np.r_[g, b0], np.r_[s0, sb], 5))
    m, sd, cb, pb = min(st, key=lambda q: q[2])
    _, _, cb, pb = _search(bouts[:1], r, rng, m, sd, 18, pb)
    if len(bouts) > 1:
        wide = np.array([0.4, 0.25, 0.3, 0.6, 0.4])
        parts, sds = [pb], [np.r_[wide * 0.6, np.array(sb) * 0.5]]
        for b in bouts[1:]:
            m1, s1 = _start(b, r)
            q = _search([b], r, rng, np.r_[pb[:NG], m1], np.r_[wide, s1], 14)[3]
            parts.append(q[NG:])
            sds.append(np.array(s1) * 0.3)
        _, _, cb, pb = _search(bouts, r, rng, np.concatenate(parts), np.concatenate(sds), 16)
    pb, sd, cb = _polish(pb, bouts, r)
    return np.r_[pb[:NG], cb / sum(2 * len(b[0]) for b in bouts), sd[:2]]
