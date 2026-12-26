"""Rolling friction of a lopsided ball, or cylinder on its side, allowing it to slide (E0c-N).

`rollfit` assumes rolling without slip and uses positions only. This model adds
 - sliding: speed x' and spin θ' are separate, coupled by table friction μ;
 - soft contact, as MuJoCo has it (F-56);
 - the seen rotation of the body, so the heavy side's direction is one shared unknown (cylinder) or known (a ball
   rests on its heavy side, which is its body −z), not one unknown per bout.
Unit mass, radius r, CoM offset c, contact plane fixed; heavy side straight down at θ = 0, rolling towards +x raises θ.
Contact follows MuJoCo's elliptic cone: sliding and rolling friction share one budget (Ft/μ)² + (τ/μ_r)² ≤ N².
The spin inertia uses the generator's mass layout, as in `rollfit`. Gravity is taken as 9.81.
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

DT, G0, W, D = 0.01, 9.81, 0.7, 0.95
K_SHAPE = {"cylinder": 0.5, "sphere": 0.4}
# Contact softness (1 − d)/d per contact point. Cylinder: set on noise-free tracks (p0_cylinder_roll, objects 0-239);
# sphere: one contact point at d = 0.9.
KAPPA = {"cylinder": 0.041, "sphere": 0.11}
# shared unknowns: log μ_r (m), log c/r, heavy-side angle φ, log μ, log τ_contact; then (x, v, angle, spin) per bout
NG = 5
LO = np.r_[np.log(1e-4), np.log(1e-3), -np.inf, np.log(0.05), -4.7]
HI = np.r_[np.log(4e-3), np.log(0.35), np.inf, np.log(1.2), -2.9]
SD_X, SD_A = 0.003, np.radians(3.0)
N_OUT = NG + 3
GOOD, BAD = 1.3, 2.0  # χ² per sample: 1 = sensor noise only


def track(p, r, n, shape="cylinder"):
    """Reference model: positions and body angles (n_candidates, n) every DT; p rows: 5 shared + 4 start values.

    Friction inside the cone removes speed at the finite rate b = 2/(D·τ_contact), as MuJoCo's contact does, so slow
    motion creeps instead of sticking. For rolling friction MuJoCo scales the softness by (μ/μ_r)², so slow rolling
    meets a weak, speed-proportional resistance and only fast rolling meets the full μ_r·N."""
    mr, c, ph, mu = np.exp(p[:, 0]), np.exp(p[:, 1]) * r, p[:, 2], np.exp(p[:, 3])
    b = 1 - np.exp(-2 * DT / (D * np.exp(p[:, 4])))  # share of the sliding speed removed per step
    e = c / r
    J = r**2 * ((1 - W) * K_SHAPE[shape] + e**2 * ((1 - W) + W * (1 / W - 1) ** 2))
    x, v, th, om = p[:, 5].copy(), p[:, 6].copy(), p[:, 7] + ph, p[:, 8].copy()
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
        y = 1 / (1 + KAPPA[shape] * M * (mu / mr) ** 2)
        T = np.clip(-M * ((1 - (1 - b) ** y) * om - y * DT * G0 * c * s / M), -lim, lim)
        dv, do = dv + c * k * T / d, do + T / d
        # table traction (along x, spin effect −r)
        iv, io = (J + c**2 - c * k * r) / d, (c * k - r) / d
        P = -D * (b * slide + dv - r * do) / (iv - r * io)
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
    flags = ["-O3", "-ffast-math", "-shared", "-fPIC"]
    key = hashlib.sha256(src.read_bytes() + " ".join(flags).encode()).hexdigest()[:16]
    out = Path(tempfile.gettempdir()) / f"rocktrack_{os.getuid()}_{key}.so"
    if not out.exists():
        tmp = out.with_suffix(f".{os.getpid()}")
        subprocess.run(["cc", *flags, "-o", str(tmp), str(src), "-lm"], check=True)
        tmp.rename(out)
    f = ctypes.CDLL(str(out)).track
    arr, num, count = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS"), ctypes.c_double, ctypes.c_int
    f.argtypes, f.restype = [arr, count, num, num, num, count, num, arr, arr], None
    return f


def track_c(p, r, n, shape="cylinder"):
    p = np.ascontiguousarray(p, float)
    X, A = np.empty((len(p), n)), np.empty((len(p), n))
    _lib()(p, len(p), r, K_SHAPE[shape], DT, n, KAPPA[shape], X, A)
    return X, A


def body_angle(quat, shape="cylinder"):
    """Seen rotation in the model's convention. Cylinder (rolling along y): angle of its body x axis. Ball (rolling
    along x): angle of its body −z axis, the side it rests on, so 0 means heavy side down."""
    R = Rotation.from_quat(np.roll(quat, -1, 1)).as_matrix()
    if shape == "sphere":
        return np.arctan2(R[:, 0, 2], R[:, 2, 2])
    a = R[:, :, 2]
    t = np.c_[-a[:, 1], a[:, 0], 0 * a[:, 0]]
    t *= np.where(t[:, 1:2] < 0, -1, 1) / np.linalg.norm(t, axis=1, keepdims=True)
    return np.arctan2(-(R[:, :, 0] * t).sum(1), -R[:, 2, 0])


def residuals(p, bouts, r, shape):
    """(n_candidates, 2·samples) errors in units of the sensor noise. ``bouts``: [(t, x, body angle)]."""
    out = []
    for k, (t, x, a) in enumerate(bouts):
        T = int(t[-1] / DT) + 2
        X, A = track_c(np.c_[p[:, :NG], p[:, NG + 4 * k : NG + 4 + 4 * k]], r, T, shape)
        j = np.minimum((t / DT).astype(int), T - 2)
        w = t / DT - j
        ea = (A[:, j] * (1 - w) + A[:, j + 1] * w - a + np.pi) % (2 * np.pi) - np.pi
        out += [(X[:, j] * (1 - w) + X[:, j + 1] * w - x) / SD_X, ea / SD_A]
    return np.clip(np.nan_to_num(np.hstack(out), nan=1e6), -1e6, 1e6)  # a diverging candidate is just a bad fit


def loss(R):
    """Squared near zero, linear beyond 4 SD, so one bad sample or a late slip cannot dominate."""
    u = np.abs(R)
    return np.where(u < 4, u**2, 8 * u - 16).sum(1)


class Fitter:
    """Shared unknowns for all bouts of one object, plus a start state per bout."""

    def __init__(self, r: float, shape: str, rng):
        self.r, self.shape, self.rng = r, shape, rng
        ball = shape == "sphere"  # its heavy-side angle is known up to a small settling error
        self.g0 = np.array([np.log(6e-4), np.log(0.08 if ball else 0.12), 0.0, np.log(0.3), -3.8])
        self.s0 = np.array([0.8, 0.7, 0.05 if ball else 0.7, 0.7, 0.5])
        self.starts = 1 if ball else 4
        self.lo, self.hi = LO.copy(), HI.copy()
        if ball:
            self.lo[2], self.hi[2] = -0.15, 0.15

    def _chi2(self, p, bouts):
        return loss(residuals(p, bouts, self.r, self.shape))

    def _bounds(self, n):
        return np.r_[self.lo, np.full(n - NG, -np.inf)], np.r_[self.hi, np.full(n - NG, np.inf)]

    def _start(self, bout):
        t, x, a = bout
        n = min(3, len(t) - 1)
        v = (x[n] - x[0]) / (t[n] - t[0])
        return np.array([x[0], v, a[0], v / self.r]), np.array([SD_X, 0.08, SD_A, 0.15 / self.r])

    def _search(self, bouts, mu, sd, n_iter, pb=None, n_cand=300):
        """Cross-entropy search from N(mu, sd²). Returns (mean, SD, lowest misfit, its candidate)."""
        lo, hi = self._bounds(len(mu))
        cb = np.inf
        for _ in range(n_iter):
            p = np.clip(mu + sd * self.rng.normal(size=(n_cand, len(mu))), lo, hi)
            if pb is not None:
                p[0] = pb
            c = self._chi2(p, bouts)
            o = np.argsort(c)
            if c[o[0]] < cb:
                cb, pb = c[o[0]], p[o[0]].copy()
            el = p[o[: n_cand // 10]]
            mu, sd = 0.2 * mu + 0.8 * el.mean(0), 0.2 * sd + 0.8 * el.std(0) + 1e-5
        return mu, sd, cb, pb

    def _polish(self, p, bouts, n_iter=8):
        """Levenberg-Marquardt from the search's answer; returns the answer, its SDs (weak priors) and the misfit."""
        n = len(p)
        h = np.r_[np.full(NG, 1e-3), np.tile([1e-5, 1e-4, 1e-3, 1e-2], len(bouts))]
        prior = np.r_[1 / 3.0, 1 / 3.0, 20.0 if self.starts == 1 else 0.0, 1 / 0.7, 1 / 0.5, np.zeros(n - NG)] ** 2
        lo, hi = self._bounds(n)
        best, lam = self._chi2(p[None], bouts)[0], 1.0
        for _ in range(n_iter):
            R = residuals(np.vstack([p, p + np.diag(h), p - np.diag(h)]), bouts, self.r, self.shape)
            Jm = ((R[1 : n + 1] - R[n + 1 :]) / (2 * h[:, None])).T
            w = np.minimum(1, 4 / np.maximum(np.abs(R[0]), 1e-9))[:, None]
            H, g = (Jm * w).T @ Jm, (Jm * w).T @ R[0]
            lams = lam * np.array([0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
            S = np.diag(H) + 1e-9
            q = np.array([np.clip(p - np.linalg.solve(H + np.diag(v * S + 1e-9), g), lo, hi) for v in lams])
            c = self._chi2(q, bouts)
            i = int(np.argmin(c))
            if c[i] >= best:
                break
            p, best, lam = q[i], c[i], max(lams[i], 1e-4)
        return p, np.sqrt(np.diag(np.linalg.inv(H + np.diag(prior + 1e-9)))), best

    def _one(self, bout):
        b0, sb = self._start(bout)
        st = []
        for s in range(self.starts):
            g = self.g0 + np.eye(NG)[2] * 2 * np.pi * s / self.starts
            st.append(self._search([bout], np.r_[g, b0], np.r_[self.s0, sb], 5))
        m, sd, _, pb = min(st, key=lambda q: q[2])
        return self._polish(self._search([bout], m, sd, 16, pb)[3], [bout])

    def single(self, bout, tries=5):
        """One bout from scratch: (answer, SDs, χ² per sample). An unknown heavy-side angle is periodic, so quarters are
        tried first. The search can stop in a poor optimum: repeat it while the fit is worse than sensor noise allows
        (at least twice, at most ``tries`` times) and keep the best."""
        best = None
        for k in range(tries):
            p, sd, c = self._one(bout)
            c /= 2 * len(bout[0])
            if best is None or c < best[2]:
                best = (p, sd, c)
            if k and best[2] < GOOD:
                break
        return best

    def joint(self, bouts, singles):
        """All bouts together, started from the shared unknowns of each separate fit; the best fit is kept."""
        if len(bouts) == 1:
            return singles[0]
        wide = np.minimum([0.4, 0.25, 0.3, 0.6, 0.4], self.s0) * 0.6
        sds = np.r_[wide, np.concatenate([self._start(b)[1] * 0.4 for b in bouts])]
        states, best = np.concatenate([q[0][NG:] for q in singles]), None
        for q in singles:
            p, sd, c = self._polish(self._search(bouts, np.r_[q[0][:NG], states], sds, 16)[3], bouts)
            c /= sum(2 * len(b[0]) for b in bouts)
            if best is None or c < best[2]:
                best = (p, sd, c)
        return best


def _row(q):
    """(shared unknowns, χ² per sample, SDs of the first two), with the heavy-side angle in (−π, π]."""
    g = q[0][:NG].copy()
    g[2] = np.pi - (np.pi - g[2]) % (2 * np.pi)
    return np.r_[g, q[2], q[1][:2]]


def fit(bouts, r, rng, shape="cylinder", singles=None):
    """Returns (best row, joint row, separate rows, raw separate fits). The best row is the joint fit, unless the bouts
    disagree (joint χ² per sample ≥ BAD): then the separate fit with the lowest χ², so that one track the model cannot
    explain does not spoil the others."""
    f = Fitter(r, shape, rng)
    singles = singles or [f.single(b) for b in bouts]
    j = f.joint(bouts, singles)
    best = j if j[2] < BAD else min(singles, key=lambda q: q[2])
    return _row(best), _row(j), [_row(q) for q in singles], singles
