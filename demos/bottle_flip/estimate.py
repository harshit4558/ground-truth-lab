"""What the robot can tell from its wrist: water height and empty-bottle weight, updated as it handles the bottle.

It knows the bottle's shape, its own motion, and simulations of six other water heights (coarse grid). It does not know the
water height or the weight of the empty bottle. python estimate.py DIR [CASES]"""

import sys
from pathlib import Path

import numpy as np
from bottle import G
from plan_throw import HOLD

FILL = np.arange(10, 85.01, 0.5)  # mm
SHELL = np.arange(12, 45.01, 1.0) / 1e3  # kg; flat prior on both
RATE, WIN = 100, 0.1  # sensor rate (Hz); readings are averaged over 0.1 s
S_F, S_T, B_F, B_T = (
    0.2,
    0.010,
    0.1,
    0.005,
)  # noise per reading and constant offset: N and N m (the lab's "expected" level)
T_LIFT = 1.0  # the table carries the bottle before this


def windows(d):
    """Water's push at the fingers and the unit-mass shell's, mean per 0.1 s (bottle axes)."""
    s = d["s"]
    t, W, v, om, R = s[:, 0], s[:, 1:7], s[:, 7:10], s[:, 10:13], s[:, 13:].reshape(-1, 3, 3)
    dt = t[1] - t[0]
    acc = np.gradient(v, dt, axis=0) + [0, 0, G]
    f = -np.einsum("nji,nj->ni", R, acc)
    w = np.einsum("nji,nj->ni", R, om)
    al, inertia = np.gradient(w, dt, axis=0), d["I"]
    tq = -(al * inertia + np.cross(w, w * inertia)) - np.cross([0, 0, HOLD - float(d["zc"])], f)
    U = np.concatenate([f, tq], 1)
    k = (t / WIN).astype(int)
    n = int(t[-1] / WIN)
    mean = lambda x: np.stack([x[k == i].mean(0) for i in range(n)])  # noqa: E731
    return (np.arange(n) + 1) * WIN, mean(W), mean(U)


def library(folder):
    L = {}
    for p in sorted(Path(folder).glob("lib_*.npz")):
        d = np.load(p)
        L[float(d["fill"])] = windows(d)
    f = np.array(sorted(L))
    W = np.stack([L[x][1] for x in f])
    return f, W, L[f[0]][2]


def interp(f, W, x):
    """Smooth curve through the simulated water heights, per time and channel."""
    from scipy.interpolate import PchipInterpolator

    return PchipInterpolator(f, W, axis=0, extrapolate=True)(x)


def model_error(f, W):
    """How far interpolation is off, from leaving out each inner height in turn (per time and channel)."""
    e = [interp(np.delete(f, i), np.delete(W, i, 0), f[i]) - W[i] for i in range(1, len(f) - 1)]
    return np.sqrt(np.mean(np.square(e), 0))


class Belief:
    def __init__(self, folder):
        self.f, W, self.U = library(folder)
        self.W = interp(self.f, W, FILL)
        self.err = model_error(self.f, W)

    def update(self, y):
        """Posterior after each 0.1 s, shape (time, fill, shell). Offsets are marginalised by a broad extra covariance."""
        n = len(y)
        s = np.r_[np.full(3, S_F), np.full(3, S_T)] / np.sqrt(RATE * WIN)
        b = np.r_[np.full(3, B_F), np.full(3, B_T)]
        M = self.W[:, None] + SHELL[None, :, None, None] * self.U[None, None]
        lp, out = np.zeros(M.shape[:2]), []
        a, c, q = np.zeros(M.shape[:2] + (6,)), np.zeros(6), np.zeros(M.shape[:2] + (6,))
        for i in range(n):
            if (i + 0.5) * WIN > T_LIFT:
                v = s**2 + self.err[i] ** 2 * 5  # neighbouring readings share the model error: count it as one in five
                r = y[i] - M[:, :, i]
                a, c, q = a + r / v, c + 1 / v, q + r * r / v
                lp = -0.5 * (q - a**2 / (c + 1 / b**2)).sum(-1)
            p = np.exp(lp - lp.max())
            out.append(p / p.sum())
        return np.array(out)


def observe(d, shell, rng):
    t, W, U = windows(d)
    y = W + shell * U
    s = np.r_[np.full(3, S_F), np.full(3, S_T)] / np.sqrt(RATE * WIN)
    return t, y + rng.normal(size=6) * np.r_[np.full(3, B_F), np.full(3, B_T)] + rng.normal(size=y.shape) * s


def summary(p):
    m = p.sum(-1)
    c = np.cumsum(m, -1)
    pick = lambda q: np.array([np.interp(q, k, FILL) for k in c])  # noqa: E731
    return m @ FILL, pick(0.025), pick(0.975), p.sum(-2) @ SHELL * 1e3


def main(folder, cases=200):
    B, d = Belief(folder), np.load(Path(folder) / "true.npz")
    truth = float(d["fill"])
    rng = np.random.default_rng(1)
    E, C, Wd = [], [], []
    for k in range(cases):
        t, y = observe(d, 0.026 if k == 0 else rng.uniform(0.016, 0.040), rng)
        m, lo, hi, sh = summary(B.update(y))
        E.append(m - truth), C.append((lo <= truth) & (truth <= hi)), Wd.append(hi - lo)
        if k == 0:
            for name, x in (
                ("start", 0.5),
                ("lifted and held", 1.8),
                ("tilted", 3.5),
                ("back upright", 4.4),
                ("shaken", 6.8),
            ):
                i = int(x / WIN) - 1
                print(
                    f"{name:16s} water {m[i]:.1f} mm, 95% range {lo[i]:.1f} to {hi[i]:.1f}; empty bottle {sh[i]:.1f} g (true: {truth:.0f} mm, 26 g)"
                )
    E, C, Wd = np.array(E), np.array(C), np.array(Wd)
    for name, x in (("lifted", 1.8), ("tilted", 3.5), ("shaken", 6.8)):
        i = int(x / WIN) - 1
        print(
            f"{cases} noisy repeats, random empty weight, after {name}: typical error {np.sqrt(np.mean(E[:, i] ** 2)):.1f} mm, offset {E[:, i].mean():+.1f}, range width {Wd[:, i].mean():.1f} mm, range holds the truth {100 * C[:, i].mean():.0f}%"
        )


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 200)
