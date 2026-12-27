"""The robot lifts a pin, tilts it both ways and shakes it, and works out the balance point from its wrist readings.

It knows the pin's outside and its own motion. It is not told the weight, the balance point or the inertia.
python feel.py A|B [REPEATS]"""

import sys

import numpy as np
import pin
import sim
from plan import P

sys.path.append(str(P.HERE))
import reach  # noqa: E402  (arm poses; uses the same FR3 limits)

TABLE = 0.48
STAND = np.array([0.47, -0.30])  # where the unknown pin stands, on its own small table of the same height
GRIP = reach.GRIP0
LEGS = [("lift", 1.0), ("hold", 0.6), ("tilt", 0.9), ("hold tilted", 0.5), ("tilt the other way", 1.3), ("hold tilted", 0.5),
        ("back", 0.9), ("shake", 1.2), ("hold", 0.4)]  # fmt: skip
RATE = 100
S_F, S_T, B_F, B_T = (
    0.2,
    0.010,
    0.1,
    0.005,
)  # sensor noise per reading and constant offset (N, N m): the lab's "expected" level


def smooth(s):
    s = np.clip(s, 0, 1)
    return s**3 * (10 - 15 * s + 6 * s * s)


def poses(near):
    arm = P.Arm()
    d = np.r_[STAND, 0] / np.hypot(*STAND)
    p = np.r_[STAND, TABLE + pin.HOLD]
    grasp = reach.solve(arm, p, [0, 0, 1], near, d)
    q = grasp[1]
    lift = reach.solve(arm, p + [0, 0, 0.12], [0, 0, 1], q, d, tries=3)
    before = reach.solve(arm, p - 0.13 * d, [0, 0, 1], q, d, tries=3)
    a, b = lift[1].copy(), lift[1].copy()
    k = 0.9 if lift[1][6] < 1.0 else 0.6
    a[6] += min(k, P.QMAX[6] - 0.1 - a[6])
    b[6] -= min(0.9, b[6] - P.QMIN[6] - 0.1)
    return dict(before=before[1], grasp=q, lift=lift[1], tilt=a, tilt2=b, miss=max(x[2] for x in (grasp, lift, before)))


class Path:
    def __init__(self, near):
        self.p = q = poses(near)
        ends = [q["lift"], q["lift"], q["tilt"], q["tilt"], q["tilt2"], q["tilt2"], q["lift"], q["lift"], q["lift"]]
        self.legs, a, t = [], q["grasp"], 0.0
        for (n, dur), b in zip(LEGS, ends, strict=True):
            self.legs.append((n, t, dur, a, b))
            a, t = b, t + dur
        self.T = t

    def q(self, t):
        for n, t0, dur, a, b in self.legs:
            if t <= t0 + dur or t0 + dur >= self.T - 1e-9:
                s = (t - t0) / dur
                y = a + (b - a) * smooth(s)
                if n == "shake":
                    u = np.clip(s, 0, 1)
                    y = y.copy()
                    y[6] += 0.03 * np.sin(2 * np.pi * 2.5 * (t - t0)) * smooth(u / 0.25) * smooth((1 - u) / 0.25)
                return y

    def ref(self, t, e=1e-3):
        a, b, c = self.q(max(t - e, 0)), self.q(t), self.q(t + e)
        return b, (c - a) / (2 * e), (c - 2 * b + a) / e**2


def handle(path, com, belief=0.075):
    """Run the handling. Returns the arm's motion and, at 100 Hz, the regressor of the wrench at the fingers."""
    r = sim.Robot(com, belief, GRIP, q0=path.q(0))
    dt, L, K = sim.DT, [], []
    for i in range(int(round(path.T / dt))):
        r.step(*path.ref(i * dt))
        if i % 4 == 0:
            p, R, v, w = r.held()
            L.append((r.d.time, r.d.qpos.copy(), p, R))
            K.append(np.r_[r.d.time, v + np.cross(w, R[:, 2] * pin.HOLD), w, R.ravel()])
    K = np.array(K)
    h = K[1, 0] - K[0, 0]
    a, al = np.gradient(K[:, 1:4], h, axis=0), np.gradient(K[:, 4:7], h, axis=0)
    Y = np.zeros((len(K), 6, 4))  # weight, weight times offset, inertia across, inertia along (about the fingers)
    for i, k in enumerate(K):
        R = k[7:].reshape(3, 3)
        g, w, b = R.T @ (a[i] + [0, 0, pin.G]), R.T @ k[4:7], R.T @ al[i]
        z = np.array([0, 0, 1.0])
        Y[i, :3, 0] = g
        Y[i, :3, 1] = np.cross(b, z) + np.cross(w, np.cross(w, z))
        Y[i, 3:, 1] = np.cross(z, g)
        for c, D in ((2, np.array([1.0, 1, 0])), (3, z)):
            Y[i, 3:, c] = D * b + np.cross(w, D * w)
    n = int(round(1 / RATE / h))
    m = len(Y) // n
    return L, K[: m * n, 0].reshape(m, n).mean(1), Y[: m * n].reshape(m, n, 6, 4).mean(1), r


def truth(com):
    p = pin.props(com)
    s = com - pin.HOLD
    return np.array([p["m"], p["m"] * s, p["It"] + p["m"] * s * s, p["Ia"]])


def readings(Y, com, rng):
    s = np.r_[np.full(3, S_F), np.full(3, S_T)]
    b = np.r_[np.full(3, B_F), np.full(3, B_T)] * rng.normal(size=6)
    return Y @ truth(com) + b + rng.normal(size=(len(Y), 6)) * s


def estimate(t, Y, y, lifted=1.0):
    """Bayesian linear fit, updated reading by reading; sensor offsets are unknowns too. Balance point and its spread (m)."""
    prior = np.r_[0.5, 0.06, 0.02, 0.002, np.full(3, B_F), np.full(3, B_T)]
    mean = np.r_[0.4, -0.4 * 0.07, 0.003, 0.0002, np.zeros(6)]
    A, b = np.diag(1 / prior**2), mean / prior**2
    s = 1 / np.r_[np.full(3, S_F), np.full(3, S_T)]
    out = []
    for ti, Yi, yi in zip(t, Y, y, strict=True):
        if ti > lifted:
            X = np.hstack([Yi, np.eye(6)]) * s[:, None]
            A, b = A + X.T @ X, b + X.T @ (yi * s)
        C = np.linalg.inv(A)
        m = C @ b
        j = np.r_[-m[1] / m[0] ** 2, 1 / m[0]]
        out.append((pin.HOLD + m[1] / m[0], np.sqrt(j @ C[:2, :2] @ j), m[0], np.sqrt(C[0, 0])))
    return np.array(out)


if __name__ == "__main__":
    path = Path(np.array([-0.9, -0.6, 1.3, -2.1, -0.1, 2.9, -2.5]))
    q = np.array([path.ref(t) for t in np.arange(0, path.T, 0.005)])
    lim = np.array([P.speed_limits(x) for x in q[:, 0]])
    f = np.maximum(q[:, 1] / np.maximum(lim[:, 1], 1e-6), q[:, 1] / np.minimum(lim[:, 0], -1e-6)).max()
    print(
        f"poses miss {1e3 * path.p['miss']:.1f} mm; speed {100 * f:.0f}% of limit, acceleration {np.abs(q[:, 2]).max():.1f} of 10; self-contact {max(P.Arm().clearance(x) for x in q[::40, 0]):.3f}; tilts {np.degrees(path.p['tilt'][6] - path.p['lift'][6]):.0f}, {np.degrees(path.p['tilt2'][6] - path.p['lift'][6]):.0f} deg; {path.T:.1f} s"
    )
    for k in sys.argv[1]:
        c = pin.COM[k]
        L, t, Y, r = handle(path, c)
        E = np.array([estimate(t, Y, readings(Y, c, np.random.default_rng(s))) for s in range(int(sys.argv[2]))])
        for name, x in (("lifted", 1.6), ("tilted", 3.0), ("tilted both ways", 4.8), ("shaken", path.T)):
            i = min(int(x * RATE), len(t)) - 1
            e = 1e3 * (E[:, i, 0] - c)
            print(
                f"pin {k} ({1e3 * c:.0f} mm) {name:17s} first run {1e3 * E[0, i, 0]:.1f} +- {1e3 * E[0, i, 1]:.1f} mm; {len(E)} runs: typical error {np.sqrt((e**2).mean()):.2f} mm, inside 95% range {100 * (np.abs(e) < 1960 * E[:, i, 1]).mean():.0f}%"
            )
