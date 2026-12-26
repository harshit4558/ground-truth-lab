"""Known-answer checks of the water solver. python check_fluid.py [still|slosh H|free H|all]"""

import sys
import time

import numpy as np
from bottle import Bottle, G

CYL = np.array([(0, 0.0315), (0.075, 0.0315)])


def still():
    b = Bottle(0.06, h=0.0026)
    w0 = b.totals()["m"] * G
    for _ in range(300):
        b.held(4e-4, np.zeros(3), np.zeros(3))
    u = max(np.abs(w[1:-1, 1:-1, 1:-1]).max() for w in b.w)
    print(
        f"still: push on bottle {b.F[2]:.5f} N, weight {-w0:.5f} N, max speed {u:.1e} m/s, side {np.abs(b.F[:2]).max():.1e}"
    )


def slosh(h, dt=5e-4, H=0.04, T=0.5):
    b = Bottle(H, h=h, profile=CYL, tilt=(0.06, 0))
    x, t0 = [], time.time()
    for _ in range(int(T / dt)):
        b.held(dt, np.zeros(3), np.zeros(3))
        x.append(b.totals()["com"][0])
    x = np.array(x)
    s = np.nonzero(x[1:] * x[:-1] < 0)[0]
    z = (s + x[s] / (x[s] - x[s + 1])) * dt
    f = 0.5 / np.diff(z).mean()
    k = 1.8412 / 0.0315
    f0 = np.sqrt(G * k * np.tanh(k * H)) / 2 / np.pi
    print(
        f"slosh h={h * 1e3:.2f} mm, dt {dt * 1e3:.2f} ms: {f:.3f} Hz, formula {f0:.3f} Hz ({100 * (f / f0 - 1):+.1f}%), swing kept {np.abs(x[-int(0.26 / dt) :]).max() / np.abs(x[: int(0.2 / dt)]).max():.2f}, {time.time() - t0:.0f} s"
    )


def free(h, dt=4e-4, T=0.3):
    b = Bottle(0.06, h=h)
    b.set_motion(np.array([0.3, 0, 2.5]), np.array([0, 12.0, 0]))

    def tot():
        q, R = b.totals(), b.R
        P = R @ (q["p"] + b.mass * b.v)
        M = q["m"] + b.mass
        c = q["m"] * q["com"] / M  # joint mass centre from the shell's centre
        L = R @ (q["L"] + b.I * b.om - np.cross(c, q["p"] + b.mass * b.v))
        return P, L, M

    P0, L0, M = tot()
    t0, its = time.time(), []
    for _ in range(int(T / dt)):
        its.append(b.free(dt))
    P, L, _ = tot()
    P[2] += M * G * b.t
    print(
        f"free h={h * 1e3:.2f} mm: momentum {P0.round(4)} -> {P.round(4)}, spin momentum {(1e3 * L0).round(3)} -> {(1e3 * L).round(3)} g m2/s, spin rate {b.om.round(2)}, surface shift total {b.surface_shift * 1e3:.2f} mm, solver its {np.mean(its):.0f}/{max(its)}, {time.time() - t0:.0f} s"
    )


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "still":
        still()
    else:
        {"slosh": slosh, "free": free}[a[0]](*[float(q) / 1e3 for q in a[1:]])
