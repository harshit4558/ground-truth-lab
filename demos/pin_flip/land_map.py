"""Which touchdowns leave a pin standing? python land_map.py A|B RESTITUTION FRICTION N

X: tilt (rad), spin (rad/s), fall speed and drift (m/s)."""

import sys
from multiprocessing import Pool

import mujoco
import numpy as np
import pin

LO, HI = np.array([-1.0, 3, 0.8, -2.0]), np.array([0.8, 13, 4.2, 2.0])


def work(a):
    k, e, mu, X = a
    m = pin.model(pin.props(pin.COM[k]), e=e, mu=mu)
    d = mujoco.MjData(m)
    return [pin.drop(m, d, *x, pin.COM[k])[0] for x in X]


if __name__ == "__main__":
    k, e, mu, n = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
    X = np.random.default_rng(0).uniform(LO, HI, (n, 4))
    with Pool(4) as p:
        ok = np.concatenate(p.map(work, [(k, e, mu, x) for x in np.array_split(X, 32)]))
    print(f"pin {k}, bounce {e}, friction {mu}: stands {100 * ok.mean():.1f}% of all touchdowns")
    H, *_ = np.histogramdd(X, [6, 4, 3, 8], weights=ok * 1.0)
    N, *_ = np.histogramdd(X, [6, 4, 3, 8])
    P = H / N
    for i in np.argsort(-P.ravel())[:4]:
        a = np.unravel_index(i, P.shape)
        g = [
            np.linspace(*r, q + 1)[[j, j + 1]]
            for r, q, j in zip(zip(LO * [57.3, 1, 1, 1], HI * [57.3, 1, 1, 1], strict=True), P.shape, a)
        ]
        print(
            "   tilt %.0f..%.0f deg, spin %.1f..%.1f, falling %.1f..%.1f, drift %.2f..%.2f" % tuple(np.ravel(g)),
            f"stands {100 * P[a]:.0f}% of {int(N[a])}",
        )
    for j in range(8):
        r = P[:, :, :, j]
        print(
            f"   drift {-2 + j / 2:.1f}..{-1.5 + j / 2:.1f} m/s: best box stands {100 * np.nanmax(r):.0f}%, all boxes {100 * np.nanmean(r):.1f}%"
        )
    np.savez_compressed(f"{pin.__file__[:-6]}maps/map_{k}_{e}_{mu}.npz", X=X, ok=ok)
