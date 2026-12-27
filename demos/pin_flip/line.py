"""Search throws in the vertical plane through the base and the target (joints 2, 4, 6). python line.py OUT.json"""

import json, sys, time
from multiprocessing import Pool

import numpy as np, plan
from plan import P

G = np.radians(135)


def job(a):
    com, seed, sec, dist, gap = a
    rng, arm, chance = np.random.default_rng(seed), P.Arm(), plan.Chance(com)
    lo = np.r_[P.QMIN[[1, 3, 5]] + 0.1, -P.VMAX[[1, 3, 5]]]
    hi = np.r_[P.QMAX[[1, 3, 5]] - 0.1, P.VMAX[[1, 3, 5]]]

    def full(y, s):
        x = np.zeros(16)
        x[14] = G
        x[[1, 3, 5]] = y[:3]
        x[[8, 10, 12]] = y[3:]
        x[6] = s
        return x

    def ev(y, s, f=False):
        x = full(y, s)
        r = plan.evaluate(arm, chance, x, com, dist, 0.2, True, gap)
        if r is None:
            return (plan.evaluate(arm, chance, x, com, dist, 0.2, False, gap), None)
        q, qd = x[:7], x[7:14]
        h = arm.release(q, qd, G)["p"]
        c = r["c"]
        u = c[:2] / np.hypot(*c[:2])
        side = abs(h[0] * u[1] - h[1] * u[0])
        back = h[:2] @ u - np.hypot(*c[:2])
        return r["score"] - 60 * r["pen"] - 200 * max(0, back + gap - 0.03 if gap else back + 0.3), dict(
            r, side=side, along=back, hz=h[2]
        )

    best = (-1e9,)
    t0 = time.time()
    while time.time() - t0 < sec:
        s = [np.pi / 4, -3 * np.pi / 4][rng.integers(2)]
        X = rng.uniform(lo, hi, (400, 6))
        F = [ev(y, s)[0] for y in X]
        i = int(np.argmax(F))
        y, f, sg = X[i], F[i], 0.2
        for _ in range(3000):
            z = np.clip(y + sg * (hi - lo) / 2 * rng.normal(size=6) * (rng.random(6) < 0.6), lo, hi)
            g = ev(z, s)[0]
            if g > f:
                y, f, sg = z, g, min(sg * 1.3, 0.4)
            else:
                sg = max(sg * 0.97, 1e-4)
            if sg <= 1e-4:
                break
        if f > best[0]:
            best = (f, y, s)
    return a, best[0], full(best[1], best[2]).tolist(), ev(best[1], best[2])[1]


if __name__ == "__main__":
    J = [
        (c, s, 60.0, d, g)
        for s, (d, g) in enumerate(((1.0, 0.5), (0.9, 0.4), (1.0, 0.4), (None, None)))
        for c in (0.0607, 0.0904)
    ]
    with Pool(7) as p:
        R = p.map(job, J, chunksize=1)
    json.dump([(r[0], r[1], r[2]) for r in R], open(sys.argv[1], "w"))
    for a, f, x, r in R:
        x = np.array(x)
        print(
            a,
            "value %.0f" % f,
            r
            and {
                k: np.round(r[k], 3).tolist()
                for k in (
                    "chance",
                    "pen",
                    "dist",
                    "gap",
                    "along",
                    "hz",
                    "T",
                    "spin",
                    "fall",
                    "drift",
                    "tilt",
                    "air",
                    "hand",
                )
            },
            "qd246",
            x[[8, 10, 12]].round(1),
            "q246",
            x[[1, 3, 5]].round(2),
        )
