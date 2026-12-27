"""Search a flip throw of the FR3 that puts a pin upright on a target, inside Franka's published limits.

python plan.py COM_MM SEED SECONDS OUT.json [DIST_M TABLE_Z GAP_M] [START.json ...]   (0 = free)
GAP: horizontal distance from the fingers at release to the landing point, across which the pin must fly.
The pin's balance point is an input: the robot's own estimate, or the true value for a test. Flight is exact (rigid body
turning about its short axis); the chance to stand comes from `land_map.py` simulations, blurred so that near misses count."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pin
from scipy.spatial import cKDTree

sys.path.append(str(Path(__file__).parents[1] / "bottle_flip"))
import plan_throw as P  # noqa: E402

MAPS = Path(__file__).parent / "maps"
W = np.array([0.06, 0.5, 0.17, 0.10])  # blur of the map: tilt (rad), spin, fall and drift speed
P.HOLD, P.M_LOAD = pin.HOLD, pin.M_SHELL + pin.M_SLUG
BASE = pin.PROFILE[0, 1]


class Chance:
    """Chance to stand after a touchdown (tilt, spin, fall speed, drift), interpolated between balance points A and B."""

    def __init__(self, com):
        self.w = np.clip((com - pin.COM["A"]) / (pin.COM["B"] - pin.COM["A"]), 0, 1)
        self.t = {}
        for k in "AB":
            D = np.load(MAPS / f"map_{k}_0.1_0.5.npz")
            self.t[k] = (cKDTree(D["X"] / W), D["ok"].astype(float))

    def one(self, k, x):
        d, i = self.t[k][0].query(x / W, k=24)
        w = np.exp(-(d**2) / 2) + 1e-12
        return (w @ self.t[k][1][i]) / w.sum() * min(1, np.exp(-(d[0] ** 2 - 4) / 2))

    def __call__(self, x):
        a = self.one("A", x) if self.w < 1 else 0
        return (1 - self.w) * a + self.w * (self.one("B", x) if self.w > 0 else 0)


def flight(s, table):
    """Touchdown of a released pin: s = release state of the mass centre (c, v, om, up)."""
    com = s["com"]
    w = np.linalg.norm(s["om"])
    n = s["om"] / w
    e = np.cross(n, [0, 0, 1.0])
    e /= np.linalg.norm(e)
    past = np.arctan2(s["up"] @ e, s["up"][2])  # turned past upright at release
    past = past % (2 * np.pi)
    t = np.linspace(0, 1.2, 601)
    th = past + w * t
    z = s["c"][2] + s["v"][2] * t - 4.905 * t * t
    lo = z - np.maximum(com * np.cos(th) + BASE * np.abs(np.sin(th)), -(0.2 - com) * np.cos(th) + 0.012)
    k = np.nonzero((lo[1:] <= table) & (lo[:-1] > table) & (t[1:] > s["v"][2] / 9.81))[0]
    if not len(k):
        return None
    k = k[0] + 1
    T = t[k]
    c = s["c"] + s["v"] * T - np.array([0, 0, 4.905 * T * T])
    return dict(
        T=T,
        c=c,
        tilt=th[k] - 2 * np.pi,
        spin=w,
        fall=9.81 * T - s["v"][2],
        drift=s["v"] @ e,
        side=s["v"][:2] @ n[:2],
        past=past,
        e=e,
        n=n,
        clear=lo[: k // 2 + 1].min(),
    )


def evaluate(arm, chance, x, com, dist, table, full=False, gap=None):
    q, qd, grip = x[:7], x[7:14], x[14]
    lo, up = P.speed_limits(q)
    pen = 5 * np.maximum(0, qd - P.MARGIN * up).sum() + 5 * np.maximum(0, P.MARGIN * lo - qd).sum()
    T0 = np.abs(qd).max() / P.ACC
    a = qd / T0
    q0, q2 = q - qd * T0 / 2, q + qd * T0 / 2
    for y in (q0, q, q2):
        pen += 5 * (np.maximum(0, y - P.QMAX + 0.05) + np.maximum(0, P.QMIN + 0.05 - y)).sum()
    P.COM_H = com
    s = dict(arm.release(q, qd, grip), com=com)
    pen += 5 * max(0, s["hand"] - P.V_HAND)
    f = flight(s, table)
    if f is None:
        return -1e3 - 60 * pen + 50 * min(0, s["v"][2] - 3) if not full else None
    pen += 4 * abs(f["n"][2]) + 4 * abs(f["n"] @ s["up"])
    X = np.array([f["tilt"], f["spin"], f["fall"], f["drift"]])
    p = chance(X)
    air = np.degrees(2 * np.pi + f["tilt"] - f["past"])
    C, D = np.array([-0.15, 6, 1.4, -0.2]), [0.35, 2.5, 0.8, 0.5]
    if gap:  # a pin that crosses a gap drifts and falls faster
        C, D = np.array([-0.15, 7, 2.0, 0.0]), [0.6, 4, 1.4, 1.8]
    score = 100 * p - 12 * max(0, np.linalg.norm((X - C) / D) - 1.0) - 120 * max(0, abs(f["side"]) - 0.05)
    score -= 0.4 * max(0, 190 - air)
    r = np.hypot(*f["c"][:2])
    score -= 250 * max(0, abs(r - dist) - 0.01) if dist else 60 * max(0, 0.45 - r)
    far = np.hypot(*(s["p"] - f["c"])[:2])
    score -= 250 * max(0, abs(far - gap) - 0.005) if gap else 0
    pen += 5 * max(0, 0.03 - f["clear"] + table) * (f["T"] > 0) if f["clear"] < table + 0.03 else 0
    # the arm, while braking, must stay clear of the falling pin's column
    if pen < 2:
        for g in (0.0, 0.5, 1.0):
            y = q0 + a * (g * T0) ** 2 / 2
            pen += 2 * np.maximum(
                0, np.abs(arm.torques(y, a * g * T0, a, grip)) / P.TMAX - 0.9
            ).sum() + 5 * arm.clearance(y)
        pen += 5 * arm.clearance(q2)
        hand = arm.release(q2, 0 * qd, grip)["p"]
        pen += 3 * max(0, 0.20 - np.hypot(*(hand - f["c"])[:2])) * (hand[2] > table)
    if full:
        return dict(
            score=score,
            pen=pen,
            chance=p,
            air=air,
            dist=r,
            gap=far,
            swing=T0,
            hand=s["hand"],
            up=s["v"][2],
            rel=s["c"],
            **{k: f[k] for k in ("T", "tilt", "spin", "fall", "drift", "side", "past", "c")},
        )
    return score - 60 * pen


def search(com, seed, seconds, dist, table, gap, start=()):
    rng, arm, chance = np.random.default_rng(seed), P.Arm(), Chance(com)
    grip = np.radians(135)  # the fingers close across the pin
    lo = np.r_[P.QMIN + 0.1, -P.VMAX, grip, 0.0]
    hi = np.r_[P.QMAX - 0.1, P.VMAX, grip, 0.6]
    ev = lambda x: evaluate(arm, chance, x, com, dist, x[15] if table is None else table, gap=gap)  # noqa: E731
    best, t0 = (-1e9, None), time.time()
    while time.time() - t0 < seconds:
        if len(start):
            x, sig = np.clip(start[rng.integers(len(start))], lo, hi), 0.05
            fx = ev(x)
        else:
            X = rng.uniform(lo, hi, (300, 16))
            F = [ev(x) for x in X]
            x, fx, sig = X[int(np.argmax(F))], max(F), 0.2
        for _ in range(7000):
            y = np.clip(x + sig * (hi - lo) / 2 * rng.normal(size=16) * (rng.random(16) < 0.35), lo, hi)
            fy = ev(y)
            if fy > fx:
                x, fx, sig = y, fy, min(sig * 1.3, 0.4)
            else:
                sig = max(sig * 0.985, 2e-4)
                sig = 0.05 if sig <= 2e-4 else sig
            if time.time() - t0 > seconds:
                break
        if fx > best[0]:
            best = (fx, x)
    x = best[1]
    r = evaluate(arm, chance, x, com, dist, x[15] if table is None else table, True, gap) or {}
    return dict(
        value=best[0],
        x=x.tolist(),
        com=com,
        table=float(x[15] if table is None else table),
        **{k: np.round(v, 4).tolist() for k, v in r.items()},
    )


if __name__ == "__main__":
    a = sys.argv
    num = [float(v) or None for v in a[5:] if not v.endswith("json")]
    num += [None] * (3 - len(num))
    st = [np.array(json.load(open(f))["x"]) for f in a[5:] if f.endswith("json")]
    r = search(float(a[1]) / 1e3, int(a[2]), float(a[3]), *num, st)
    json.dump(r, open(a[4], "w"))
    print({k: v for k, v in r.items() if k != "x"}, flush=True)
