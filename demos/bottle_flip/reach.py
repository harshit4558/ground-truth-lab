"""Arm poses for the handling part: find joint angles that hold the bottle at a given place and direction (FR3 limits)."""

import json

import numpy as np
import plan_throw as P
from scipy.optimize import least_squares

GRIP0 = np.radians(135)  # the fingers close across the bottle
MID = (P.QMAX + P.QMIN) / 2


def solve(arm, p, up, near, approach=None, tries=12, seed=0):
    """p: finger position; up: bottle axis (base to cap); approach: wished pointing direction of the hand."""
    rng = np.random.default_rng(seed)
    up = np.asarray(up, float) / np.linalg.norm(up)

    def res(q):
        s = arm.release(q, np.zeros(7), GRIP0)
        r = [20 * (s["p"] - p), 5 * (s["up"] - up), 0.05 * (q - near)]
        if approach is not None:
            r.append(0.6 * (s["R"][:, 2] - approach))
        return np.concatenate(r)

    best = None
    for k in range(tries):
        q0 = np.clip(near + (0 if k == 0 else 0.6) * rng.normal(size=7), P.QMIN + 0.12, P.QMAX - 0.12)
        o = least_squares(res, q0, bounds=(P.QMIN + 0.1, P.QMAX - 0.1))
        s = arm.release(o.x, np.zeros(7), GRIP0)
        err, tilt = np.linalg.norm(s["p"] - p), np.degrees(np.arccos(np.clip(s["up"] @ up, -1, 1)))
        c = o.cost + 50 * arm.clearance(o.x) + 1e3 * max(0, err - 1e-3) + 10 * max(0, tilt - 0.5)
        if best is None or c < best[0]:
            best = (c, o.x, err, tilt)
    return best


if __name__ == "__main__":
    x = np.array(json.load(open(P.HERE / "plans/throw_c.json"))["x"])
    T0 = np.abs(x[7:14]).max() / P.ACC
    start = x[:7] - x[7:14] * T0 / 2  # where the throw begins
    arm = P.Arm()
    s = arm.release(start, np.zeros(7), x[14])
    print(
        "wind-up: fingers",
        s["p"].round(2),
        "bottle axis",
        s["up"].round(2),
        "hand points",
        s["R"][:, 2].round(2),
        "clearance",
        arm.clearance(start),
    )
    for name, xy in (
        ("same table as the landing", (-0.60, 0.16)),
        ("beside", (-0.45, 0.42)),
        ("front", (-0.15, 0.55)),
        ("other side", (0.1, 0.55)),
        ("opposite", (0.5, 0.2)),
    ):
        z = 0.04 + P.HOLD
        d = np.array([*xy, 0]) / np.hypot(*xy)
        c, q, e, t = solve(arm, np.array([*xy, z]), [0, 0, 1], start, d)
        s = arm.release(q, np.zeros(7), GRIP0)
        print(
            f"{name}: miss {1e3 * e:.1f} mm, tilt {t:.1f} deg, hand points {s['R'][:, 2].round(2)}, clearance {arm.clearance(q):.2f}, joint travel to wind-up {np.abs(q - start).max():.2f} rad, q {q.round(2)}"
        )
