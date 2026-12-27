"""Search for a low flip, like a person's: the bottle starts on a table and lands on the same table.

The table sits 2 cm under the lowest point that bottle or hand reach during the swing, so the swing stays above it. The robot's
limits are those of `plan_throw.py`. Turn in the air: rough fit to simulated flights of a third-full and a pebble bottle.
python plan_low.py SEED SECONDS LOW_WEIGHT [START.json ...]"""

import json
import sys

import numpy as np
import plan_throw as P

P.M_LOAD, P.COM_H = 0.39, 0.065  # the heaviest bottle
WANT = 355.0  # degrees in total
LOW = 100.0  # degrees of turn that one metre less height is worth


def air_turn(om, t):
    return om / 13.0 * (570 * min(t, 0.18) + 240 * max(t - 0.18, 0))


def evaluate(arm, x, full=False):
    q, qd, grip = x[:7], x[7:14], x[14]
    lo, up = P.speed_limits(q)
    pen = 5 * np.maximum(0, qd - P.MARGIN * up).sum() + 5 * np.maximum(0, P.MARGIN * lo - qd).sum()
    T0 = np.abs(qd).max() / P.ACC
    a, q0 = qd / T0, q - qd * T0 / 2
    for y in (q0, q, q + qd * T0 / 2):
        pen += 5 * (np.maximum(0, y - P.QMAX + 0.05) + np.maximum(0, P.QMIN + 0.05 - y)).sum()
    s = arm.release(q, qd, grip)
    pen += 5 * max(0, s["hand"] - P.V_HAND)
    w = np.linalg.norm(s["om"])
    n = s["om"] / (w + 1e-9)
    pen += 6 * abs(n[2] - P.LEVEL[0]) + 6 * abs(n @ s["up"] - P.LEVEL[1])
    e = np.cross(n, [0, 0, 1.0])
    past = np.degrees(np.arctan2(s["up"] @ e, s["up"][2]))
    vz, low = s["v"][2], 9.0
    for f in np.linspace(0, 1, 7):
        r = arm.release(q0 + a * (f * T0) ** 2 / 2, np.zeros(7), grip)
        side = 0.033 * np.sqrt(max(0, 1 - r["up"][2] ** 2))
        base, cap = r["p"] - r["up"] * P.HOLD, r["p"] + r["up"] * (0.205 - P.HOLD)
        low = min(low, base[2] - side, cap[2] - side, r["p"][2] - 0.05, (r["p"] - r["R"][:, 2] * 0.06)[2] - 0.05)
    table = low - 0.02
    pen += 5 * max(0, 0.02 - table) + 5 * max(0, table - 0.6)
    drop = s["c"][2] - (table + P.COM_H)
    T = (vz + np.sqrt(max(0, vz * vz + 2 * P.G * drop))) / P.G
    apex = drop + max(vz, 0) ** 2 / (2 * P.G)  # of the mass centre above its height on the table
    ve, vn = s["v"] @ e, s["v"][:2] @ n[:2]
    spot = s["c"][:2] + s["v"][:2] * T
    d = np.hypot(*spot)
    pen += 5 * max(0, 0.32 - d) + 5 * max(0, d - 0.75)
    past_ok = np.clip(past, 20, 165)
    turn = past_ok + air_turn(w, T)
    score = -abs(turn - WANT) - LOW * apex - 0.3 * abs(past - past_ok)
    score -= 60 * max(0, ve + 0.05) + 60 * max(0, -0.6 - ve) + 60 * max(0, abs(vn) - 0.08)
    for f in (0.0, 0.5, 1.0):
        y = q0 + a * (f * T0) ** 2 / 2
        pen += 2 * np.maximum(0, np.abs(arm.torques(y, a * f * T0, a, grip)) / P.TMAX - 0.88).sum()
        pen += 5 * arm.clearance(y)
    if full:
        return dict(score=score, pen=pen, spin=w, vz=vz, past=past, turn=turn, T=T, table=table, apex=apex, spot=spot, drift=[ve, vn], hand=s["hand"], swing=T0)  # fmt: skip
    return score - 200 * pen


if __name__ == "__main__":
    LOW = float(sys.argv[3])
    P.evaluate = evaluate
    (f, x), arm = P.search(
        int(sys.argv[1]), float(sys.argv[2]), [np.array(json.load(open(p))["x"]) for p in sys.argv[4:]]
    )
    r = evaluate(arm, x, True)
    print(json.dumps({"x": x.round(4).tolist(), **{k: np.round(v, 3).tolist() for k, v in r.items()}}))
