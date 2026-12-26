"""Search for the strongest flip throw a real Franka FR3 can make, inside Franka's published joint limits.

Every joint speeds up evenly to its release speed. Checked: joint range, speed (also the limit that depends on position),
acceleration and motor torque. `turn_guess` is only a rough fit to earlier flights, used to rank throws; the water
simulation decides. python plan_throw.py SEED [SECONDS]"""

import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).parent
G = 9.81
# https://frankarobotics.github.io/docs/robot_specifications.html (Franka Research 3)
QMAX = np.array([2.9007, 1.8361, 2.9007, -0.1169, 2.8763, 4.6216, 3.0508])
QMIN = np.array([-2.9007, -1.8361, -2.9007, -3.0770, -2.8763, 0.4398, -3.0508])
VMAX = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26])
AMAX = np.full(7, 10.0)
TMAX = np.array([87, 87, 87, 87, 12, 12, 12.0])
VOFF = np.array([0.6599, 0.2517, 0.2, 0.3533, 0.5757, 0.4878, 0.4628])
ADEC = np.array([6.0, 2.585, 3.5, 4.0, 17.0, 5.5, 17.0])
ACC = 9.5  # used for speeding up, a little under the limit
GRIP = 0.107 + 0.1034  # flange to fingertip centre (Franka hand)
V_HAND = 2.95  # hand speed; Franka gives 3.0 m/s
MARGIN = 0.97  # share of the joint speed limits used
HOLD = 0.165  # height on the bottle where the fingers hold it (the neck)
M_LOAD, COM_H, M_HAND = 0.215, 0.05, 0.73


def model():
    return mujoco.MjModel.from_xml_path(str(HERE / "models/franka_fr3_v2/fr3v2.xml"))


def speed_limits(q):
    up = np.minimum(VMAX, np.maximum(0, -VOFF + np.sqrt(np.maximum(0, 2 * ADEC * (QMAX - q)))))
    lo = np.maximum(-VMAX, np.minimum(0, VOFF - np.sqrt(np.maximum(0, 2 * ADEC * (q - QMIN)))))
    return lo, up


def turn_guess(om, t):
    """Degrees turned t seconds after release, 45 mm of water: rough fit to a fine-grid flight at 13.1 rad/s."""
    return om / 13.1 * (650 * min(t, 0.25) + 205 * max(t - 0.25, 0))


class Arm:
    def __init__(self):
        self.m = model()
        self.d = mujoco.MjData(self.m)
        self.b = self.m.body("fr3v2_link7").id
        self.J, self.Jr = np.zeros((3, 7)), np.zeros((3, 7))

    def release(self, q, qd, grip):
        """State of the held bottle: grip = angle of the bottle about the hand's axis."""
        d = self.d
        d.qpos[:7], d.qvel[:7] = q, qd
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        R = d.xmat[self.b].reshape(3, 3)
        p = d.xpos[self.b] + R[:, 2] * GRIP
        up = R @ np.array([np.cos(grip), np.sin(grip), 0])  # bottle axis, base to cap
        c = p - up * (HOLD - COM_H)
        mujoco.mj_jac(self.m, d, self.J, self.Jr, c, self.b)
        v, om = self.J @ qd, self.Jr @ qd
        return dict(R=R, p=p, up=up, c=c, v=v, om=om, hand=np.linalg.norm(v + np.cross(om, p - c)))

    def clearance(self, q):
        """Lowest point allowance and self-contact of the arm in pose q (penalty, 0 = fine)."""
        d = self.d
        d.qpos[:7] = q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_collision(self.m, d)
        hit = sum(max(0.0, -d.contact[i].dist) + 0.02 for i in range(d.ncon))
        return hit + np.maximum(0, 0.12 - d.xpos[self.b - 3 : self.b + 1, 2]).sum()

    def torques(self, q, qd, qdd, grip):
        d = self.d
        d.qpos[:7], d.qvel[:7], d.qacc[:7] = q, qd, qdd
        mujoco.mj_inverse(self.m, d)
        t = d.qfrc_inverse[:7].copy()
        s = self.release(q, qd, grip)
        hand = s["p"] - s["R"][:, 2] * 0.06
        for m, x in ((M_LOAD, s["c"]), (M_HAND, hand)):  # load: weight and linear acceleration
            J, Jr = np.zeros((3, 7)), np.zeros((3, 7))
            mujoco.mj_jac(self.m, d, J, Jr, x, self.b)
            t += m * J.T @ (J @ qdd + np.array([0, 0, G]))
        return t


def evaluate(arm, x, full=False):
    q, qd, grip = x[:7], x[7:14], x[14]
    pen = 0.0
    lo, up = speed_limits(q)
    lo, up = MARGIN * lo, MARGIN * up
    pen += 5 * np.maximum(0, qd - up).sum() + 5 * np.maximum(0, lo - qd).sum()
    T0 = np.abs(qd).max() / ACC  # all joints start together, from rest
    a = qd / T0
    q0 = q - qd * T0 / 2
    pen += 5 * (np.maximum(0, q0 - QMAX + 0.05) + np.maximum(0, QMIN + 0.05 - q0)).sum()
    pen += 5 * (np.maximum(0, q - QMAX + 0.05) + np.maximum(0, QMIN + 0.05 - q)).sum()
    s = arm.release(q, qd, grip)
    pen += 5 * max(0, s["hand"] - V_HAND)
    n = s["om"] / (np.linalg.norm(s["om"]) + 1e-9)
    w = np.linalg.norm(s["om"])
    # turn must happen about a level axis at right angles to the bottle
    pen += 6 * abs(n[2] - LEVEL[0]) + 6 * abs(n @ s["up"] - LEVEL[1])
    e = np.cross(n, [0, 0, 1.0])
    past = np.degrees(np.arctan2(s["up"] @ e, s["up"][2]))  # degrees already turned past upright, in the spin direction
    pen += 5 * max(0, 0.35 - s["c"][2])
    vz = s["v"][2]
    T = max(vz, 0) / G + 0.10  # touchdown 0.1 s after the top of the arc: a 5 cm drop, 1 m/s
    past_ok = np.clip(past, -90, PAST)
    score = min(past_ok + turn_guess(w, T), TARGET) - 0.3 * abs(past - past_ok)
    # drift against the tipping direction, so that landing takes spin away instead of adding to it; none sideways
    ve, vn = s["v"] @ e, s["v"][:2] @ n[:2]
    score -= 80 * max(0, ve - DRIFT[1]) + 80 * max(0, DRIFT[0] - ve) + 80 * max(0, abs(vn) - 0.05)
    score -= 0.1 * max(0, past - 100)
    for f in (0.0, 0.5, 1.0):
        t = np.abs(arm.torques(q0 + a * (f * T0) ** 2 / 2, a * f * T0, a, grip)) / TMAX
        pen += 2 * np.maximum(0, t - 0.9).sum()
        pen += 5 * arm.clearance(q0 + a * (f * T0) ** 2 / 2)
    if full:
        return dict(
            score=score,
            pen=pen,
            spin=w,
            vz=vz,
            vh=float(np.hypot(*s["v"][:2])),
            drift=[float(s["v"] @ e), float(s["v"][:2] @ n[:2])],
            T=T,
            past=past,
            height=s["c"][2],
            hand=s["hand"],
            swing=T0,
            tilt=[n[2], n @ s["up"]],
        )
    return score - 60 * pen


PAST = 160
TARGET = 345
DRIFT = (-0.35, -0.2)  # m/s
LEVEL = (0.045, 0.0)  # spin axis: height part, part along the bottle (corrected after a water simulation)


def search(seed, seconds, start=()):
    rng, arm = np.random.default_rng(seed), Arm()
    best, t0 = (-1e9, None), time.time()  # start: known throws to improve
    lo = np.r_[QMIN + 0.1, -VMAX, -np.pi]
    hi = np.r_[QMAX - 0.1, VMAX, np.pi]
    while time.time() - t0 < seconds:
        P = rng.uniform(lo, hi, (300, 15))
        S = np.array([evaluate(arm, p) for p in P])
        x, fx = P[S.argmax()], S.max()
        sig, scale = 0.2, (hi - lo) / 2
        if len(start):
            x = np.clip(start[rng.integers(len(start))], lo, hi)
            fx, sig = evaluate(arm, x), 0.05
        for _ in range(9000):  # (1+1) evolution, step size adapted
            y = np.clip(x + sig * scale * rng.normal(size=15) * (rng.random(15) < 0.4), lo, hi)
            fy = evaluate(arm, y)
            if fy > fx:
                x, fx, sig = y, fy, min(sig * 1.3, 0.4)
            else:
                sig = max(sig * 0.985, 2e-4)
                if sig <= 2e-4:
                    sig = 0.05
        if fx > best[0]:
            best = (fx, x)
    return best, arm


if __name__ == "__main__":
    (f, x), arm = search(
        int(sys.argv[1]),
        float(sys.argv[2]) if len(sys.argv) > 2 else 40,
        [np.array(json.load(open(f))["x"]) for f in sys.argv[3:]],
    )
    r = evaluate(arm, x, True)
    print(json.dumps({"value": f, "x": x.round(4).tolist(), **{k: np.round(v, 3).tolist() for k, v in r.items()}}))
