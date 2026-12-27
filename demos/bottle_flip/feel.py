"""The robot handles the bottle: lift, hold, tilt, shake, then go to where the throw begins. Water is simulated throughout.

python feel.py check            joint limits and clearances of the motion
python feel.py run FILL_MM GRID_MM OUT.npz [frames]   wrist force and torque of one bottle (shell without
mass; see `estimate.py`). Without `frames` it stops at T_FEEL."""

import json
import pickle
import sys

import mujoco
import numpy as np
import plan_throw as P
import reach
import throw as T
from bottle import G

TABLE_Z, TABLE_XY = 0.04, np.array([-0.60, 0.16])
SHAKE_HZ, SHAKE_AMP = 2.0, 0.04  # joint 1, rad
ONE = [("tilt", 0.9), ("hold tilted", 1.2), ("back", 0.9), ("tilt other way", 0.9), ("hold tilted", 1.2), ("back", 0.9)]
PHASES = [
    ("lift", 1.0),
    ("hold", 0.8),
    *ONE,
    *ONE,
    ("shake", 1.5),
    ("listen", 0.9),
    ("to the throw", 2.4),
    ("settle", 1.8),
]
T_FEEL = 1.8 + 2 * sum(
    d for _, d in ONE
)  # the estimate uses the handling up to here; the shake after it is only for show


def smooth(s):
    s = np.clip(s, 0, 1)
    return s**3 * (10 - 15 * s + 6 * s * s)


def poses():
    x = np.array(json.load(open(P.HERE / "plans/throw_d.json"))["x"])
    T0 = np.abs(x[7:14]).max() / P.ACC
    wind = x[:7] - x[7:14] * T0 / 2
    arm = P.Arm()
    d = np.array([*TABLE_XY, 0]) / np.hypot(*TABLE_XY)
    p = np.array([*TABLE_XY, TABLE_Z + P.HOLD])
    grasp = reach.solve(arm, p, [0, 0, 1], wind, d)[1]
    lift = reach.solve(arm, p + [0, 0, 0.24], [0, 0, 1], grasp, d, tries=3)[1]
    tilt = lift.copy()
    tilt[6] += np.radians(65 if lift[6] < 1.2 else -65)
    other = lift.copy()
    other[6] = 2 * lift[6] - tilt[6]
    before = reach.solve(arm, p - 0.16 * d, [0, 0, 1], grasp, d, tries=3)[1]
    return dict(before=before, grasp=grasp, lift=lift, tilt=tilt, other=other, wind=wind, x=x)


class Path:
    def __init__(self):
        self.p = q = poses()
        one = [q["tilt"], q["tilt"], q["lift"], q["other"], q["other"], q["lift"]]
        ends = [q["lift"], q["lift"], *one, *one, q["lift"], q["lift"], q["wind"], q["wind"]]
        self.legs, a, t = [], q["grasp"], 0.0
        for (name, dur), b in zip(PHASES, ends, strict=True):
            self.legs.append((name, t, dur, a, b))
            a, t = b, t + dur
        self.T = t

    def q(self, t):
        for name, t0, dur, a, b in self.legs:
            if t <= t0 + dur or name == "settle":
                s = (t - t0) / dur
                y = a + (b - a) * smooth(s)
                if name == "shake":
                    y = y.copy()
                    u = np.clip(s, 0, 1)
                    y[0] += (
                        SHAKE_AMP * np.sin(2 * np.pi * SHAKE_HZ * (t - t0)) * smooth(u / 0.2) * smooth((1 - u) / 0.2)
                    )
                return y

    def ref(self, t, e=1e-3):
        a, b, c = self.q(max(t - e, 0)), self.q(t), self.q(t + e)
        return b, (c - a) / (2 * e), (c - 2 * b + a) / e**2


class Feel(T.Throw):
    def __init__(self, fill, h):
        self.path = Path()
        super().__init__(self.path.p["x"], fill, h)

    def ref(self, t):
        return self.path.ref(t)

    def run(self, frames=False, n=3, fps=30, until=None):
        self.m.actuator_gainprm[:], self.m.actuator_biasprm[:] = 0, 0
        dt, t, b = n * T.DT_ARM, 0.0, self.b
        F, Tq, out, shots, nxt = np.array([0, 0, -G * self.load]), np.zeros(3), [], [], 0.0
        while t < (until or self.path.T):
            for _ in range(n):
                self.arm_step(t, F, Tq)
                t += T.DT_ARM
            mujoco.mj_forward(self.m, self.d)
            pos, R, v, om = self.held_pose()
            b.held(dt, R.T @ v, R.T @ om)
            b.pos, b.quat = pos, T.mat_quat(R)
            F, Tq = R @ b.F + b.mass * np.array([0, 0, -G]), R @ b.T
            r = np.array([0, 0, P.HOLD - b.zc])  # from the shell's centre to the fingers, bottle axes
            out.append(np.r_[t, b.F, b.T - np.cross(r, b.F), v, om, R.ravel()])
            if frames and t >= nxt:
                shots.append((t, self.d.qpos.copy(), pos.copy(), b.quat.copy(), b.phi.astype(np.float32).copy()))
                nxt += 1 / fps
        return np.array(out), shots


def check():
    p, arm = Path(), P.Arm()
    ts = np.arange(0, p.T, 0.005)
    Q = np.array([p.ref(t) for t in ts])
    lim = np.array([P.speed_limits(q) for q in Q[:, 0]])
    v = np.maximum(Q[:, 1] / np.maximum(lim[:, 1], 1e-6), Q[:, 1] / np.minimum(lim[:, 0], -1e-6))
    print(
        "time",
        round(p.T, 2),
        "s; speed",
        f"{100 * v.max():.0f}% of limit, acceleration {np.abs(Q[:, 2]).max():.1f} of 10 rad/s2, self-contact",
        max(arm.clearance(q) for q in Q[::20, 0]),
    )
    low = []
    for t, q in zip(ts, Q[:, 0], strict=True):
        s = arm.release(q, np.zeros(7), reach.GRIP0)
        ax = s["p"] + s["up"] * np.linspace(0.04 - P.HOLD, 0.04, 12)[:, None]
        gap = np.maximum(np.hypot(*(ax[:, :2] - TABLE_XY).T) - 0.12, ax[:, 2] - TABLE_Z).min()
        if t > 1.0:
            low.append((round(gap, 3), round(t, 2)))
    print(
        "bottle axis to table, closest after the lift",
        min(low),
        "| tilt pose up",
        arm.release(p.p["tilt"], np.zeros(7), reach.GRIP0)["up"].round(2),
    )
    for k in ("before", "grasp", "lift", "tilt", "other", "wind"):
        print(k, p.p[k].round(2))


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        f = Feel(float(sys.argv[2]) / 1e3, float(sys.argv[3]) / 1e3)
        frames = len(sys.argv) > 5
        out, shots = f.run(frames, until=None if frames else T_FEEL)
        b = f.b
        np.savez_compressed(sys.argv[4], s=out, water=f.load - b.mass, zc=b.zc, I=b.I / b.mass, fill=float(sys.argv[2]))
        if shots:
            pickle.dump(
                dict(shots=shots, fill=b.volume0, h=b.h), open(sys.argv[4].replace(".npz", "_frames.pkl"), "wb")
            )
        q = b.totals()
        print(
            "fill",
            sys.argv[2],
            "done; motors at most",
            f"{100 * f.peak.max():.0f}% of limit; water speed left at the end {np.sqrt(2 * q['ke'] / q['m']):.3f} m/s",
            flush=True,
        )
