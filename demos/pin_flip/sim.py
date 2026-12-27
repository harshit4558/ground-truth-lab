"""The FR3, driven by motor torques within Franka's limits, swings a pin, lets go, and the pin flies and lands.

Simplified: rigid grip that opens at once. python sim.py THROW.json A|B N   success over N throws with small random errors"""

import json
import sys
from multiprocessing import Pool

import mujoco
import numpy as np
import pin
from plan import P

DT = 5e-4
# random errors, one standard deviation (assumed): release time (s), joint angle (rad), hold height (m), friction, bounce
ERR = dict(time=0.002, joint=0.0015, hold=0.001, mu=0.05, bounce=0.05)


def arm(com, hold=pin.HOLD, grip=0.0):
    """FR3 with the hand's mass and a pin fixed in the fingers."""
    s = mujoco.MjSpec.from_file(str(P.HERE / "models/franka_fr3_v2/fr3v2.xml"))
    L = s.body("fr3v2_link7")
    b = L.add_body(name="hand", pos=[0, 0, P.GRIP - 0.06])
    b.mass, b.inertia, b.ipos, b.explicitinertial = P.M_HAND, [0.001, 0.0025, 0.0017], [0, 0, 0], True
    p = pin.props(com)
    up = np.array([np.cos(grip), np.sin(grip), 0])
    R = np.stack([[0, 0, 1.0], np.cross(up, [0, 0, 1.0]), up], 1)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.ravel())
    b = L.add_body(name="pin", pos=np.array([0, 0, P.GRIP]) - up * hold, quat=q)
    b.mass, b.inertia, b.ipos, b.explicitinertial = p["m"], [p["It"], p["It"], p["Ia"]], [0, 0, com], True
    s.option.timestep = DT
    m = s.compile()
    m.geom_contype[:] = m.geom_conaffinity[:] = 0  # clearances are checked separately
    m.actuator_gainprm[:], m.actuator_biasprm[:] = 0, 0
    return m


class Robot:
    """Follows a joint path; `belief`: the balance point the robot thinks the pin has."""

    def __init__(self, com, belief, grip, hold=pin.HOLD, q0=None):
        self.m, self.k = arm(com, hold, grip), arm(belief, pin.HOLD, grip)
        self.d, self.e = mujoco.MjData(self.m), mujoco.MjData(self.k)
        self.pin = self.m.body("pin").id
        self.peak, self.err = np.zeros(7), 0.0
        if q0 is not None:
            self.d.qpos[:] = q0
        mujoco.mj_forward(self.m, self.d)

    def step(self, q, qd, qdd):
        d, e = self.d, self.e
        dq = q - d.qpos
        e.qpos[:], e.qvel[:], e.qacc[:] = d.qpos, d.qvel, qdd + 900 * dq + 60 * (qd - d.qvel)
        mujoco.mj_inverse(self.k, e)
        tau = np.clip(e.qfrc_inverse, -P.TMAX, P.TMAX)
        self.peak, self.err = np.maximum(self.peak, np.abs(tau) / P.TMAX), max(self.err, np.abs(dq).max())
        d.qfrc_applied[:] = tau
        mujoco.mj_step(self.m, d)

    def held(self):
        """Pin's base position, rotation, base velocity and spin (world)."""
        d = self.d
        mujoco.mj_forward(self.m, d)
        J, Jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        mujoco.mj_jacBody(self.m, d, J, Jr, self.pin)
        return d.xpos[self.pin].copy(), d.xmat[self.pin].reshape(3, 3).copy(), J @ d.qvel, Jr @ d.qvel


def ref(x, t):
    """Even speed-up to the release at T0, then even braking."""
    q, qd = np.asarray(x[:7]), np.asarray(x[7:14])
    T0 = np.abs(qd).max() / P.ACC
    a = qd / T0
    if t <= T0:
        return q - qd * T0 / 2 + a * t * t / 2, a * t, a
    s = min(t - T0, T0)
    return q + qd * s - a * s * s / 2, qd - a * s, -a * (s < T0)


def throw(x, com, belief, table, rng=None, log=False, disc=None):
    """One throw. Returns whether it stands, where the base ends (x, y) and, if asked, the motion."""
    z = rng.normal(size=11) if rng is not None else np.zeros(11)
    x = np.asarray(x)
    T0 = np.abs(x[7:14]).max() / P.ACC
    off = ERR["joint"] * z[:7]
    r = Robot(com, belief, x[14], pin.HOLD + ERR["hold"] * z[7], ref(x, 0)[0] + off)
    n = int(round((T0 + ERR["time"] * z[8]) / DT))
    L = []
    for i in range(n):
        q, qd, qdd = ref(x, i * DT)
        r.step(q + off, qd, qdd)
        if log and i % 4 == 0:
            L.append((i * DT, r.d.qpos.copy(), *r.held()[:2]))
    p, R, v, w = r.held()
    m = pin.model(
        pin.props(com),
        e=float(np.clip(0.1 + ERR["bounce"] * z[9], 0, 0.4)),
        mu=float(np.clip(0.5 + ERR["mu"] * z[10], 0.3, 0.8)),
        disc=disc,
    )
    d = mujoco.MjData(m)
    d.qpos[:3] = p - [0, 0, table]
    mujoco.mju_mat2Quat(d.qpos[3:7], R.ravel())
    d.qvel[:3], d.qvel[3:] = v, R.T @ w
    t, up, hit = n * DT, 1.0, None
    for i in range(int((3.0 if log else 10.0) / m.opt.timestep)):
        mujoco.mj_step(m, d)
        if hit is None and d.ncon:
            hit = i * m.opt.timestep
        if log and i % 8 == 0:
            L.append((t + i * m.opt.timestep, None, d.xpos[1] + [0, 0, table], d.xmat[1].reshape(3, 3).copy()))
        if not log and i % 40 == 0 and hit is not None:
            if d.xmat[1][8] < 0.5:
                break
            if i * m.opt.timestep > hit + 0.4 and np.abs(d.qvel).max() < 0.01 and d.xmat[1][8] > 0.99985:
                break
    up = d.xmat[1][8]
    out = dict(
        settled=bool(up < 0.5 or np.abs(d.qvel).max() < 0.05),
        stands=bool(d.qpos[2] > -0.01 and up > 0.99985 and np.abs(d.qvel).max() < 0.05),
        xy=d.qpos[:2].copy(),
        up=up,
        peak=r.peak.max(),
        err=np.degrees(r.err),
        release=n * DT,
        hit=hit,
    )
    return (out, L) if log else out


def job(a):
    x, com, belief, table, seeds = a
    return [throw(x, com, belief, table, np.random.default_rng(s)) for s in seeds]


def trials(x, com, belief, table, n, pool):
    return [r for g in pool.map(job, [(x, com, belief, table, s) for s in np.array_split(np.arange(n), 12)]) for r in g]


if __name__ == "__main__":
    T = json.load(open(sys.argv[1]))
    com = pin.COM[sys.argv[2]]
    r0 = throw(T["x"], com, T["com"], T["table"])
    aim = r0["xy"]
    with Pool(6) as pool:
        R = trials(T["x"], com, T["com"], T["table"], int(sys.argv[3]), pool)
    ok = np.array([r["stands"] for r in R])
    xy = np.array([r["xy"] for r in R])
    s = xy[ok]
    print(
        f"{sys.argv[1].split('/')[-1]} pin {sys.argv[2]}: exact throw {'stands' if r0['stands'] else 'falls'}, ends {np.hypot(*aim):.3f} m from the arm (bearing {np.degrees(np.arctan2(*aim[::-1])):.0f}); "
        f"with errors stands {ok.sum()}/{len(ok)} (unsettled {sum(not r['settled'] for r in R)}); spread of standing pins {100 * s.std(0).max() if len(s) > 1 else 0:.1f} cm; motors {100 * r0['peak']:.0f}%, tracking {r0['err']:.2f} deg",
        flush=True,
    )
