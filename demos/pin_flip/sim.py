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
TARGET = 1.0 * np.array(
    [np.cos(np.radians(105)), np.sin(np.radians(105))]
)  # m; distance given to the planner, direction free (joint 1)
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


AWAY = 0.15  # s: the arm first moves away from the pin at a chosen acceleration (x[15:22]), then brakes to a stop (x[22]: other time)
OPEN_SPEED, OPEN, SHUT = 0.3, 0.040, 0.0131  # each finger: speed (m/s), widest and closed distance from the middle (m)


def ref(x, t):
    """Even speed-up to the release at T0; afterwards away from the pin, then even braking."""
    x = np.asarray(x)
    q, qd = x[:7], x[7:14]
    T0 = np.abs(qd).max() / P.ACC
    a = qd / T0
    if t <= T0:
        return q - qd * T0 / 2 + a * t * t / 2, a * t, a
    b = x[15:22] if len(x) >= 22 else -a
    away = x[22] if len(x) >= 23 else AWAY
    s = min(t - T0, away)
    q, v = q + qd * s + b * s * s / 2, qd + b * s
    if t - T0 <= away:
        return q, v, b
    Ts = max(np.abs(v).max() / P.ACC, 1e-3)
    s = min(t - T0 - away, Ts)
    return q + v * s - v / Ts * s * s / 2, v * (1 - s / Ts), -v / Ts * (s < Ts)


def finger_points():
    H = P.HERE / "models/franka_hand"
    return np.concatenate(
        [
            np.array([[float(q) for q in r.split()[1:4]] for r in open(H / f"finger_{i}.obj") if r.startswith("v ")])
            for i in (0, 1)
        ]
    )


def world(com, e, mu, disc, table, dt=2.5e-4):
    """Free pin, round table, floor, and the arm with two solid fingers that follows its planned motion exactly."""
    s = mujoco.MjSpec.from_file(str(P.HERE / "models/franka_fr3_v2/fr3v2.xml"))
    o = s.option
    o.timestep, o.impratio = dt, 10
    o.cone, o.integrator = mujoco.mjtCone.mjCONE_ELLIPTIC, mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    for g in s.geoms:
        g.contype = g.conaffinity = 0
    G = mujoco.mjtGeom
    mesh = s.add_mesh()
    mesh.name, mesh.uservert = "finger", finger_points().ravel()
    L = s.body("fr3v2_link7")
    for i in (0, 1):
        h = (-np.pi / 4 + np.pi * i) / 2
        b = L.add_body(name=f"finger{i}", pos=[0, 0, 0.107 + 0.0584], quat=[np.cos(h), 0, 0, np.sin(h)])
        b.add_joint(type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0], name=f"slide{i}")
        g = b.add_geom(type=G.mjGEOM_MESH, meshname="finger", name=f"finger{i}")
        g.contype, g.conaffinity, g.condim, g.friction, g.solref = 2, 0, 4, [0.5, 0.003, pin.ROLL], [0.004, pin.damp(e)]
    w, p = s.worldbody, pin.props(com)
    T = [
        w.add_geom(name="table", type=G.mjGEOM_CYLINDER, size=[0.10, 0.01, 0], pos=[disc[0], disc[1], table - 0.01]),
        w.add_geom(name="floor", type=G.mjGEOM_PLANE, size=[3, 3, 0.1], pos=[0, 0, -0.35]),
    ]
    b = w.add_body(name="pin")
    b.add_freejoint()
    b.mass, b.inertia, b.ipos, b.explicitinertial = p["m"], [p["It"], p["It"], p["Ia"]], [0, 0, com], True
    T += [  # same shapes as pin.body_xml
        *[b.add_geom(type=G.mjGEOM_SPHERE, size=[pin.RIM_R, 0, 0], pos=[u, v, pin.RIM_R]) for u, v in pin.rim()],
        b.add_geom(type=G.mjGEOM_ELLIPSOID, size=[0.035, 0.035, 0.061], pos=[0, 0, 0.0645]),
        b.add_geom(type=G.mjGEOM_CAPSULE, size=[0.013, 0, 0], fromto=[0, 0, 0.11, 0, 0, 0.165]),
        b.add_geom(type=G.mjGEOM_ELLIPSOID, size=[0.019, 0.019, 0.024], pos=[0, 0, 0.176]),
    ]
    for g in T:
        g.friction, g.condim, g.solref, g.solimp = (
            [mu, 0.003, pin.ROLL],
            6,
            [0.004, pin.damp(e)],
            [0.95, 0.99, 0.0005, 0.5, 2],
        )
        g.contype, g.conaffinity = 1, 3
    m = s.compile()
    m.actuator_gainprm[:], m.actuator_biasprm[:] = 0, 0
    m.dof_armature[: m.jnt_dofadr[m.body("pin").jntadr[0]]] = 1e4  # the arm is not pushed off its path by the light pin
    return m


def throw(x, com, belief, table, rng=None, log=False, disc=None, fingers=True):
    """One throw. Returns whether it stands, where the base ends (x, y), finger contact, and, if asked, the motion."""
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
    e, mu = float(np.clip(0.1 + ERR["bounce"] * z[9], 0, 0.4)), float(np.clip(0.5 + ERR["mu"] * z[10], 0.3, 0.8))
    m = world(com, e, mu, TARGET if disc is None else disc, table)
    d = mujoco.MjData(m)
    b = m.body("pin").id
    a, k = m.jnt_qposadr[m.body(b).jntadr[0]], m.jnt_dofadr[m.body(b).jntadr[0]]
    fj = [m.joint(f"slide{i}") for i in (0, 1)]
    fg, ground = {m.geom(f"finger{i}").id for i in (0, 1)}, {m.geom("table").id, m.geom("floor").id}
    if not fingers:
        m.geom_contype[list(fg)] = 0
    d.qpos[a : a + 3] = p
    mujoco.mju_mat2Quat(d.qpos[a + 3 : a + 7], R.ravel())
    d.qvel[k : k + 3], d.qvel[k + 3 : k + 6] = v, R.T @ w
    t0, dt, hit, touch = n * DT, m.opt.timestep, None, []
    for i in range(int((3.0 if log else 10.0) / dt)):
        t = i * dt
        if t < 1.0:
            d.qpos[:7], d.qvel[:7], _ = ref(x, t0 + t)
            d.qpos[:7] += off
            g = min(SHUT + OPEN_SPEED * t, OPEN)
            for j in fj:
                d.qpos[j.qposadr[0]], d.qvel[j.dofadr[0]] = g, OPEN_SPEED * (g < OPEN)
        else:
            d.qvel[:7] = 0
        mujoco.mj_step(m, d)
        for c in d.contact[: d.ncon]:
            pair = {int(c.geom1), int(c.geom2)}
            if hit is None and pair & ground:
                hit = t
            if pair & fg:
                touch.append(t)
        up = d.xmat[b][8]
        if log and i % 8 == 0:
            L.append((t0 + t, None, d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()))
        if not log and i % 40 == 0 and hit is not None:
            if up < 0.5:
                break
            if t > hit + 0.4 and np.abs(d.qvel[k : k + 6]).max() < 0.01 and up > 0.99985:
                break
    up, still, xy = d.xmat[b][8], np.abs(d.qvel[k : k + 6]).max() < 0.05, d.qpos[a : a + 2].copy()
    late = [t for t in touch if t > 0.010]  # the first 10 ms are the fingers letting go
    out = dict(settled=bool(up < 0.5 or still), stands=bool(d.qpos[a + 2] > table - 0.01 and up > 0.99985 and still), xy=xy, up=up,
               peak=r.peak.max(), err=np.degrees(r.err), release=t0, hit=hit, touch=len(late) > 0, first=late[0] if late else None)  # fmt: skip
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
