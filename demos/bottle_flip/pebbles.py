"""The same bottle, half filled with loose pebbles (MuJoCo contacts), swung through a planned throw, released and landed.

Simplified: the arm follows its plan exactly here (motor torques are checked separately); rigid grip that opens instantly;
pebbles are ellipsoids; friction and contact stiffness are assumed values. All pebbles stay loose from start to end.
python pebbles.py PLAN.json WRIST_DEG SPEED [COUNT]   prints the flight, then the landing on tables of several heights"""

import json
import os
import sys
import time

import mujoco
import numpy as np
import plan_throw as P
from bottle import PROFILE, SHELL_MASS, WALL, G, shell_inertia

DT = 5e-4
FINE = 8e-5  # time step while the bottle touches the table
MU_TABLE = float(os.environ.get("MU", 0.35))  # as for the water bottle
PANELS, THICK = 20, 0.004
ROCK = 2600.0  # kg/m3
TIME_TURN = 1.2  # s from upright to the start of the swing


def quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    return q


TUBE = np.array([(0, 0.0315), (1.2, 0.0315)])  # open tall tube with the bottle's width, used only for pouring


def bottle_xml(count, seed=0, profile=PROFILE):
    zc, inertia = shell_inertia()
    g = []
    pr = [*map(tuple, profile)]
    for (z0, r0), (z1, r1) in zip(pr[:-1], pr[1:], strict=True):
        s = np.hypot(z1 - z0, r1 - r0)
        nr, nz = (z1 - z0) / s, -(r1 - r0) / s  # outward normal of the wall
        for i in range(PANELS):
            a = 2 * np.pi * i / PANELS
            e, t = np.array([np.cos(a), np.sin(a), 0]), np.array([-np.sin(a), np.cos(a), 0])
            n = nr * e + np.array([0, 0, nz])
            c = (r0 + r1) / 2 * e + np.array([0, 0, (z0 + z1) / 2 - zc]) + n * THICK
            R = np.stack([n, t, np.cross(n, t)], 1)
            half = (max(r0, r1) + 2 * THICK) * np.tan(np.pi / PANELS)
            g.append(
                f'<geom class="wall" type="box" size="{THICK} {half:.5f} {s / 2 + 0.001:.5f}" '
                f'pos="{c[0]:.6f} {c[1]:.6f} {c[2]:.6f}" quat="{" ".join(f"{v:.7f}" for v in quat(R))}"/>'
            )
    for z in (-THICK, PROFILE[-1, 0] + THICK):
        g.append(f'<geom class="wall" type="cylinder" size="0.036 {THICK}" pos="0 0 {z - zc:.6f}"/>' if z < 0 else
                 f'<geom class="wall" type="cylinder" size="0.016 {THICK}" pos="0 0 {z - zc:.6f}"/>')  # fmt: skip
    top = PROFILE[-1, 0] + WALL
    rad = 0.0005
    for z, r in [(-WALL, 0.0300), (0.004, 0.0320), (0.06, 0.0320), (0.128, 0.0320), (0.150, 0.0270), (top, 0.0135)]:
        for a in np.arange(24) * 2 * np.pi / 24:  # same contact points as the water bottle
            zz = z + (rad if z < 0 else -rad if z == top else 0)
            g.append(
                f'<geom class="skin" size="{rad}" pos="{(r - rad) * np.cos(a):.6f} {(r - rad) * np.sin(a):.6f} {zz - zc:.6f}"/>'
            )
    rng = np.random.default_rng(seed)
    st = []
    for k in range(count):
        ax = np.array([0.0062, 0.0056, 0.0046]) * rng.uniform(0.85, 1.15)
        a, rr = 2 * np.pi * (k % 5) / 5 + 0.6 * (k // 5), 0.0205
        p = [rr * np.cos(a), rr * np.sin(a), 0]
        st.append((ax, p, rng.normal(size=4)))
    layers = "".join(
        f'<body name="s{k}" pos="{p[0]:.5f} {p[1]:.5f} {0.01 - zc + 0.0135 * (k // 5):.5f}" '
        f'quat="{" ".join(f"{v:.4f}" for v in q / np.linalg.norm(q))}"><freejoint/>'
        f'<geom class="stone" size="{ax[0]:.5f} {ax[1]:.5f} {ax[2]:.5f}"/></body>'
        for k, (ax, p, q) in enumerate(st)
    )
    I = " ".join(f"{v:.8f}" for v in inertia)
    return f"""<mujoco><option timestep="{DT}" integrator="implicitfast" cone="pyramidal" solver="CG" iterations="60"
 tolerance="1e-7" gravity="0 0 -{G}"/><size memory="120M"/>
<default><default class="wall"><geom contype="1" conaffinity="0" friction="0.35 0.002 0.0001" solref="0.0025 1"/></default>
<default class="skin"><geom type="sphere" contype="0" conaffinity="4" friction="{MU_TABLE} 0.002 0.0001" solref="0.003 0.7"/></default>
<default class="stone"><geom type="ellipsoid" contype="2" conaffinity="3" density="{ROCK}" friction="0.5 0.002 0.0001"
 solref="0.0025 1"/></default></default>
<worldbody><body name="table" mocap="true" pos="0 0 -5"><geom name="table" type="box" size="3 3 0.02" pos="0 0 -0.02"
 contype="0" conaffinity="0" friction="{MU_TABLE} 0.002 0.0001"/></body>
<body name="hand" mocap="true"/>
<body name="bottle"><freejoint/><inertial pos="0 0 0" mass="{SHELL_MASS}" diaginertia="{I}"/>{"".join(g)}</body>
{layers}</worldbody>
<equality><weld name="grip" body1="hand" body2="bottle" solref="0.001 1" solimp="0.99 0.999 0.0001"/></equality></mujoco>"""


class Swing:
    """Pose of the held bottle along the planned throw (same as in `throw.py`)."""

    def __init__(self, x):
        self.x = np.array(x, float)
        self.q1, self.qd1, self.grip = self.x[:7], self.x[7:14], self.x[14]
        self.T0 = np.abs(self.qd1).max() / P.ACC
        self.m = P.model()
        self.d = mujoco.MjData(self.m)
        self.link = self.m.body("fr3v2_link7").id
        self.zc = shell_inertia()[0]

    def q(self, t):
        a = self.qd1 / self.T0
        return self.q1 - self.qd1 * self.T0 / 2 + a * t * t / 2

    def pose(self, t):
        self.d.qpos[:7] = self.q(t)
        mujoco.mj_kinematics(self.m, self.d)
        L = self.d.xmat[self.link].reshape(3, 3)
        up = L @ np.array([np.cos(self.grip), np.sin(self.grip), 0])
        R = np.stack([L[:, 2], np.cross(up, L[:, 2]), up], 1)
        return self.d.xpos[self.link] + L[:, 2] * P.GRIP - up * (P.HOLD - self.zc), R


class Pebbles:
    def __init__(self, x, count=190, seed=0, fill=None):
        self.s = Swing(x)
        self.m = mujoco.MjModel.from_xml_string(bottle_xml(count, seed))
        self.d = mujoco.MjData(self.m)
        self.b = self.m.body("bottle").id
        self.va = self.m.jnt_dofadr[self.m.body_jntadr[self.b]]
        skin = (self.m.geom_bodyid == self.b) & (self.m.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
        self.pts = self.m.geom_pos[skin].copy()
        self.stones = np.arange(self.b + 1, self.m.nbody)
        self.load = float(self.m.body_mass[self.b :].sum())
        self.p0, self.R0 = self.s.pose(0)
        self.pour(count, seed)
        self.hold(self.p0, np.eye(3))
        for i in range(self.b, self.m.nbody):
            a = self.m.jnt_qposadr[self.m.body_jntadr[i]]
            self.d.qpos[a : a + 3] += self.p0
        self.run(0.3)

    def pour(self, count, seed):
        """Drop the pebbles down a tall tube first: the bottle's neck is too narrow to start them inside."""
        m = mujoco.MjModel.from_xml_string(bottle_xml(count, seed, TUBE))
        d = mujoco.MjData(m)
        d.mocap_pos[1] = 0
        for _ in range(int(1.2 / DT)):
            mujoco.mj_step(m, d)
        self.d.qpos[:] = d.qpos
        self.d.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
        z = d.xpos[self.stones][:, 2] + self.s.zc
        if z.max() > 0.125:
            raise ValueError(f"pebbles reach {z.max() * 1e3:.0f} mm, into the neck")

    def hold(self, p, R):
        self.d.mocap_pos[1], self.d.mocap_quat[1] = p, quat(R)

    def run(self, T):
        for _ in range(int(round(T / DT))):
            mujoco.mj_step(self.m, self.d)

    def level(self):
        """Top of the resting pile above the bottle's floor (95th percentile of pebble centres)."""
        z = (self.d.xpos[self.stones] - self.d.xpos[self.b]) @ self.R[:, 2] + self.s.zc
        return float(np.quantile(z, 0.95))

    def escaped(self):
        r = (self.d.xpos[self.stones] - self.d.xpos[self.b]) @ self.R
        z = r[:, 2] + self.s.zc
        lim = np.interp(z, PROFILE[:, 0], PROFILE[:, 1])
        return int(((np.hypot(r[:, 0], r[:, 1]) > lim) | (z < 0) | (z > 0.2)).sum())

    @property
    def R(self):
        return self.d.xmat[self.b].reshape(3, 3)

    def swing(self):
        ax = np.zeros(3)
        ang = np.zeros(1)
        q0 = quat(self.R0)
        if q0[0] < 0:
            q0 = -q0
        ang = 2 * np.arccos(np.clip(q0[0], -1, 1))
        ax = q0[1:] / (np.linalg.norm(q0[1:]) + 1e-12)
        n = int(TIME_TURN / DT)
        for i in range(n):
            s = (i + 1) / n
            s = s * s * (3 - 2 * s)
            self.d.mocap_pos[1] = self.p0
            self.d.mocap_quat[1] = np.r_[np.cos(ang * s / 2), np.sin(ang * s / 2) * ax]
            mujoco.mj_step(self.m, self.d)
        self.run(0.2)
        n = int(round(self.s.T0 / DT))
        self.F = []
        for i in range(n):
            p, R = self.s.pose((i + 1) * self.s.T0 / n)
            self.hold(p, R)
            mujoco.mj_step(self.m, self.d)
        self.slip = float(np.linalg.norm(self.d.xpos[self.b] - p))
        self.d.eq_active[0] = 0  # let go

    def fly(self, seconds=0.9, every=4):
        """[(time, degrees turned, lowest point, full state)]"""
        w = self.R @ self.d.qvel[self.va + 3 : self.va + 6]
        self.spin0 = float(np.linalg.norm(w))
        n = np.r_[w[:2], 0] / np.linalg.norm(w[:2])
        e = np.cross(n, [0, 0, 1.0])
        turned = lambda: np.degrees(np.arctan2(self.R[:, 2] @ e, self.R[2, 2]))  # noqa: E731
        a, out = turned(), []
        self.a0 = a
        self.vup = float(self.d.qvel[self.va + 2])
        skin = np.nonzero((self.m.geom_bodyid == self.b) & (self.m.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE))[0]
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        size = mujoco.mj_stateSize(self.m, spec)
        L0 = self.momentum()
        for i in range(int(seconds / DT)):
            mujoco.mj_step(self.m, self.d)
            k = turned()
            a += (k - a + 180) % 360 - 180
            if i % every == 0:
                s = np.zeros(size)
                mujoco.mj_getState(self.m, self.d, s, spec)
                w = np.linalg.norm(self.d.qvel[self.va + 3 : self.va + 6])
                self.kept = float(self.momentum() @ L0 / (L0 @ L0))
                out.append((i * DT, a, self.d.geom_xpos[skin, 2].min() - 0.0005, w, s))
        return out

    def momentum(self):
        """Angular momentum of bottle and pebbles about their joint mass centre: must stay constant in the air."""
        m, d = self.m, self.d
        mujoco.mj_subtreeVel(m, d)
        ids = np.r_[self.b, self.stones]
        M = m.body_mass[ids]
        c, v = M @ d.xipos[ids] / M.sum(), M @ d.subtree_linvel[ids] / M.sum()
        return d.subtree_angmom[ids].sum(0) + (M[:, None] * np.cross(d.xipos[ids] - c, d.subtree_linvel[ids] - v)).sum(
            0
        )

    def press(self, z, k=5e3, c=18.0):
        """Table force on the shell: the same spring, damping and friction per point as `Bottle.free` (matched to filmed
        flips of water bottles). Explicit, so it needs the small time step `FINE`."""
        d = self.d
        R = self.R
        r = self.pts @ R.T
        pen = z - (d.xpos[self.b] + r)[:, 2]
        d.xfrc_applied[self.b] = 0
        hit = pen > 0
        if not hit.any():
            return
        r, v, w = r[hit], d.qvel[self.va : self.va + 3], R @ d.qvel[self.va + 3 : self.va + 6]
        u = v + np.cross(w, r)
        fn = np.maximum(0.0, k * pen[hit] - c * u[:, 2])
        f = np.minimum(MU_TABLE * fn / np.maximum(np.hypot(u[:, 0], u[:, 1]), 1e-9), c)
        F = np.stack([-f * u[:, 0], -f * u[:, 1], fn], 1)
        d.xfrc_applied[self.b] = np.r_[F.sum(0), np.cross(r, F).sum(0)]

    def land(self, state, z, settle=0.8):
        mujoco.mj_setState(self.m, self.d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        self.d.mocap_pos[0] = [0, 0, z]
        mujoco.mj_forward(self.m, self.d)  # positions of the restored state, before the first table force
        up = 1.0
        low = []
        self.m.opt.timestep = FINE
        for _ in range(int(settle / FINE)):
            low.append((self.d.xpos[self.b] + self.pts @ self.R.T)[:, 2].min())
            self.press(z)
            mujoco.mj_step(self.m, self.d)
            up = self.R[2, 2]
            if up < 0.35:
                break
        self.d.xfrc_applied[self.b] = 0
        self.m.opt.timestep = DT
        self.low = np.array(low) - z
        w = float(np.linalg.norm(self.d.qvel[self.va + 3 : self.va + 6]))
        tilt = float(np.degrees(np.arccos(np.clip(up, -1, 1))))
        return dict(tilt=tilt, spin=w, landed=bool(tilt < 4 and w < 1.0))


if __name__ == "__main__":
    t0 = time.time()
    x = np.array(json.load(open(sys.argv[1]))["x"])
    x[6] += np.radians(float(sys.argv[2]))
    x[7:14] *= float(sys.argv[3])
    b = Pebbles(x, int(sys.argv[4]) if len(sys.argv) > 4 else 190)
    lv = b.level()
    b.swing()
    S = b.fly()
    out = [
        f"wrist {sys.argv[2]} speed {sys.argv[3]}: load {b.load * 1e3:.0f} g, pile {lv * 1e3:.0f} mm, grip lag {b.slip * 1e3:.1f} mm, "
        f"released at {b.a0:.0f} deg, spin {b.spin0:.1f}, up {b.vup:.2f} m/s, escaped {b.escaped()}, spin momentum kept {100 * b.kept:.1f}%, {time.time() - t0:.0f} s"
    ]
    Z = np.array([s[2] for s in S])
    A = np.array([s[1] for s in S])
    out.append("  " + " ".join(f"{S[i][0]:.2f}s/{A[i]:.0f}/{Z[i]:.2f}m/{S[i][3]:.1f}" for i in range(0, len(S), 45)))
    top = int(Z.argmax())
    if os.environ.get("LAND", "1") == "1":
        for z in map(float, os.environ.get("TABLES", "1.16 1.22 1.28 1.34 1.40").split()):
            hit = [i for i in range(top, len(S)) if Z[i] <= z]
            if hit and Z[top] > z:
                i = hit[0]
                k = (A[i] + 180) % 360 - 180
                if abs(k) < 60:
                    r = b.land(S[i][4], Z[i])
                    out.append(
                        f"  table {z:.2f}: {A[i]:.0f} deg turned ({k:+.0f}), spin {S[i][3]:.1f} -> hop {b.low.max() * 1e3:.0f} mm, sinks {-b.low.min() * 1e3:.1f}, tilt {r['tilt']:.0f} {'LANDED' if r['landed'] else 'fell'}"
                    )
    out.append(f"  total {time.time() - t0:.0f} s")
    print("\n".join(out), flush=True)
