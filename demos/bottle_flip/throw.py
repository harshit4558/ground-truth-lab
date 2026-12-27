"""The FR3 (motor torques, Franka's limits) swings a bottle of simulated water, lets go, and the bottle flies and lands.

Simplified: the grip is rigid and opens instantly. python throw.py PLAN.json FILL_MM GRID_MM [TOUCHDOWN_DEG ...]
First the flight without a table; then landings on tables placed where the bottle has turned to different angles."""

import json
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np
import plan_throw as P
from bottle import G, Bottle, quat_mat  # noqa: F401

DT_ARM = 4e-4
MU = float(os.environ.get("MU", 0.35))  # bottle on platform; assumed


def arm_model():
    s = mujoco.MjSpec.from_file(str(P.HERE / "models/franka_fr3_v2/fr3v2.xml"))
    b = s.body("fr3v2_link7").add_body(name="hand", pos=[0, 0, P.GRIP - 0.06])
    b.mass, b.inertia, b.ipos, b.explicitinertial = P.M_HAND, [0.001, 0.0025, 0.0017], [0, 0, 0], True
    s.option.timestep = DT_ARM
    m = s.compile()
    m.geom_contype[:] = 0  # clearance was checked in the plan
    m.geom_conaffinity[:] = 0
    return m


def mat_quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    return q


def fill_level(b, up_body, volume):
    """Still water of the given volume with `up_body` (bottle axes) pointing up."""
    from bottle import LIB

    s = sum(u * X for u, X in zip(up_body, b.X, strict=True))
    lo, hi = s[b.vol > 0].min(), s[b.vol > 0].max()
    for _ in range(40):
        mid = (lo + hi) / 2
        v = (b.vol * np.clip(0.5 - (s - mid) / b.h, 0, 1)).sum() * b.h**3
        lo, hi = (mid, hi) if v < volume else (lo, mid)
    b.phi[:] = s - mid
    LIB.start(b.g)


class Throw:
    def __init__(self, x, fill, h=0.0042, load=None):
        self.x = np.array(x)
        self.q1, self.qd1, self.grip = self.x[:7], self.x[7:14], self.x[14]
        self.T0 = np.abs(self.qd1).max() / P.ACC
        self.m = arm_model()
        self.d = mujoco.MjData(self.m)
        self.link, self.hand = self.m.body("fr3v2_link7").id, self.m.body("hand").id
        self.d.qpos[:] = self.ref(0)[0]
        mujoco.mj_forward(self.m, self.d)
        b0 = Bottle(fill, h=h)
        vol = float((b0.vol * np.clip(0.5 - b0.phi / b0.h, 0, 1)).sum() * b0.h**3)
        self.b = b0
        self.load = vol * 1000 + b0.mass if load is None else load
        pos, R, _, _ = self.held_pose()
        self.b.pos, self.b.quat = pos, mat_quat(R)
        fill_level(self.b, R.T @ np.array([0, 0, 1.0]), vol)
        self.log, self.peak, self.err = [], np.zeros(7), 0.0

    def ref(self, t):
        """Even speed-up to the release at T0, then even braking."""
        a = self.qd1 / self.T0
        if t <= self.T0:
            return self.q1 - self.qd1 * self.T0 / 2 + a * t * t / 2, a * t, a
        s = min(t - self.T0, self.T0)
        return self.q1 + self.qd1 * s - a * s * s / 2, self.qd1 - a * s, -a * (s < self.T0)

    def held_pose(self):
        d = self.d
        L = d.xmat[self.link].reshape(3, 3)
        up = L @ np.array([np.cos(self.grip), np.sin(self.grip), 0])
        R = np.stack([L[:, 2], np.cross(up, L[:, 2]), up], 1)
        pos = d.xpos[self.link] + L[:, 2] * P.GRIP - up * (P.HOLD - self.b.zc)
        J, Jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        mujoco.mj_jac(self.m, d, J, Jr, pos, self.link)
        return pos, R, J @ d.qvel, Jr @ d.qvel

    def arm_step(self, t, F=None, T=None):
        """Motors: model-based torque plus feedback, cut at Franka's torque limits. F, T: the bottle's pull on the hand."""
        m, d = self.m, self.d
        q, qd, qdd = self.ref(t)
        e, ed = q - d.qpos, qd - d.qvel
        acc = qdd + 900 * e + 60 * ed
        tau = np.zeros(m.nv)
        mujoco.mj_mulM(m, d, tau, acc)
        tau += d.qfrc_bias - d.qfrc_passive + m.dof_frictionloss * np.sign(qd) * (np.abs(qd) > 0.02)
        d.xfrc_applied[:] = 0
        d.qfrc_applied[:] = 0
        if F is not None:
            pos = self.held_pose()[0]
            J, Jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, J, Jr, pos, self.link)
            tau += self.load * J.T @ (J @ acc + np.array([0, 0, G]))  # what the robot believes it holds
            d.qfrc_applied[:] = J.T @ F + Jr.T @ T
        tau = np.clip(tau, -P.TMAX, P.TMAX)
        self.peak = np.maximum(self.peak, np.abs(tau) / P.TMAX)
        self.err = max(self.err, np.abs(e).max())
        self.err_v = np.abs(ed).max()
        d.qfrc_applied[:] += tau
        d.ctrl[:] = 0
        mujoco.mj_step(m, d)

    def swing(self, n=2):
        self.m.actuator_gainprm[:], self.m.actuator_biasprm[:] = 0, 0  # motors are driven by `arm_step`
        t, F, T = 0.0, np.array([0, 0, -G * self.load]), np.zeros(3)
        v0, dt = np.zeros(3), n * DT_ARM
        while t < self.T0 - 1e-9:
            for _ in range(n):
                self.arm_step(t, F, T)
                t += DT_ARM
            mujoco.mj_forward(self.m, self.d)
            pos, R, v, om = self.held_pose()
            b = self.b
            b.held(dt, R.T @ v, R.T @ om)
            b.pos, b.quat = pos, mat_quat(R)
            F = R @ b.F + b.mass * (np.array([0, 0, -G]) - (v - v0) / dt)
            T = R @ b.T
            v0 = v
            self.snap()
        self.t = t

    def snap(self):
        b = self.b
        self.log.append((b.t, self.d.qpos.copy(), b.pos.copy(), b.quat.copy(), b.phi.astype(np.float32).copy()))


def state(b):
    return dict(
        pos=b.pos.copy(),
        quat=b.quat.copy(),
        v=b.v.copy(),
        om=b.om.copy(),
        t=b.t,
        phi=b.phi.copy(),
        p=b.p.copy(),
        w=[w.copy() for w in b.w],
    )


def restore(b, s):
    b.pos, b.quat, b.t = s["pos"].copy(), s["quat"].copy(), s["t"]
    b.v[:], b.om[:], b.phi[:], b.p[:] = s["v"], s["om"], s["phi"], s["p"]
    for w, q in zip(b.w, s["w"], strict=True):
        w[:] = q


def turned(R, n):
    """Signed degrees from upright about the level axis n."""
    e = np.cross(n, [0, 0, 1.0])
    return np.degrees(np.arctan2(R[:, 2] @ e, R[2, 2]))


def spin_momentum(b):
    """Angular momentum of bottle and water about their joint mass centre (world axes)."""
    q, R = b.totals(), b.R
    c = q["m"] * q["com"] / (q["m"] + b.mass)
    return R @ (q["L"] + b.I * b.om - np.cross(c, q["p"] + b.mass * b.v))


def land(a):
    """Landing from a saved flight state; the table touches the bottle's lowest point there."""
    fill, h, s, volume, settle, keep = a
    b = Bottle(fill, h=h)
    vol0 = b.volume0
    restore(b, s)
    b.volume0 = volume if volume else vol0
    low = (b.pos + b.contact_points() @ b.R.T)[:, 2].min()
    t0, up, log = b.t, [], []
    while b.t < t0 + settle:
        b.free(3e-4, table=low, mu=MU)
        up.append(b.R[2, 2])
        if up[-1] < 0.35 and not keep:
            break  # past any chance of coming back
        if keep:
            log.append((b.t, b.pos.copy(), b.quat.copy(), b.phi.astype(np.float32).copy()))
    tilt = np.degrees(np.arccos(np.clip([min(up), up[-1]], -1, 1)))
    spin = float(np.linalg.norm(b.om))
    return dict(
        table=low, max_tilt=tilt[0], end_tilt=tilt[1], end_spin=spin, landed=bool(tilt[1] < 4 and spin < 1.0), log=log
    )


def fly(th, seconds=0.9, dt=5e-4, every=20, pick=None):
    """Free flight: (degrees turned, state) at each step. A full state is 1-2 MB, so the water is kept only at every
    `every`-th step (0: never) and where `pick(turned, b)`, asked at each step on the way down, says so.
    Keeping all of it took gigabytes per process and ran an 8 GB Mac out of memory."""
    b = th.b
    R = b.R
    n = R @ b.om
    n[2] = 0
    n /= np.linalg.norm(n)
    a = [turned(R, n)]
    S, z0 = [], b.pos[2]
    t0 = b.t
    while b.t < t0 + seconds and b.pos[2] > z0 - 1.2:
        b.free(dt)
        k = turned(b.R, n)
        a.append(a[-1] + (k - a[-1] + 180) % 360 - 180)
        falling = bool(S) and b.pos[2] < S[-1][1]["pos"][2]
        full = (every and len(S) % every == 0) or (pick and falling and pick(a[-1], b))
        S.append((a[-1], state(b) if full else dict(pos=b.pos.copy(), quat=b.quat.copy(), om=b.om.copy(), t=b.t)))
    return a[0], S


def touchdowns(th, tables):
    """One flight: {table height: (degrees turned, full state)} where the falling bottle first touches each height."""
    pts, hit = th.b.contact_points(), {}

    def pick(a, b):
        low = (b.pos + pts @ b.R.T)[:, 2].min()
        new = [z for z in tables if z not in hit and low <= z]
        if new:
            s = state(b)
            hit.update({z: (a, s) for z in new})
        return False

    fly(th, every=0, pick=pick)
    return hit


if __name__ == "__main__":
    x, fill, h = (
        json.load(open(sys.argv[1]))["x"],
        float(sys.argv[2]) / 1e3,
        float(sys.argv[3]) / 1e3 if len(sys.argv) > 3 else 0.0042,
    )
    th = Throw(x, fill, h)
    th.swing()
    b = th.b
    u = b.R @ b.v
    print(
        f"release: water+bottle {th.load * 1e3:.0f} g, joint tracking error max {np.degrees(th.err):.2f} deg, motor torque max {100 * th.peak.max():.0f}% of limit, bottle centre z {b.pos[2]:.2f} m, up {u[2]:.2f} m/s, sideways {np.hypot(*u[:2]):.2f} m/s, spin {np.linalg.norm(b.om):.1f}",
        flush=True,
    )
    L = spin_momentum(b)
    n = L / np.linalg.norm(L)
    w = b.R @ b.om / np.linalg.norm(b.om)
    print(
        f"spin momentum axis: height part {n[2]:+.3f}, along bottle {n @ b.R[:, 2]:+.3f}; spin axis {w[2]:+.3f}, {w @ b.R[:, 2]:+.3f}",
        flush=True,
    )
    wants = list(map(float, sys.argv[4:]))
    a0, S = fly(th, pick=lambda a, b: any(abs(a - 360 - w) < 1.0 for w in wants))
    A = np.array([s[0] for s in S])
    Z = np.array([s[1]["pos"][2] for s in S])
    print(
        "released at",
        round(a0),
        "deg; time/turn/height/spin:",
        " ".join(
            f"{(i + 1) * 5e-4:.2f}/{A[i]:.0f}/{Z[i]:.2f}/{np.linalg.norm(S[i][1]['om']):.1f}"
            for i in range(99, len(A), 200)
        ),
        flush=True,
    )
    top = Z.argmax()
    jobs, tag = [], []
    for want in wants:
        ok = np.nonzero(np.abs(A[top:] - 360 - want) < 1.0)[0]
        if len(ok):
            i = top + ok[0]
            jobs.append((fill, h, S[i][1], float(b.volume0), 0.6, False))
            tag.append((want, A[i]))
    pickle.dump(
        dict(x=x, fill=fill, h=h, log=th.log, S=S[::20], volume=float(b.volume0)),
        open(sys.argv[1].replace(".json", f"_{sys.argv[2]}.pkl"), "wb"),
    )
    if len(sys.argv) > 4 and not jobs:
        print("never came round to upright on the way down")
    with Pool(max(1, min(4, len(jobs)))) as p:
        for g, r in zip(tag, p.imap(land, jobs), strict=True):
            r.pop("log")
            print(
                f"touchdown {g[0]:+.0f} deg from upright: "
                + ", ".join(
                    f"{k} {v:.2f}" if not isinstance(v, bool) else ("LANDED" if v else "fell") for k, v in r.items()
                ),
                flush=True,
            )
