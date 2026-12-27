"""Tune a throw on how often it lands standing, in the robot's own simulator, for a felt balance point.

python refine.py START.json COM_MM SD_MM SECONDS OUT.json   (COM, SD: the robot's estimate and its uncertainty)"""

import json
import sys
import time
from multiprocessing import Pool

import mujoco
import numpy as np
import pin
import plan
import sim
from plan import P

DIST, TABLE, DISC = 1.0, 0.20, 0.10  # target distance from the arm, table height and radius (m)
GAP = 0.50  # horizontal distance from the fingers at release to the target (m)
CLEAR = 0.015
G1 = np.radians(135)  # the pin's direction in the fingers
ARM = {}


def quick(x, com, e, mu, off, dt, hold, table=TABLE):
    """Release state from the arm's kinematics (tracking error is 0.01 deg), then flight and landing."""
    if "m" not in ARM:
        ARM["m"] = sim.arm(0.075, pin.HOLD, G1)
        ARM["d"] = mujoco.MjData(ARM["m"])
    m, d = ARM["m"], ARM["d"]
    T0 = np.abs(x[7:14]).max() / P.ACC
    q, qd, _ = sim.ref(x, T0 + dt)
    d.qpos[:], d.qvel[:] = q + off, qd
    b = m.body("pin").id
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    R = d.xmat[b].reshape(3, 3).copy()
    p = d.xpos[b] - R[:, 2] * (hold - pin.HOLD)
    J, Jr = np.zeros((3, 7)), np.zeros((3, 7))
    mujoco.mj_jac(m, d, J, Jr, p, b)
    k = pin.model(pin.props(com), e=e, mu=mu)
    s = mujoco.MjData(k)
    s.qpos[:3] = p - [0, 0, table]
    mujoco.mju_mat2Quat(s.qpos[3:7], R.ravel())
    s.qvel[:3], s.qvel[3:] = J @ qd, R.T @ (Jr @ qd)
    pr = pin.props(com)
    lip = np.hypot(com, pin.PROFILE[0, 1])
    edge, hit = com / lip, False
    for i in range(int(8 / k.opt.timestep)):
        mujoco.mj_step(k, s)
        hit = hit or s.ncon > 0
        if hit and i % 20 == 0:
            up = s.xmat[1][8]
            if up < 0.5:
                return False, s.qpos[:2].copy()
            if up > edge:  # standing for good once its energy is too small to tip over the rim
                w = s.qvel[3:6]
                Rk = s.xmat[1].reshape(3, 3)
                v = s.qvel[:3] + Rk @ np.cross(w, [0, 0, com])
                E = 0.5 * pr["m"] * v @ v + 0.5 * (pr["It"] * (w[0] ** 2 + w[1] ** 2) + pr["Ia"] * w[2] ** 2)
                if E + pr["m"] * pin.G * (s.qpos[2] + Rk[2, 2] * com) < pr["m"] * pin.G * (lip - 0.0005):
                    return True, s.qpos[:2].copy()
    return False, s.qpos[:2].copy()


def one(a):
    x, com, sd, seeds = a
    R = []
    for s in seeds:
        z = np.random.default_rng(10_000 + s).normal(size=12)
        c = com + sd * z[11]
        R.append(quick(x, c, float(np.clip(0.1 + sim.ERR["bounce"] * z[9], 0, 0.4)), float(np.clip(0.5 + sim.ERR["mu"] * z[10], 0.3, 0.8)),
                       sim.ERR["joint"] * z[:7], sim.ERR["time"] * z[8], pin.HOLD + sim.ERR["hold"] * z[7]))  # fmt: skip
    return np.mean([r[0] for r in R]), np.median([r[1] for r in R], axis=0)


class Clear:
    """Smallest gap between the moving arm, hand and held pin and the target's round table."""

    def __init__(self):
        self.m = P.model()
        self.d = mujoco.MjData(self.m)
        rng, self.V = np.random.default_rng(0), []
        for g in range(self.m.ngeom):
            if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                k = self.m.geom_dataid[g]
                a, n = self.m.mesh_vertadr[k], self.m.mesh_vertnum[k]
                self.V.append((g, self.m.mesh_vert[a : a + n][rng.permutation(n)[:120]]))
        self.link = self.m.body("fr3v2_link7").id
        b = np.stack(
            np.meshgrid(
                np.linspace(-0.03, 0.03, 3), np.linspace(-0.1, 0.1, 7), np.linspace(0.107, P.GRIP, 6), indexing="ij"
            ),
            -1,
        )
        c = np.sqrt(0.5)
        self.box = b.reshape(-1, 3) @ np.array([[c, -c, 0], [c, c, 0], [0, 0, 1]])

    def points(self, q, held=True):
        m, d = self.m, self.d
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        R = d.xmat[self.link].reshape(3, 3)
        pts = [d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T for g, v in self.V] + [
            d.xpos[self.link] + self.box @ R.T
        ]
        if held:
            u = R @ [np.cos(G1), np.sin(G1), 0]
            pts.append(d.xpos[self.link] + R[:, 2] * P.GRIP + u * np.linspace(-0.145, 0.055, 20)[:, None])
        return np.concatenate(pts)

    def gap(self, x, xy, table=TABLE, n=40):
        T0 = np.abs(x[7:14]).max() / P.ACC
        out = 9.0
        for t in np.linspace(0, 2 * T0, n):
            q = self.points(sim.ref(x, t)[0], t <= T0)
            out = min(out, np.maximum(np.hypot(*(q[:, :2] - xy).T) - DISC, q[:, 2] - table).min())
        return out


def main(start, com, sd, seconds, out, workers=4, n=100, lam=12):
    T = json.load(open(start))
    x = np.array(T["x"][:15])
    x[6] += (x[14] - G1 + np.pi) % (2 * np.pi) - np.pi
    x[14] = G1
    arm, chance, clear = P.Arm(), plan.Chance(com), Clear()
    rng = np.random.default_rng(0)
    scale = np.r_[P.QMAX - P.QMIN, 2 * P.VMAX] / 2
    moves = np.tile(
        x[7:14] != 0, 2
    )  # joints that stay still in the start throw stay still: a straight throw stays straight

    def cost(x):
        r = plan.evaluate(arm, chance, x, com, None, TABLE, True)
        return 9.0 if r is None else r["pen"]

    def far(x, xy):
        return np.hypot(*(arm.release(x[:7], x[7:14], x[14])["p"][:2] - xy))

    def score(p, xy, x):
        return (
            p
            - 8 * max(0, abs(np.hypot(*xy) - DIST) - 0.003)
            - 8 * max(0, abs(far(x, xy) - GAP) - 0.003)
            - 15 * max(0, CLEAR - clear.gap(x, xy))
        )

    with Pool(workers) as pool:
        p, xy = one((x, com, sd, range(n)))
        best, sig, t0 = score(p, xy, x), 0.02, time.time()
        first, gen, tried = p, 0, []
        while time.time() - t0 < seconds:
            C = []
            while len(C) < lam:
                y = x.copy()
                y[:14] += sig * scale * rng.normal(size=14) * (rng.random(14) < 0.5) * moves
                if cost(y) < 0.003:
                    C.append(y)
            R = pool.map(one, [(y, com, sd, range(n)) for y in C], chunksize=1)
            F = [score(*r, y) for r, y in zip(R, C, strict=True)]
            i = int(np.argmax(F))
            gen += 1
            tried += [dict(x=y.tolist(), lands=float(r[0])) for y, r in zip(C, R, strict=True)]
            if F[i] > best:
                x, best, p, xy, sig = C[i], F[i], *R[i], min(sig * 1.15, 0.04)
            else:
                sig = max(sig * 0.85, 0.001)
    json.dump(dict(x=x.tolist(), com=com, sd=sd, table=TABLE, target=xy.tolist(), tuned=p, tried=tried), open(out, "w"))
    print(
        f"{out.split('/')[-1]}: {gen} rounds, lands {first:.2f} -> {p:.2f} in the tuning set, gap {far(x, xy):.3f} m, target {np.hypot(*xy):.3f} m at {np.degrees(np.arctan2(*xy[::-1])):.0f} deg, table gap {100 * clear.gap(x, xy):.1f} cm",
        flush=True,
    )


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) / 1e3, float(sys.argv[3]) / 1e3, float(sys.argv[4]), sys.argv[5])
