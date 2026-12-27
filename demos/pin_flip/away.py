"""Choose how the arm moves away after the release, so that fingers and hand stay clear of the flying pin.

python away.py THROW.json [SECONDS]   adds x[15:23] to the file. Release, flight and landing are not changed.
Among the clear ways, it takes the one where the hand follows the pin towards the target the least.
Clear of both pins, A and B, so that a throw is compared between pins without the hand getting in the way."""

import json
import sys
import time
from multiprocessing import Pool

import mujoco
import numpy as np
import pin
import refine
import sim
from plan import P

GAP, TABLE_GAP = 0.006, 0.015
FELT = (0.0607, 0.0904)  # balance points as the robot felt them


class Away:
    def __init__(self, x, belief):
        self.x, self.C, self.arm = np.array(x[:15]), refine.Clear(), P.Arm()
        self.f = sim.finger_points()[::3]
        m, b = self.arm.m, self.arm.b  # the torque check includes the hand
        w = P.M_HAND / (P.M_HAND + m.body_mass[b])
        m.body_ipos[b] = (1 - w) * m.body_ipos[b] + w * np.array([0, 0, 0.14])
        m.body_mass[b] += P.M_HAND
        self.T0 = np.abs(self.x[7:14]).max() / P.ACC
        self.t = np.arange(0.004, 0.45, 0.006)
        self.empty = P.model()
        self.fly = []
        for c in FELT:  # the pin's path without any fingers
            r, L = sim.throw(self.x, c, belief, refine.TABLE, log=True, fingers=False)
            q = [k for k in L if k[1] is None and k[0] <= r["release"] + r["hit"]]
            T = np.array([k[0] - r["release"] for k in q])
            self.fly.append(
                [(q[i][2], q[i][3]) if t <= T[-1] else None for t in self.t for i in [int(np.argmin(np.abs(T - t)))]]
            )

    def gap(self, pts, pose):
        p = (pts - pose[0]) @ pose[1]
        r = np.interp(p[:, 2], pin.PROFILE[:, 0], pin.PROFILE[:, 1])
        over = np.maximum(np.maximum(-p[:, 2], p[:, 2] - 0.2), 0)
        side = np.hypot(p[:, 0], p[:, 1]) - r
        return np.where(over > 0, np.hypot(np.maximum(side, 0), over), side).min()

    def follow(self, b):
        """How far the hand moves on towards the target after the release, and its whole path (m)."""
        m, d, out = self.C.m, self.C.d, []
        for t in np.arange(0, 0.8, 0.03):
            d.qpos[:] = sim.ref(np.r_[self.x, b], self.T0 + t)[0]
            mujoco.mj_kinematics(m, d)
            out.append(d.xpos[self.C.link] + d.xmat[self.C.link].reshape(3, 3)[:, 2] * P.GRIP)
        out = np.array(out)
        r = np.hypot(*(out[:, :2] - sim.TARGET).T)
        return r[0] - r.min(), np.linalg.norm(np.diff(out, axis=0), axis=1).sum()

    def check(self, b):
        """Worst margins; each must be >= 0."""
        x = np.r_[self.x, b]
        ts = np.arange(0, 0.6, 0.02)
        Q = [sim.ref(x, self.T0 + t) for t in ts]
        room = min(np.minimum(P.QMAX - q, q - P.QMIN).min() for q, _, _ in Q) - 0.05
        lim = [P.speed_limits(q) for q, _, _ in Q]
        speed = min(min((0.98 * u - v).min(), (v - 0.98 * lo).min()) for (_, v, _), (lo, u) in zip(Q, lim, strict=True))
        if min(room, speed) < 0:
            return dict(room=room, speed=speed, fingers=-1.0)
        fingers, self.prof = 9.0, np.full(len(self.t), np.nan)
        c = np.sqrt(0.5)
        m, d = self.C.m, self.C.d
        for i, t in enumerate(self.t):
            pose = [f[i] for f in self.fly if f[i] is not None]
            if not pose:
                continue
            d.qpos[:] = sim.ref(x, self.T0 + t)[0]
            mujoco.mj_kinematics(m, d)
            R, p = d.xmat[self.C.link].reshape(3, 3), d.xpos[self.C.link]
            g = min(sim.SHUT + sim.OPEN_SPEED * t, sim.OPEN)
            pts = [self.C.box[self.C.box[:, 2] < 0.165]]  # the hand's body
            for s in (1, -1):
                f = self.f * [s, s, 1] + [0, s * g, 0]
                pts.append(np.stack([c * (f[:, 0] + f[:, 1]), c * (f[:, 1] - f[:, 0]), f[:, 2] + 0.107 + 0.0584], 1))
            w = p + np.concatenate(pts) @ R.T
            if t > 0.01:  # the wanted gap grows from 0 to GAP while the fingers open
                g = min(self.gap(w, q) for q in pose) - GAP * min(1, (t - 0.01) / 0.07)
                self.prof[i] = g
                fingers = min(fingers, g)
        table = min(
            np.maximum(np.hypot(*(q[:, :2] - sim.TARGET).T) - refine.DISC, q[:, 2] - refine.TABLE).min()
            for q in (self.C.points(a, False) for a, _, _ in Q[::2])
        )
        body = -max(self.arm.clearance(q) for q, _, _ in Q[::3])
        tq = 0.0
        e = self.arm.d
        for q, v, a in Q[::3]:
            e.qpos[:], e.qvel[:], e.qacc[:] = q, v, a
            mujoco.mj_inverse(self.arm.m, e)
            tq = max(tq, (np.abs(e.qfrc_inverse[:7]) / P.TMAX).max())
        return dict(room=room, speed=speed, fingers=fingers, table=table - TABLE_GAP, body=body, torque=0.8 - tq)


def main(path, seconds=40.0):
    T = json.load(open(path))
    # first turn joint 1 so that the throw points at the target; the throws tried while tuning turn with it
    d = float(np.arctan2(*sim.TARGET[::-1]) - np.arctan2(T["target"][1], T["target"][0]))
    wrap = lambda q: float((q + np.pi) % (2 * np.pi) - np.pi)  # noqa: E731
    T["x"][0] = wrap(T["x"][0] + d)
    for t in T.get("tried", []):
        t["x"][0] = wrap(t["x"][0] + d)
    T["target"] = (np.hypot(*T["target"]) * sim.TARGET / np.hypot(*sim.TARGET)).tolist()
    A = Away(T["x"], T["com"])
    a0 = np.r_[-A.x[7:14] / A.T0, 0.15]
    print("even braking:", {k: round(float(v), 4) for k, v in A.check(a0).items()})
    with Pool(6) as pool:
        best = max(pool.starmap(climb, [(A.x, T["com"], s, seconds) for s in range(6)]), key=lambda r: r[0])
    f, b, r, n = best
    if min(r.values()) < -1e-9:
        sys.exit(f"no way clear in {n} tries; nearest { ({k: round(float(v), 4) for k, v in r.items()}) }")
    T["x"] = np.r_[A.x, b].tolist()
    json.dump(T, open(path, "w"))
    print(
        f"{path.split('/')[-1]}: fingers clear the pins (over {1e3 * GAP:.0f} mm once open), table by {100 * (r['table'] + TABLE_GAP):.1f} cm, torque at most {100 * (0.8 - r['torque']):.0f}%, hand follows by {100 * A.follow(b)[0]:.1f} cm"
    )


def climb(x, com, seed, seconds):
    """Climbs from many starts: violations first, then the least following."""
    A, rng, t0, n, best = Away(x, com), np.random.default_rng(seed), time.time(), 0, None
    weight = dict(room=1, speed=1, fingers=10, table=10, body=10, torque=1)
    lo, hi = np.r_[np.full(7, -P.ACC), 0.08], np.r_[np.full(7, P.ACC), 0.35]
    moves = x[7:14] != 0  # a straight throw also ends straight
    step = np.r_[np.ones(7) * moves, 0.02]

    def value(b):
        r = A.check(b)
        near, path = A.follow(b)
        return 20 * sum(min(0.0, r.get(k, 0)) * w for k, w in weight.items()) - near - 0.3 * path, r

    while time.time() - t0 < seconds:
        h = rng.uniform(0.12, 0.3)
        a = -A.x[7:14] / A.T0 if rng.random() < 0.5 else -np.sign(A.x[7:14]) * np.minimum(P.ACC, np.abs(A.x[7:14]) / h)
        b, sig = np.clip(np.r_[a + rng.normal(size=7) * rng.choice([0, 2, 5]) * moves, h], lo, hi), 3.0
        f, r = value(b)
        while sig > 0.05 and time.time() - t0 < seconds:
            y = np.clip(b + sig * step * rng.normal(size=8) * (rng.random(8) < 0.5), lo, hi)
            g, q = value(y)
            n += 1
            if g > f:
                b, r, f, sig = y, q, g, min(sig * 1.2, 5)
            else:
                sig *= 0.97
        if best is None or f > best[0]:
            best = (f, b, r)
    return *best, n


if __name__ == "__main__":
    main(sys.argv[1], *(float(v) for v in sys.argv[2:3]))
