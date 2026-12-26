"""Turn a simulated throw into frames for rendering: arm pose, bottle pose and a smooth mesh of the water's surface.

python export_scene.py THROW.pkl TOUCHDOWN_DEG OUT.pkl [SECONDS_PER_FRAME]"""

import pickle
import sys

import mujoco
import numpy as np
import plan_throw as P
import throw as T
from bottle import Bottle
from scipy.ndimage import map_coordinates

EDGES = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
CORNER = np.array([[i >> 2 & 1, i >> 1 & 1, i & 1] for i in range(8)])


def surface_net(f):
    """Closed quad mesh of f = 0 (f < 0 inside): one point per crossed cell, one quad per crossed edge."""
    n = np.array(f.shape) - 1
    v = np.stack([f[c[0] : c[0] + n[0], c[1] : c[1] + n[1], c[2] : c[2] + n[2]] for c in CORNER], -1)
    s = v < 0
    on = s.any(-1) & ~s.all(-1)
    cells, v = np.argwhere(on), v[on]
    tot, cnt = np.zeros((len(cells), 3)), np.zeros(len(cells))
    for a, b in EDGES:
        x = (v[:, a] < 0) != (v[:, b] < 0)
        t = v[x, a] / (v[x, a] - v[x, b])
        tot[x] += CORNER[a] + t[:, None] * (CORNER[b] - CORNER[a])
        cnt[x] += 1
    idx = np.full(n, -1)
    idx[on] = np.arange(len(cells))
    quads = []
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        lo, hi = [slice(None)] * 3, [slice(None)] * 3
        lo[a], hi[a] = slice(0, -1), slice(1, None)
        s0, s1 = f[tuple(lo)] < 0, f[tuple(hi)] < 0
        e = np.argwhere(s0 != s1)
        e = e[(e[:, b] > 0) & (e[:, c] > 0) & (e[:, b] < n[b]) & (e[:, c] < n[c])]
        q = []
        for db, dc in ((1, 1), (0, 1), (0, 0), (1, 0)):
            p = e.copy()
            p[:, b] -= db
            p[:, c] -= dc
            q.append(idx[tuple(p.T)])
        q = np.stack(q, 1)
        flip = ~s0[tuple(e.T)]
        q[flip] = q[flip][:, ::-1]
        quads.append(q)
    return cells + tot / cnt[:, None], np.concatenate(quads)


class Mesher:
    def __init__(self, fill, h, up=2):
        self.b = Bottle(fill, h=h)
        n = np.array(self.b.n)
        self.step = h / up
        ax = [np.arange(-0.5, m - 0.5 + 1e-9, 1 / up) for m in n]
        self.g = np.array(np.meshgrid(*ax, indexing="ij"))
        self.x0 = self.b.org + h / 2 + h * np.array([a[0] for a in ax])
        from bottle import wall_distance

        X = [self.b.org[i] + h / 2 + h * self.g[i] for i in range(3)]
        self.wall = wall_distance(np.hypot(X[0], X[1]), X[2] + self.b.zc, self.b.profile)

    def __call__(self, phi):
        f = map_coordinates(phi.astype(float), self.g, order=1, mode="nearest")
        v, q = surface_net(np.maximum(f, self.wall + 2e-4))  # the water fills up to the inside wall
        return (self.x0 + v * self.step).astype(np.float32), q.astype(np.int32)


def main(path, want, out, spf=1 / 90, settle=1.5):
    D = pickle.load(open(path, "rb"))
    th = T.Throw(D["x"], D["fill"], D["h"])
    R = [T.quat_mat(s[1]["quat"]) for s in D["S"]]
    n = R[0] @ D["S"][0][1]["om"]
    n[2] = 0
    n /= np.linalg.norm(n)
    top = int(np.argmax([s[1]["pos"][2] for s in D["S"]]))
    A = np.array([s[0] for s in D["S"]])
    i = top + int(np.argmin(np.abs(A[top:] - 360 - want)))
    r = T.land((D["fill"], D["h"], D["S"][i][1], D["volume"], settle, True))
    seq = [(t, q, p, u, phi) for t, q, p, u, phi in D["log"]]
    seq += [(s["t"], None, s["pos"], s["quat"], s["phi"]) for _, s in D["S"][:i]]
    seq += [(t, None, p, u, phi) for t, p, u, phi in r.pop("log")]
    print(
        "landing",
        {k: (round(v, 2) if not isinstance(v, bool) else v) for k, v in r.items()},
        "turn at touchdown",
        round(A[i] - 360, 1),
    )
    ts, mesh = np.array([s[0] for s in seq]), Mesher(D["fill"], D["h"])
    m, d = th.m, th.d
    frames = []
    for t in np.arange(0, ts[-1], spf):
        s = seq[int(np.argmin(np.abs(ts - t)))]
        d.qpos[:] = s[1] if s[1] is not None else th.ref(t)[0]  # after the release: the planned braking
        mujoco.mj_kinematics(m, d)
        v, q = mesh(s[4])
        L = d.xmat[th.link].reshape(3, 3)
        frames.append(
            dict(
                t=t,
                q=d.qpos.copy(),
                hand=(d.xpos[th.link].copy(), L.copy()),
                geoms=[(d.geom_xpos[g].copy(), d.geom_xmat[g].reshape(3, 3).copy()) for g in range(m.ngeom)],
                pos=s[2],
                R=T.quat_mat(s[3]),
                held=s[1] is not None,
                v=v,
                f=q,
            )
        )
    geoms = []
    for g in range(m.ngeom):
        if m.geom_group[g] == 2 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[g]
            va, vn, fa, fn = m.mesh_vertadr[k], m.mesh_vertnum[k], m.mesh_faceadr[k], m.mesh_facenum[k]
            mat = m.geom_matid[g]
            geoms.append(
                dict(
                    i=g,
                    v=m.mesh_vert[va : va + vn].copy(),
                    f=m.mesh_face[fa : fa + fn].copy(),
                    rgba=(m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g]).copy(),
                )
            )
    b = th.b
    pickle.dump(
        dict(
            frames=frames,
            geoms=geoms,
            table=r["table"],
            result=r,
            profile=b.profile,
            zc=b.zc,
            spf=spf,
            grip=th.grip,
            T0=th.T0,
            GRIP=P.GRIP,
            HOLD=P.HOLD,
        ),
        open(out, "wb"),
    )
    clearance(frames, geoms, r["table"])


def clearance(frames, geoms, table, radius=0.12):
    """Smallest gaps: bottle to arm and hand (after release), arm and hand to a round table under the landing spot."""
    end = frames[-1]["pos"]
    rng = np.random.default_rng(0)
    pick = [g["v"][rng.permutation(len(g["v"]))[:400]] for g in geoms]
    g = np.stack(
        np.meshgrid(
            np.linspace(-0.03, 0.03, 4), np.linspace(-0.1, 0.1, 9), np.linspace(0.107, P.GRIP, 8), indexing="ij"
        ),
        -1,
    ).reshape(-1, 3)
    c, s = np.cos(-np.pi / 4), np.sin(-np.pi / 4)
    box = g @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])  # Franka hand, turned 45 degrees on the flange
    gap_arm, gap_hand, gap_table, fly = [], [], [], []
    for f in frames:
        arm = np.concatenate(
            [p @ f["geoms"][q["i"]][1].T + f["geoms"][q["i"]][0] for p, q in zip(pick, geoms, strict=True)]
        )
        hand = f["hand"][0] + box @ f["hand"][1].T
        ax = f["pos"] + f["R"][:, 2] * np.linspace(-0.07, 0.11, 25)[:, None]
        t = round(f["t"], 3)
        for name, pts, out in (("arm", arm, gap_arm), ("hand", hand, gap_hand)):
            if not f["held"]:
                out.append((np.linalg.norm(pts[:, None] - ax[None], axis=-1).min() - 0.032, t))
            q = np.hypot(*(pts[:, :2] - end[:2]).T) - radius
            gap_table.append((np.maximum(q, pts[:, 2] - table).min(), t, name))
        if not f["held"]:
            q = np.hypot(*(ax[:, :2] - end[:2]).T) - radius
            fly.append((np.maximum(q, ax[:, 2] - table).min() - 0.032, t))
    up = [x for x, f in zip(fly, [f for f in frames if not f["held"]], strict=True) if f["pos"][2] < table + 0.4]
    print(
        len(frames),
        "frames; release at",
        frames[[f["held"] for f in frames].index(False)]["pos"].round(2),
        "landing",
        end.round(2),
        "table",
        round(table, 2),
    )
    print(
        "gap bottle-arm",
        min(gap_arm),
        "| bottle-hand (from release)",
        gap_hand[:12:2],
        "min later",
        min(gap_hand[6:]),
        "| arm/hand-table",
        min(gap_table),
        "| bottle-table on the way up",
        up[:14:2],
        flush=True,
    )


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 1 / 90)
