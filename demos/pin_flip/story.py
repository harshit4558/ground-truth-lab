"""Everything the video shows, taken from the simulations. python story.py THROW_A.json THROW_B.json OUT.pkl

1 the robot feels pin A, tries throws in its simulator, throws it   2 pin B gets pin A's throw
3 the robot feels pin B, tries throws, throws it"""

import json
import pickle
import sys

import feel
import mujoco
import numpy as np
import pin
import refine
import sim
from plan import P

FPS = 60
OPEN, SHUT = 0.040, 0.0135
LOOK, REACH, CLOSE, REST = 0.7, 1.5, 0.4, 0.3
MOVE = dict(A=1.9, B=3.4)  # s, from the end of the feeling to the start of the throw


def turn(T):
    """Turn joint 1 so that the throw points at the target; everything else stays the same."""
    x, xy = np.array(T["x"]), np.array(T["target"])
    d = np.arctan2(*sim.TARGET[::-1]) - np.arctan2(xy[1], xy[0])
    x[0] += d
    c, s = np.cos(d), np.sin(d)
    return dict(T, x=x, target0=T["target"], target=np.array([[c, -s], [s, c]]) @ xy)


class Scene:
    def __init__(self):
        self.m = P.model()
        self.d = mujoco.MjData(self.m)
        self.link = self.m.body("fr3v2_link7").id
        self.F = []

    def add(self, part, t, q, pos, R, gap, held, **k):
        d = self.d
        d.qpos[:] = q
        mujoco.mj_kinematics(self.m, d)
        hand = (d.xpos[self.link].copy(), d.xmat[self.link].reshape(3, 3).copy())
        G = [(d.geom_xpos[g].copy(), d.geom_xmat[g].reshape(3, 3).copy()) for g in range(self.m.ngeom)]
        self.F.append(
            dict(part=part, t=t, hand=hand, geoms=G, pos=np.array(pos), R=np.array(R), gap=gap, held=held, **k)
        )


def pick(L, t):
    return L[int(np.argmin(np.abs(np.array([q[0] for q in L]) - t)))]


def carry(a, b, move, seconds=35.0, gap=0.03):
    """The move from joint pose a to b with a smooth detour w, clear of both tables and of the arm itself, within limits."""
    import time

    C, arm, u = refine.Clear(), P.Arm(), np.linspace(0, 1, 25)
    line, bump = a + (b - a) * np.array([feel.smooth(v) for v in u])[:, None], 64 * u**3 * (1 - u) ** 3
    fine = np.linspace(0, 1, 400)
    base, fb = np.array([feel.smooth(v) for v in fine]), 64 * fine**3 * (1 - fine) ** 3

    def bad(w):  # 0 when everything is satisfied
        Q = line + bump[:, None] * w
        q = a + (b - a) * base[:, None] + fb[:, None] * w
        v = np.gradient(q, fine, axis=0) / move
        acc = np.gradient(v, fine, axis=0) / move
        o = max(0, 0.05 - np.minimum(P.QMAX - q, q - P.QMIN).min()) + 0.1 * max(0, np.abs(acc).max() - P.ACC)
        for i in range(0, 400, 20):
            lo, up = P.speed_limits(q[i])
            o += max(0, (v[i] - 0.95 * up).max(), (0.95 * lo - v[i]).max())
        for k in Q:
            pts = C.points(k, True)
            g = min(
                np.maximum(np.hypot(*(pts[:, :2] - xy).T) - refine.DISC, pts[:, 2] - h).min()
                for xy, h in ((sim.TARGET, refine.TABLE), (feel.STAND, feel.TABLE))
            )
            o += 10 * max(0, gap - g) + 10 * max(0, arm.clearance(k)) + 10 * max(0, 0.05 - (pts[:, 2].min() + 0.35))
        return o

    rng, t0 = np.random.default_rng(0), time.time()
    w = best = np.zeros(7)
    f = fbest = bad(w)
    sig = 0.5
    while fbest > 0 and time.time() - t0 < seconds:
        y = w + sig * rng.normal(size=7) * (rng.random(7) < 0.5)
        g = bad(y)
        if g < f:
            w, f, sig = y, g, min(1.3 * sig, 0.8)
        else:
            sig *= 0.97
        if f < fbest:
            best, fbest = w, f
        if sig < 0.02:
            w = rng.normal(size=7) * 0.8
            f, sig = bad(w), 0.5
    print("move to the throw: detour", best.round(2), "remaining violation", round(fbest, 4))
    return best


def feeling(S, part, pin_name, path, start, seed):
    c = pin.COM[pin_name]
    L, t, Y, _ = feel.handle(path, c)
    y = feel.readings(Y, c, np.random.default_rng(seed))
    E = feel.estimate(t, Y, y)
    p0, R0 = L[0][2], L[0][3]
    t0 = LOOK + REACH + CLOSE
    for u in np.arange(0, t0, 1 / FPS):
        s = feel.smooth((u - LOOK) / REACH)
        q = path.p["before"] + (path.p["grasp"] - path.p["before"]) * s
        S.add(
            part,
            u,
            q,
            p0,
            R0,
            OPEN + (SHUT - OPEN) * feel.smooth((u - LOOK - REACH) / CLOSE),
            True,
            phase="look" if u < LOOK else "reach",
            feel=-1.0,
        )
    for u in np.arange(0, path.T, 1 / FPS):
        k = pick(L, u)
        phase = next(n for n, a, dur, *_ in path.legs if u <= a + dur + 1e-9)
        S.add(part, t0 + u, k[1], k[2], k[3], SHUT, True, phase=phase, feel=u)
    # carry the pin to where the throw begins
    m = refine.sim.arm(c, pin.HOLD, feel.GRIP)
    d = mujoco.MjData(m)
    a, b = np.array(L[-1][1]), np.array(start)
    move = MOVE[pin_name]
    w = carry(a, b, move)
    for u in np.arange(0, move + REST, 1 / FPS):
        v = min(u / move, 1)
        d.qpos[:] = a + (b - a) * feel.smooth(v) + 64 * v**3 * (1 - v) ** 3 * w
        mujoco.mj_kinematics(m, d)
        i = m.body("pin").id
        S.add(part, t0 + path.T + u, d.qpos, d.xpos[i], d.xmat[i].reshape(3, 3), SHUT, True, phase="move", feel=path.T)
    return dict(t=t, wrench=y, est=E)


def throwing(S, part, pin_name, T, disc):
    c = pin.COM[pin_name]
    r, L = sim.throw(T["x"], c, T["com"], T["table"], log=True, disc=disc)
    rel = r["release"]
    for u in np.arange(0, L[-1][0], 1 / FPS):
        k = pick(L, u)
        q = k[1] if k[1] is not None else sim.ref(T["x"], u)[0]
        S.add(
            part,
            u,
            q,
            k[2],
            k[3],
            min(SHUT + sim.OPEN_SPEED * max(u - rel, 0), OPEN),
            k[1] is not None,
            phase="throw" if u < rel else "flight",
            feel=99.0,
        )
    return r


def ghosts(T, n=14, seed=3):
    """Throws the planner really tried while tuning, simulated with the balance point it felt; the chosen one comes first."""
    rng, out = np.random.default_rng(seed), []
    pick = rng.permutation(len(T["tried"]))[:n]
    X = [T["x"]]
    for k in pick:  # every attempt is aimed at the target by joint 1, like the chosen one
        x = np.array(T["tried"][k]["x"])
        _, xy = refine.quick(x, T["com"], 0.1, 0.5, np.zeros(7), 0, pin.HOLD)
        X.append(turn(dict(T, x=x, target=xy))["x"])
    for i, x in enumerate(X):
        r, L = sim.throw(x, T["com"], T["com"], T["table"], log=True, fingers=i == 0)
        A = np.array(
            [k[2] + k[3][:, 2] * T["com"] for k in L if k[0] <= r["release"] + r["hit"] + 0.02 and k[1] is None][::4]
        )
        out.append(dict(path=A, stands=r["stands"], chosen=i == 0))
    return out


def main(fa, fb, out):
    TA, TB = turn(json.load(open(fa))), turn(json.load(open(fb)))
    S, info = Scene(), {}
    tgt = sim.TARGET
    path = feel.Path(sim.ref(TA["x"], 0)[0])
    info["A"] = feeling(S, "feel A", "A", path, sim.ref(TA["x"], 0)[0], 0)
    info["throw A"] = throwing(S, "throw A", "A", TA, tgt)
    info["wrong B"] = throwing(S, "wrong B", "B", TA, tgt)
    info["B"] = feeling(S, "feel B", "B", path, sim.ref(TB["x"], 0)[0], 0)
    info["throw B"] = throwing(S, "throw B", "B", TB, tgt)
    info["ghosts A"], info["ghosts B"] = ghosts(TA), ghosts(TB)
    for k in ("A", "B"):
        print(
            k,
            "felt balance point %.1f +- %.1f mm" % tuple(1e3 * info[k]["est"][-1][:2]),
            "| throw planned for %.1f" % (1e3 * dict(A=TA, B=TB)[k]["com"]),
        )
    for k in ("throw A", "wrong B", "throw B"):
        r = info[k]
        print(
            k,
            "stands" if r["stands"] else "falls",
            "touched a finger:",
            r["touch"],
            "at",
            r["xy"].round(3),
            f"{np.hypot(*r['xy']):.3f} m, motors {100 * r['peak']:.0f}%",
        )
    print(
        "other throws that land in its simulator: A",
        sum(g["stands"] for g in info["ghosts A"][1:]),
        "B",
        sum(g["stands"] for g in info["ghosts B"][1:]),
        "of 14 each",
    )
    # clearances: arm, hand and held pin against both round tables
    C = refine.Clear()
    for part in dict.fromkeys(f["part"] for f in S.F):
        g = [9.0, 9.0]
        for f in [f for f in S.F if f["part"] == part][::4]:
            pts = [f["geoms"][i][0] + v @ f["geoms"][i][1].T for i, v in C.V] + [f["hand"][0] + C.box @ f["hand"][1].T]
            if f["held"] and f["phase"] not in ("look", "reach", "lift"):
                pts.append(f["pos"] + f["R"][:, 2] * np.linspace(0, 0.2, 20)[:, None])
            q = np.concatenate(pts)
            for j, (xy, h) in enumerate(((tgt, refine.TABLE), (feel.STAND, feel.TABLE))):
                g[j] = min(g[j], np.maximum(np.hypot(*(q[:, :2] - xy).T) - refine.DISC, q[:, 2] - h).min())
        print(f"{part}: gap to the target table {100 * g[0]:.1f} cm, to the start table {100 * g[1]:.1f} cm")
    m, geoms = S.m, []
    for g in range(m.ngeom):
        if m.geom_group[g] == 2 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            k, mat = m.geom_dataid[g], m.geom_matid[g]
            a, n, b, w = m.mesh_vertadr[k], m.mesh_vertnum[k], m.mesh_faceadr[k], m.mesh_facenum[k]
            geoms.append(
                dict(
                    i=g,
                    v=m.mesh_vert[a : a + n].copy(),
                    f=m.mesh_face[b : b + w].copy(),
                    rgba=(m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g]).copy(),
                )
            )
    slug = {k: pin.props(c)["slug"] for k, c in pin.COM.items()}
    pickle.dump(
        dict(
            frames=S.F,
            info=info,
            geoms=geoms,
            target=tgt,
            stand=feel.STAND,
            table=refine.TABLE,
            stand_table=feel.TABLE,
            profile=pin.PROFILE,
            slug=slug,
            slug_size=(pin.SLUG_R, pin.SLUG_H),
            com=pin.COM,
            fps=FPS,
        ),
        open(out, "wb"),
    )
    print(len(S.F), "frames", {k: sum(f["part"] == k for f in S.F) for k in dict.fromkeys(f["part"] for f in S.F)})


if __name__ == "__main__":
    main(*sys.argv[1:4])
