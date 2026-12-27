"""One continuous take: reach for the bottle, grasp, lift, tilt, shake, throw, land.

python story.py FEEL_DIR/true_frames.pkl CLIP.pkl OUT.pkl
CLIP.pkl is the exported throw (60 frames per second of simulated time). Reaching and closing the fingers are planned
motions without physics (the bottle stands on the table); everything after the grasp comes from the simulations."""

import pickle
import sys

import feel
import mujoco
import numpy as np
import throw as T
from export_scene import Mesher

FPS = 30
WAIT, REACH, CLOSE = 0.8, 1.6, 0.5
OPEN, SHUT = 0.040, 0.0135


def main(shots_path, clip_path, out):
    H, C = pickle.load(open(shots_path, "rb")), pickle.load(open(clip_path, "rb"))
    path = feel.Path()
    th = T.Throw(path.p["x"], H["fill"], H["h"])
    m, d, mesh = th.m, th.d, Mesher(H["fill"], H["h"])

    def frame(t, q, pos, R, water, gap, phase):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        return dict(
            t=t,
            q=np.array(q),
            hand=(d.xpos[th.link].copy(), d.xmat[th.link].reshape(3, 3).copy()),
            geoms=[(d.geom_xpos[g].copy(), d.geom_xmat[g].reshape(3, 3).copy()) for g in range(m.ngeom)],
            pos=pos,
            R=R,
            held=True,
            gap=gap,
            phase=phase,
            v=water[0],
            f=water[1],
        )

    F, shots = [], H["shots"]
    first = shots[0]
    still = mesh(first[4])
    R0 = T.quat_mat(first[3])
    t0 = WAIT + REACH + CLOSE
    for t in np.arange(0, t0, 1 / FPS):
        s = feel.smooth((t - WAIT) / REACH)
        q = path.p["before"] + (path.p["grasp"] - path.p["before"]) * s
        gap = OPEN + (SHUT - OPEN) * feel.smooth((t - WAIT - REACH) / CLOSE)
        F.append(frame(t, q, first[2], R0, still, gap, "look" if t < WAIT else "reach"))
    for t, q, pos, quat, phi in shots:
        phase = next(n for n, a, dur, *_ in path.legs if t <= a + dur or n == "settle")
        F.append(frame(t0 + t, q, pos, T.quat_mat(quat), mesh(phi), SHUT, phase))
    a, b = F[-1], C["frames"][0]
    print(
        f"join: joints {np.degrees(np.abs(a['q'] - b['q']).max()):.2f} deg, bottle {1e3 * np.linalg.norm(a['pos'] - b['pos']):.1f} mm,"
        f" water centre {1e3 * np.linalg.norm(a['R'] @ a['v'].mean(0) - b['R'] @ b['v'].mean(0)):.1f} mm"
    )
    n = len(F)
    t1 = F[-1]["t"] + 1 / FPS
    for f in C["frames"]:
        F.append(dict(f, t=t1 + f["t"], phase="throw" if f["held"] else "flight"))
    print(
        f"table under the first pose: {C['table']:.3f} m, picked up at {first[2].round(3)}, landed at {F[-1]['pos'].round(3)}"
    )
    print(
        f"{n} handling frames at {FPS}/s, {len(F) - n} throw frames at {1 / C['spf']:.0f}/s, release {next(i for i, f in enumerate(F) if not f['held'])}"
    )
    pickle.dump(dict(C, frames=F, handling=n, t0=t0), open(out, "wb"))


if __name__ == "__main__":
    main(*sys.argv[1:4])
