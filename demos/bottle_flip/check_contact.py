"""Simple drops with an expected outcome. python check_contact.py TILT_DEG FALL_MS SIDE_MS SPIN [C] [K] [MU]"""

import sys

import numpy as np
import throw as T
from bottle import G, Bottle, rot_quat


def drop(tilt, fall, side=0.0, spin=0.0, c=18.0, k=5e3, mu=0.35, fill=0.045, h=0.0042, T_end=0.45):
    b = Bottle(fill, h=h)
    vol = b.volume0
    b.quat = rot_quat([0, np.radians(tilt), 0])
    T.fill_level(b, b.R.T @ np.array([0, 0, 1.0]), vol)
    b.pos = np.array([0, 0, 0.3])
    b.set_motion(b.R.T @ np.array([side, 0, -fall]), np.array([0, spin, 0]))
    low = (b.pos + b.contact_points() @ b.R.T)[:, 2].min() - 1e-4
    E, gap, up, m = [], [], [], b.totals()["m"] + b.mass
    while b.t < T_end and (not up or up[-1] > 0.3):
        b.free(3e-4, table=low, c=c, k=k, mu=mu)
        q = b.totals()
        E.append(
            q["ke"]
            + 0.5 * b.mass * b.v @ b.v
            + 0.5 * b.I @ b.om**2
            + G * (q["m"] * (b.pos + b.R @ q["com"])[2] + b.mass * b.pos[2])
        )
        gap.append((b.pos + b.contact_points() @ b.R.T)[:, 2].min() - low)
        up.append(b.R[2, 2])
    E = np.array(E)
    e_in = 0.5 * m * (fall**2 + side**2)
    a = np.degrees(np.arccos(np.clip(up, -1, 1)))
    return f"tilt {tilt:3.0f} fall {fall:.1f} side {side:.1f} spin {spin:.1f} | c {c:.0f} k {k:.0e} mu {mu:.2f}: end tilt {a[-1]:5.1f} (max {a.max():.0f}), bounce {1e3 * max(gap):.0f} mm, sinks {-1e3 * min(gap):.1f} mm, energy gained after impact at most {np.max(E - np.minimum.accumulate(E)) * 1e3:.1f} mJ of {1e3 * e_in:.0f} mJ, {'stands' if a[-1] < 6 else 'FELL' if a[-1] > 60 else 'rocking'}"


if __name__ == "__main__":
    print(drop(*map(float, sys.argv[1:])), flush=True)
