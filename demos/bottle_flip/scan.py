"""Which throws land? One flight per (fill, spin): the table is put where the bottle has turned `turn` degrees.
python scan.py FILL_MM SPIN TURN_DEG [GRID_MM]"""

import sys

import numpy as np
from bottle import Bottle, G


def run(fill, spin, turn, h=4.2, settle=0.55):
    b = Bottle(fill / 1e3, h=h / 1e3)
    q = b.totals()
    c = q["m"] * q["com"] / (q["m"] + b.mass)
    b.set_motion(-np.cross([0, spin, 0], c), np.array([0.0, spin, 0]))  # spin about the joint mass centre
    ang, dt = 0.0, 4e-4
    while ang < turn and b.t < 0.9:  # drift-free frame: gravity off changes nothing in free flight
        b.free(dt, gravity=0.0)
        ang += np.degrees(b.om[1] * dt)
    if ang < turn:
        return f"fill {fill:.0f} spin {spin:.1f}: only {ang:.0f} deg in 0.9 s"
    T, om = b.t, b.om[1]
    low = (b.pos + b.contact_points() @ b.R.T)[:, 2].min()
    vz = G * T / 2  # up and back down to about the release height
    q = b.totals()
    dv = b.R.T @ np.array([0, 0, -vz])
    b.v[:] += dv
    for a in range(3):
        b.w[a][:] += dv[a]
    up = []
    while b.t < T + settle:
        b.free(2.5e-4, table=low)
        up.append(b.R[2, 2])
    tilt = np.degrees(np.arccos(np.clip(up[-1], -1, 1)))
    ok = tilt < 6 and np.linalg.norm(b.om) < 1.5
    return f"fill {fill:.0f} spin {spin:.1f} turn {turn:.0f}: flight {T:.2f} s, throw up {vz:.2f} m/s, spin at landing {om:.1f}, max tilt {np.degrees(np.arccos(min(1, max(-1, min(up))))):.0f}, end tilt {tilt:.1f}, end spin {np.linalg.norm(b.om):.1f} {'LANDED' if ok else ''}"


if __name__ == "__main__":
    print(run(*map(float, sys.argv[1:])), flush=True)
