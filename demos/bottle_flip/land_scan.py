"""Landings from a saved flight at chosen angles. python land_scan.py THROW.pkl WORKERS DEG [DEG ...]"""

import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np
import throw as T


def job(a):
    r = T.land(a[1])
    r.pop("log")
    return a[0], a[2], r


if __name__ == "__main__":
    D = pickle.load(open(sys.argv[1], "rb"))
    if os.environ.get("EXTEND"):  # fly on from the last saved state
        b = T.Bottle(D["fill"], h=D["h"])
        a, s = D["S"][-1]
        T.restore(b, s)
        b.volume0 = D["volume"]
        n0 = T.quat_mat(D["S"][0][1]["quat"]) @ D["S"][0][1]["om"]
        n0[2] = 0
        n = n0 / np.linalg.norm(n0)  # the same axis as in the first part
        for k in range(1, int(float(os.environ["EXTEND"]) / 5e-4) + 1):
            b.free(5e-4)
            t = T.turned(b.R, n)
            a += (t - a + 180) % 360 - 180
            if k % 10 == 0:
                D["S"].append((a, T.state(b)))
        pickle.dump(D, open(sys.argv[1], "wb"))
    A = np.array([s[0] for s in D["S"]])
    Z = np.array([s[1]["pos"][2] for s in D["S"]])
    top = Z.argmax()
    J = []
    print(
        f"top of the arc at {Z[top]:.2f} m, turned {A[top] - 360:+.0f} deg; 0.1 s later {A[min(top + 10, len(A) - 1)] - 360:+.0f}",
        flush=True,
    )
    for w in map(float, sys.argv[3:]):
        i = top + int(np.argmin(np.abs(A[top:] - 360 - w)))
        if abs(A[i] - 360 - w) > 2:
            continue
        J.append(
            (
                A[i] - 360,
                (D["fill"], D["h"], D["S"][i][1], D["volume"], float(os.environ.get("SETTLE", 0.5)), False),
                np.sqrt(2 * T.G * (Z[top] - Z[i])),
            )
        )
    with Pool(int(sys.argv[2])) as p:
        for a, v, r in p.imap(job, J):
            print(
                f"{a:+6.1f} deg, falling {v:.1f} m/s, table {r['table']:.2f}: tilt max {r['max_tilt']:.0f} end {r['end_tilt']:.1f} spin {r['end_spin']:.1f} {'LANDED' if r['landed'] else 'fell'}",
                flush=True,
            )
