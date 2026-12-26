"""Which touchdowns survive? Prints fall speed, tilt (+ = turned too far) and spin. python map_landing.py FILL_MM WORKERS"""

import sys
from multiprocessing import Pool

from check_contact import drop


def job(a):
    f, tilt, fall, spin = a
    return a, drop(tilt, fall, 0.3, spin, fill=f / 1e3, T_end=0.3).split(", ")[-1], None


if __name__ == "__main__":
    f = float(sys.argv[1])
    J = [(f, t, v, w) for v in (1.0, 1.6, 2.2) for w in (3.0,) for t in (-15, -8, -4, 0, 4, 8, 15)]
    with Pool(int(sys.argv[2])) as p:
        R = {a: r for a, r, _ in p.imap_unordered(job, J)}
    for v in (1.0, 1.6, 2.2):
        print(
            f"water {f:.0f} mm, falling {v} m/s, spin 3: "
            + "  ".join(f"{t:+d}:{R[(f, t, v, 3.0)]}" for t in (-15, -8, -4, 0, 4, 8, 15)),
            flush=True,
        )
