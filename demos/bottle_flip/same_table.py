"""Same throw, same table, one water height: does it land? python same_table.py PLAN.json FILL_MM GRID_MM TABLE_Z"""

import json
import sys

import numpy as np
import throw as T
from feel import TABLE_XY


def outcome(x, fill, h, table, settle=1.5):
    th = T.Throw(x, fill, h)
    th.swing()
    _, S = T.fly(th)
    top = int(np.argmax([s[1]["pos"][2] for s in S]))
    pts = th.b.contact_points()
    for a, s in S[top:]:
        P = s["pos"] + pts @ T.quat_mat(s["quat"]).T
        if P[:, 2].min() <= table:
            low = P[P[:, 2].argmin()]
            off = float(np.hypot(*(low[:2] - TABLE_XY)))
            if off > 0.12:
                return dict(turn=a - 360, off=off, landed=False, why="missed the table")
            r = T.land((fill, h, s, float(th.b.volume0), settle, False))
            r.pop("log")
            return dict(turn=a - 360, off=off, **r)
    return dict(landed=False, why="still in the air after 0.9 s")


if __name__ == "__main__":
    f = float(sys.argv[2])
    r = outcome(json.load(open(sys.argv[1]))["x"], f / 1e3, float(sys.argv[3]) / 1e3, float(sys.argv[4]))
    print(
        f"{f:g} mm:",
        {k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()},
        flush=True,
    )
