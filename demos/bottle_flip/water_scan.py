"""One water bottle, one throw: how does it touch tables of several heights, and does it stay standing?

python water_scan.py PLAN.json FILL_MM WRIST_DEG SPEED GRID_MM "TABLES" OUT.txt"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import throw as T

if __name__ == "__main__":
    t0 = time.time()
    fill, wrist, speed, h = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]) / 1e3
    x = np.array(json.load(open(sys.argv[1]))["x"])
    x[7:14] *= speed
    x[6] += np.radians(wrist)
    th = T.Throw(x, fill / 1e3, h)
    th.swing()
    vol = float(th.b.volume0)
    out = [
        f"water {fill:g} mm, wrist {wrist:g}, speed {speed:g}: load {th.load * 1e3:.0f} g, "
        f"torque {100 * th.peak.max():.0f}%, tracking {np.degrees(th.err):.2f} deg, spin {np.linalg.norm(th.b.om):.1f}"
    ]
    hit = T.touchdowns(th, [float(z) for z in sys.argv[6].split()])
    for z, (a, s) in sorted(hit.items()):
        k = (a + 180) % 360 - 180
        line = f"  table {z:.2f}: {a:.0f} deg turned ({k:+.0f}), spin {np.linalg.norm(s['om']):.1f}"
        if abs(k) < 35:
            r = T.land((fill / 1e3, h, s, vol, 1.0, False))
            line += f" -> tilt {r['end_tilt']:.0f}, spin {r['end_spin']:.1f} {'LANDED' if r['landed'] else 'fell'}"
        out.append(line)
        Path(sys.argv[7]).write_text("\n".join(out) + f"\n  {time.time() - t0:.0f} s so far\n")
