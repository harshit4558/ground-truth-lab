"""E0a-pre: numerical stability of resting contact across the provisional contact-parameter range.

An object resting alone on the table must stay at rest. For each combination we
simulate 3 s and record horizontal drift and height gain. Output: CSV + summary.
"""

import csv
import itertools
import sys
from pathlib import Path

import numpy as np

from gt.lab.sim import LabSim
from gt.lab.spec import ContactParams, EnvSpec, ObjectSpec, WorldSpec

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "reports/p0/_work/stability_sweep.csv")
OUT.parent.mkdir(parents=True, exist_ok=True)
shapes = {"box": ((0.02, 0.02, 0.017), 0.017), "cylinder": ((0.022, 0.022), 0.022), "sphere": ((0.02,), 0.02)}
rows = []
for (shape, (size, hh)), mass, tc, dr, dt in itertools.product(
    shapes.items(), [0.05, 0.2, 1.5], [0.004, 0.005, 0.0075, 0.01, 0.02, 0.05], [0.2, 0.3, 0.5, 1.0], [0.002, 0.001]
):
    if tc < 2 * dt:
        continue  # MuJoCo would clamp; not a valid configuration
    o = ObjectSpec(
        "a",
        shape,
        size,
        (0.0, 0.0, hh + 1e-4),
        mass_kg=mass,
        mu_roll=0.002,
        contact=ContactParams(timeconst_s=tc, dampratio=dr),
    )
    sim = LabSim(WorldSpec(seed=0, objects=(o,), env=EnvSpec(timestep_s=dt)))
    sim.step(int(0.5 / dt))  # initial settle (drop of 0.1 mm)
    p0, _ = sim.object_pose("a")
    zmax, drift = p0[2], 0.0
    for _ in range(25):
        sim.step(int(0.1 / dt))
        p, _ = sim.object_pose("a")
        zmax = max(zmax, p[2])
        drift = max(drift, float(np.linalg.norm(p[:2] - p0[:2])))
    stable = drift < 1e-3 and (zmax - p0[2]) < 1e-3
    rows.append(
        dict(
            shape=shape,
            mass=mass,
            timeconst=tc,
            dampratio=dr,
            dt=dt,
            drift_m=drift,
            zgain_m=float(zmax - p0[2]),
            stable=stable,
        )
    )
with OUT.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for dt in (0.002, 0.001):
    print(f"--- dt = {dt * 1000:.0f} ms: unstable configurations (shape, mass, timeconst, dampratio) ---")
    bad = [r for r in rows if r["dt"] == dt and not r["stable"]]
    print(f"{len(bad)} of {sum(r['dt'] == dt for r in rows)}")
    for tc in sorted({r["timeconst"] for r in rows if r["dt"] == dt}):
        sub = [r for r in rows if r["dt"] == dt and r["timeconst"] == tc]
        bad_sub = [f"{r['shape']}/{r['mass']}kg/dr{r['dampratio']}" for r in sub if not r["stable"]]
        print(f"  timeconst {tc:6.4f}: {len(bad_sub):2d}/{len(sub)} unstable  " + ", ".join(bad_sub)[:140])
