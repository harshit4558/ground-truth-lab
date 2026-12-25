"""Cylinder rolling-friction study (exploratory): two taps as in `newprobes`, then a rock from rest. Saves noisy tracks.

OMP_NUM_THREADS=1 PYTHONPATH=src:scripts .venv/bin/python scripts/p0_cylinder_roll.py N WORKERS
"""

from __future__ import annotations

import math
import pickle
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from gt.analysis import e0b, newprobes
from gt.lab import primitives as P

SEED0 = 470_000_000
OUT = Path("reports/p0/_work/cylinder_roll.pkl")


def rock(r: newprobes.Rec, rad: float, angle=math.pi / 2):
    """Let the cylinder settle heavy side down, grip it, turn it about its own axis, set it down, let go and watch."""
    s = r.s
    r.run(newprobes._until_still(s, r.name, 6.0))
    newprobes._grip(r)
    r.run(P.move_to(s, s.probe_target() + np.array([0, 0, 0.08]), 0.15))
    r.run(newprobes._rotate(s, (1, 0, 0), angle, 0.8))
    d = -s.object_pose(r.name)[0]
    d[1] -= 0.05
    d[2] = 0.0
    r.run(P.move_to(s, s.probe_target() + d, 0.3))
    r.run(P.wait(s, 0.2))
    z = s.object_pose(r.name)[0][2]
    r.run(P.move_to(s, s.probe_target() - np.array([0, 0, z - rad - 0.0005]), 0.08))
    r.run(P.wait(s, 0.3))
    s.set_weld_here(f"grip_{r.name}", False)
    r.run(P.move_to(s, s.probe_target() - np.array([0, 0.04, 0]), 0.3), "rock")
    r.run(P._retract(s))
    r.run(P.wait(s, 5.0), "rockwatch")


def one(i):
    seed = SEED0 + i
    rng = np.random.default_rng(seed)
    theta = e0b.sample_theta("cylinder", "G", rng)
    world = e0b.single_object_world("cylinder", theta, rng, seed)
    r, why = newprobes.Rec(world), ""
    try:
        newprobes.act(r, "roll", "cylinder")
        rock(r, world.objects[0].size_m[0])
    except (newprobes.Abort, P.SafetyViolation) as e:
        why = str(e)[:40]
    o = r.observe(rng)
    keep = {"ti": o["ti"], "pos": o["pos"], "quat": o["quat"], "tc": np.array(r.t), "pc": np.array(r.pos),
            "qc": np.array(r.quat)}  # fmt: skip
    return {"theta": theta, "ctx": e0b.context(world), "marks": r.marks, "why": why, "missing": r.missing, **keep}


if __name__ == "__main__":
    n, t0 = int(sys.argv[1]), time.time()
    with Pool(int(sys.argv[2])) as p:
        rows = p.map(one, range(n), chunksize=4)
    OUT.write_bytes(pickle.dumps(rows))
    print(n, f"{time.time() - t0:.0f}s", Counter(r["why"][:25] for r in rows).most_common(6),
          "rock seen", sum("rockwatch" in r["marks"] for r in rows))  # fmt: skip
