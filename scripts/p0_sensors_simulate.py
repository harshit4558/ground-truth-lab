"""E0s simulation: every action once per object, seen by every sensor suite (`gt.analysis.sensors`).
Resumable, one stamped file per chunk; waits while the computer runs on a low battery.

  OMP_NUM_THREADS=1 PYTHONPATH=src:scripts .venv/bin/python scripts/p0_sensors_simulate.py MODE WORKERS N_PER_SHAPE
"""

from __future__ import annotations

import hashlib
import os
import pickle
import re
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

from p0_new_probes_simulate import SRC, read_chunk

from gt.analysis import e0b, rockfit, sensors, sensors_all

WORK = Path("reports/p0/_work/sensors")
SEED = {"base1": 520_000_000, "all1": 530_000_000}  # stage 2: new actions; stage 3: all actions, more sensors
SIM = {"base1": sensors.simulate, "all1": sensors_all.simulate}
CHUNK = 25
LOW_BATTERY = int(os.environ.get("LOW_BATTERY", 25))  # percent


def source_stamp() -> str:
    files = [
        *SRC,
        *(Path("src/gt/analysis") / f for f in ("sensors.py", "sensors_all.py")),
        *sorted(Path("src/gt/lab").glob("*.py")),
    ]
    return hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()[:16]


def wait_for_power():
    while True:
        s = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, check=False).stdout
        pct = re.search(r"(\d+)%", s)
        if "Battery Power" not in s or not pct or int(pct[1]) >= LOW_BATTERY:
            return
        time.sleep(30)


def job(a):
    mode, si, k, stamp = a
    shape = e0b.SHAPES[si]
    f = WORK / mode / f"{shape}_{k:04d}.pkl"
    if f.exists():
        if read_chunk(f)["stamp"] != stamp:
            raise RuntimeError(f"{f} was made by a different source version; use a new mode/seed range")
        return 0
    wait_for_power()
    out = []
    for i in range(k * CHUNK, (k + 1) * CHUNK):
        seed = SEED[mode] + si * 1_000_000 + i
        try:
            out.append(SIM[mode](shape, seed))
        except Exception as e:  # recorded and counted, never silently dropped
            out.append({"error": f"{type(e).__name__}: {e}", "seed": seed})
    tmp = f.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps({"stamp": stamp, "rows": out}))
    tmp.rename(f)
    return sum("error" in r for r in out)


if __name__ == "__main__":
    mode, workers, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    t0, stamp = time.time(), source_stamp()
    rockfit._lib()
    (WORK / mode).mkdir(parents=True, exist_ok=True)
    jobs = [(mode, s, k, stamp) for k in range(n // CHUNK) for s in range(3)]
    with Pool(workers) as p:
        errs = 0
        for d, e in enumerate(p.imap_unordered(job, jobs), 1):
            errs += e
            print(f"{d}/{len(jobs)} chunks, {errs} errors, {(time.time() - t0) / 60:.1f} min", flush=True)
