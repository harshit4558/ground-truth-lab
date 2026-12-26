"""E0c-N simulation: new probing actions (`gt.analysis.newprobes`). Resumable: one file per chunk,
stamped with a hash of the simulation source; chunks from other source versions are refused, never mixed.
MODE: pilot3 | active1 | dev2 | dev3 | dev4 | main (SEED).

  OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python scripts/p0_new_probes_simulate.py MODE WORKERS N_PER_SHAPE
"""

from __future__ import annotations

import hashlib
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

from gt.analysis import e0b, newprobes, rockfit

WORK = Path("reports/p0/_work/new_probes")
SEED = {
    "pilot": 410_000_000,
    "pilot2": 420_000_000,
    "pilot3": 430_000_000,
    "active1": 460_000_000,
    "dev2": 480_000_000,
    "dev3": 490_000_000,
    "dev4": 500_000_000,
    "main": 510_000_000,
}
CHUNK = 50
SRC = [Path("src/gt/analysis") / f"{n}.py" for n in ("newprobes", "rockfit", "e0b", "noise")]
SRC.append(Path("src/gt/analysis/rocktrack.c"))


def source_stamp() -> str:
    files = [*SRC, *sorted(Path("src/gt/lab").glob("*.py"))]
    return hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()[:16]


def read_chunk(f: Path) -> dict:
    d = pickle.loads(f.read_bytes())
    return d if isinstance(d, dict) else {"stamp": "none", "rows": d}


def job(a):
    mode, si, k, stamp = a
    shape = e0b.SHAPES[si]
    f = WORK / mode / f"{shape}_{k:04d}.pkl"
    if f.exists():
        if read_chunk(f)["stamp"] != stamp:
            raise RuntimeError(f"{f} was made by a different source version; use a new mode/seed range")
        return 0
    out = []
    for i in range(k * CHUNK, (k + 1) * CHUNK):
        seed = SEED[mode] + si * 1_000_000 + i
        try:
            out.append(newprobes.simulate(shape, seed))
        except Exception as e:  # recorded and counted, never silently dropped
            out.append({"error": f"{type(e).__name__}: {e}", "seed": seed})
    tmp = f.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps({"stamp": stamp, "rows": out}))
    tmp.rename(f)
    return sum("error" in r for r in out)


if __name__ == "__main__":
    mode, workers, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    t0, stamp = time.time(), source_stamp()
    if mode == "main":  # the confirmatory data may only be made by the frozen code, after the freeze
        from p0_new_probes_confirm import check_freeze

        assert check_freeze()["n"] == n, "sample size differs from the freeze"
    rockfit._lib()  # compile once, and fail now rather than in every sample, if there is no C compiler
    (WORK / mode).mkdir(parents=True, exist_ok=True)
    jobs = [(mode, s, k, stamp) for k in range(n // CHUNK) for s in range(3)]
    with Pool(workers) as p:
        errs = 0
        for d, e in enumerate(p.imap_unordered(job, jobs), 1):
            errs += e
            print(f"{d}/{len(jobs)} chunks, {errs} errors, {(time.time() - t0) / 60:.1f} min", flush=True)
