"""E0c-A (active learning) simulation: the five original actions on the same objects as a new-probe run.

`e0b.simulate_single` and `newprobes.simulate` draw θ and the scene identically from a seed, so the two sets pair up
object by object (θ is asserted equal). Resumable; run the new-probe simulation for MODE first.

  OMP_NUM_THREADS=1 PYTHONPATH=src:scripts .venv/bin/python scripts/p0_active_simulate.py {pilot3|active1} WORKERS
"""

from __future__ import annotations

import pickle
import sys
import time
from multiprocessing import Pool

from p0_new_probes_simulate import CHUNK, SEED, WORK, read_chunk

from gt.analysis import e0b


def job(a):
    mode, f = a
    out = WORK / f"{mode}_orig" / f.name
    if out.exists():
        return 0
    shape, k = f.stem.split("_")
    ref, rows = read_chunk(f)["rows"], []
    for i, r in enumerate(ref):
        seed = SEED[mode] + e0b.SHAPES.index(shape) * 1_000_000 + int(k) * CHUNK + i
        d = e0b.simulate_single(shape, "G", seed, ("expected",), raw=False, body_frame=True)
        assert "error" in r or d["theta"] == r["theta"], (shape, seed)
        rows.append({p: d["prims"][p]["levels"]["expected"]["F"] for p in e0b.PRIMS} | {"theta": d["theta"]})
    tmp = out.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(rows))
    tmp.rename(out)
    return len(rows)


if __name__ == "__main__":
    mode, workers, t0 = sys.argv[1], int(sys.argv[2]), time.time()
    (WORK / f"{mode}_orig").mkdir(exist_ok=True)
    files = [(mode, f) for f in sorted((WORK / mode).glob("*.pkl"))]
    with Pool(workers) as p:
        for d, _ in enumerate(p.imap_unordered(job, files), 1):
            print(f"{d}/{len(files)} chunks, {(time.time() - t0) / 60:.1f} min", flush=True)
