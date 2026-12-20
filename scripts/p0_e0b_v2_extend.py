"""E0b v2, D-144: extend every v2 stratum from 6,000 to 12,000 objects for the pre-registered M = 12,000 re-run.

Uses the frozen simulation code unchanged (`p0_e0b_simulate.job` / `pack`, body-frame features on). New objects use
seeds base + 6000 … base + 11999, which are disjoint from the first run (base + 0 … 5999) and from other strata
(bases 1,000,000 apart). The merged file keeps the first 6,000 rows in their original order and appends the new ones.

Run from the repo root:  PYTHONPATH=src:scripts .venv/bin/python scripts/p0_e0b_v2_extend.py 7
"""

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import p0_e0b_simulate as S

from gt.analysis import e0b

SRC = S.WORK_V2
DST = Path("reports/p0/_work/e0b_v2_m12")
N_OLD, N_NEW = 6000, 6000
PARTS = ["A-K", "A-G", "R"]


def merge(old: dict, new: dict) -> dict:
    out = {}
    for k, v in old.items():
        if k == "T_names":
            assert list(v) == list(new[k])
            out[k] = v
        else:
            assert v.shape[0] == N_OLD and new[k].shape[0] == N_NEW and v.shape[1:] == new[k].shape[1:], k
            out[k] = np.concatenate([v, new[k]], axis=0)
    assert set(old) == set(new)
    return out


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    parts = sys.argv[2].split(",") if len(sys.argv) > 2 else PARTS
    DST.mkdir(parents=True, exist_ok=True)
    summary = {}
    with Pool(workers) as pool:
        for part, shape in S.strata(parts):
            base = S.SEED_BASE_V2[part] + 1_000_000 * (e0b.SHAPES.index(shape) if shape in e0b.SHAPES else 3)
            t0 = time.perf_counter()
            results = pool.map(S.job, [(part, shape, base + i, True) for i in range(N_OLD, N_OLD + N_NEW)], chunksize=4)
            new, errors, reasons = S.pack(part, shape, results)
            if errors:  # rows must stay aligned and complete; stop rather than merge a short file
                raise RuntimeError(f"{part} {shape}: {len(errors)} errors, e.g. {errors[0]['error']}")
            with np.load(SRC / f"{part}_{shape}.npz") as z:
                old = {k: z[k] for k in z.files}
            out = merge(old, new)
            prims = e0b.REL_PRIMS if part == "R" else e0b.PRIMS
            finite = all(np.all(np.isfinite(v)) for k, v in out.items() if v.dtype.kind == "f")
            summary[f"{part}/{shape}"] = {"n_total": len(out["T"]), "n_new": len(new["T"]), "n_errors": len(errors),
                                          "abort_rate_new": {p: float(new[f"{p}/aborted"].mean()) for p in prims},
                                          "all_finite": finite, "wall_s": time.perf_counter() - t0}  # fmt: skip
            np.savez_compressed(DST / f"{part}_{shape}.npz", **out)
            print(part, shape, json.dumps(summary[f"{part}/{shape}"]), flush=True)
    (DST / "extend_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
