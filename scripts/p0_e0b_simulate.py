"""E0b simulation (pre-registered in reports/p0/identifiability_matrix.md §1).

Usage (from the repo root):
    python scripts/p0_e0b_simulate.py pilot [workers]          # engineering pilot only (no estimators)
    python scripts/p0_e0b_simulate.py main [workers] [parts]   # parts: comma list of A-K,A-G,R (default all)
    python scripts/p0_e0b_simulate.py v2 [workers] [parts]     # E0b v2 (D-140 b): body-frame summaries (F-22
                                                               # fix), fresh seeds, own folder; default A-K,A-G

Writes reports/p0/_work/e0b/<part>_<shape>.npz (summaries only, no raw simulator logs).
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from gt.analysis import e0b

N_MAIN = 6000  # 5,000 training + 1,000 held-out (the E0b-0 validated sizes)
N_PILOT = 40
WORK = Path("reports/p0/_work/e0b")
LEVELS = ("optimistic", "expected", "pessimistic")
SEED_BASE = {"A-K": 10_000_000, "A-G": 20_000_000, "R": 30_000_000, "pilot": 90_000_000}
WORK_V2 = Path("reports/p0/_work/e0b_v2")
SEED_BASE_V2 = {"A-K": 110_000_000, "A-G": 120_000_000, "R": 130_000_000}


def job(args):
    part, shape, seed, body_frame = args
    try:
        if part == "R":
            return e0b.simulate_relation(seed, LEVELS)
        cond = "G" if part.endswith("G") else "K"
        return e0b.simulate_single(shape, cond, seed, LEVELS, raw=part == "A-K", body_frame=body_frame)
    except Exception as exc:  # recorded and counted, never silently dropped (pre-registration §1.7)
        return {"error": f"{type(exc).__name__}: {exc}", "seed": seed}


def strata(parts):
    for part in parts:
        if part == "R":
            yield part, "mixed"
        else:
            for shape in e0b.SHAPES:
                yield part, shape


def pack(part, shape, results):
    ok = [r for r in results if "error" not in r]
    errors = [r for r in results if "error" in r]
    out: dict[str, np.ndarray] = {}
    if part == "R":
        out["T"] = np.array([[r["z"]["z_att"], r["z"]["z_pin"]] for r in ok])
        out["T_names"] = np.array(["z_att", "z_pin"])
        prims = e0b.REL_PRIMS
    else:
        names = [v.name for v in e0b.variables(shape, "G" if part.endswith("G") else "K")]
        out["T"] = np.array([[r["theta"][n] for n in names] for r in ok])
        out["T_names"] = np.array(names)
        prims = e0b.PRIMS
    for prim in prims:
        out[f"{prim}/aborted"] = np.array([r["prims"][prim]["aborted"] for r in ok])
        for lev in LEVELS:
            for s in e0b.SENSORS:
                out[f"{prim}/{lev}/{s}"] = np.array([r["prims"][prim]["levels"][lev][s] for r in ok], np.float32)
        if part == "A-K":
            for k in ("V", "F", "ctx"):
                out[f"{prim}/raw/{k}"] = np.array([r["prims"][prim]["raw"][k] for r in ok], np.float32)
    reasons = Counter(r["prims"][p]["reason"].split(":")[0][:30] for r in ok for p in prims if r["prims"][p]["aborted"])
    return out, errors, reasons


def main():
    mode = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    v2 = mode == "v2"
    parts = sys.argv[3].split(",") if len(sys.argv) > 3 else (["A-K", "A-G"] if v2 else ["A-K", "A-G", "R"])
    n = N_PILOT if mode == "pilot" else N_MAIN
    work = WORK_V2 if v2 else WORK
    work.mkdir(parents=True, exist_ok=True)
    summary = {}
    with Pool(workers) as pool:
        for part, shape in strata(parts):
            seeds = SEED_BASE_V2 if v2 else SEED_BASE
            base = seeds["pilot" if mode == "pilot" else part] + 1_000_000 * (
                e0b.SHAPES.index(shape) if shape in e0b.SHAPES else 3
            )
            t0 = time.perf_counter()
            results = pool.map(job, [(part, shape, base + i, v2) for i in range(n)], chunksize=4)
            wall = time.perf_counter() - t0
            out, errors, reasons = pack(part, shape, results)
            prims = e0b.REL_PRIMS if part == "R" else e0b.PRIMS
            abort = {p: float(out[f"{p}/aborted"].mean()) for p in prims}
            dims = {p: {s: int(out[f"{p}/expected/{s}"].shape[1]) for s in e0b.SENSORS} for p in prims}
            finite = all(np.all(np.isfinite(v)) for k, v in out.items() if v.dtype.kind == "f")
            summary[f"{part}/{shape}"] = {"n_ok": len(out["T"]), "errors": [e["error"] for e in errors][:5],
                                          "n_errors": len(errors), "abort_rate": abort, "abort_reasons": dict(reasons),
                                          "dims": dims, "all_finite": finite, "wall_s": wall}  # fmt: skip
            print(part, shape, json.dumps(summary[f"{part}/{shape}"]), flush=True)
            if mode in ("main", "v2"):
                np.savez_compressed(work / f"{part}_{shape}.npz", **out)
    (work / f"{mode}_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
