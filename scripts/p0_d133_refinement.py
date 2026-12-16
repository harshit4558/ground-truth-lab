"""D-133 single refinement round + fallback (Option 1) calibration.

Refinement (pre-registered: one round, best passing candidate): C6 at damping 0.45.
Fallback calibration (not a new candidate): baseline B0 at damping 0.6 / 0.7 / 0.8,
to find the lowest damping at which the baseline itself passes the criteria.
Pass criteria identical to scripts/p0_d133_investigation.py.
"""

import json
import math
from multiprocessing import Pool
from pathlib import Path

import p0_d133_investigation as D

CELLS = [("C6", 0.45), ("B0", 0.6), ("B0", 0.7), ("B0", 0.8)]

if __name__ == "__main__":
    base = json.loads(Path("reports/p0/d133_results.json").read_text())
    bf = next(c["friction_err"] for c in base["cells"] if c["candidate"] == "B0" and c["damping"] == 0.5)
    with Pool(4) as pool:
        res = pool.map(D.run_cell, CELLS)
    rows = []
    for r in res:
        rest_ok = r["rest"]["p99_mm"] <= 1.0 and r["rest"]["max_mm"] <= 6.0
        fric_ok = all(abs(e) <= max(0.05, abs(bf[k])) + 0.02 for k, e in r["friction_err"].items() if not math.isnan(e))
        r["all_pass"] = rest_ok and fric_ok and r["energy_ok"] and r["replay"]["bitwise"]
        worst = max(r["friction_err"].items(), key=lambda kv: abs(kv[1]))
        rs = r["restitution"]
        rows.append(
            f"| {r['candidate']} | {r['damping']} | {r['rest']['p99_mm']:.2f} / {r['rest']['max_mm']:.1f} | "
            f"{worst[1] * 100:+.1f}% ({worst[0]}) | {rs['sphere_tc0.01']:.2f} / {rs['sphere_tc0.02']:.2f} / "
            f"{rs['sphere_tc0.05']:.2f} | {'ok' if r['energy_ok'] else 'FAIL'} | "
            f"{'bitwise' if r['replay']['bitwise'] else 'FAIL'} | {'PASS' if r['all_pass'] else 'fail'} |"
        )
    Path("reports/p0/d133_refinement.json").write_text(json.dumps({"cells": res}, indent=1))
    print("\n".join(rows))
