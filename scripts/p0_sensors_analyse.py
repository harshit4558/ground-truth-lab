"""E0s analysis (exploratory): what each sensor suite can show, and what each piece of free help was worth.

OMP_NUM_THREADS=1 PYTHONPATH=src:scripts .venv/bin/python scripts/p0_sensors_analyse.py MODE WORKERS
"""

from __future__ import annotations

import json
import sys
from multiprocessing import Pool

import numpy as np
from p0_new_probes_analyse import NAMES, OWN, REF, SIG, matrix
from p0_new_probes_confirm import FORMULAS
from p0_sensors_simulate import WORK, read_chunk

from gt.analysis import e0b, sensors
from gt.analysis.estimators import bootstrap_ci
from gt.analysis.guess import StackedGuessTest
from gt.analysis.sentinels import ideal_c, sentinels_ok

FULL = OWN + REF
# analysis -> (suite, actions, wrist torque used)
RUNS = {k: (k, FULL, True) for k in sensors.SUITES}
RUNS |= {"typical, no torque": ("typical", FULL, False), "typical, puck not used": ("typical", OWN, True)}


def load(mode, shape):
    chunks = [read_chunk(f) for f in sorted((WORK / mode).glob(f"{shape}_*.pkl"))]
    if len({c["stamp"] for c in chunks}) > 1:
        raise RuntimeError("chunks from different source versions")
    rows = [r for c in chunks for r in c["rows"]]
    return [r for r in rows if "error" not in r], sum("error" in r for r in rows)


def inputs(rows, shape, run, k):
    """Feature matrix and formula columns of one analysis. A known puck means its true mass and friction are used."""
    suite, probes, torque = RUNS[run]
    Y, ix = matrix([r["seen"][suite] for r in rows], shape, probes, torque, k)
    if sensors.SUITES[suite].knows_puck and "refhold" in probes:
        dm, dmu = np.array([r["puck"] for r in rows]).T
        for name, d in (("log g", -dm), ("log m", dm), ("log μT", -dmu), ("log μs", dmu)):
            Y[:, ix[name]] += d
        Y = np.c_[Y, dm, dmu]
    return Y, ix


def one(a):
    mode, shape, run = a
    rows, errs = load(mode, shape)
    vs = e0b.variables(shape, "G")
    names, n = [v.name for v in vs] + NAMES, len(rows)
    rng = np.random.default_rng(888 + e0b.SHAPES.index(shape))
    S = np.c_[rng.normal(size=(n, 2)), rng.uniform(-1, 1, (n, 2))]
    obs = np.c_[S[:, 0] + SIG * rng.normal(size=n), S[:, 3] + SIG * rng.normal(size=n)]
    T = np.c_[np.array([[r["theta"][v.name] for v in vs] for r in rows]), S]
    pv = np.r_[[v.prior_var for v in vs], 1, 1, 1 / 3, 1 / 3]
    lo, hi = np.r_[[v.lo for v in vs], -np.inf, -np.inf, -1, -1], np.r_[[v.hi for v in vs], np.inf, np.inf, 1, 1]
    k = int(0.8 * n)
    Y, ix = inputs(rows, shape, run, k)
    Y = np.c_[Y, obs]
    form = FORMULAS | ({"c_x": "roll cx", "c_y": "roll cy"} if shape == "cylinder" else {"c_ecc": "c ecc"})
    fm = {names.index(v): (lambda A, c=ix[f]: A[:, c]) for v, f in form.items() if f in ix and v in names}
    g = StackedGuessTest(pv, lo, hi, formulas=fm, seed=0, robust=True).fit(Y[:k], T[:k])
    r = g.score(Y[k:], T[k:], seed=0)
    ideal = ideal_c({s: S[k:, j] for j, s in enumerate(NAMES)}, obs[k:, 0], obs[k:, 1], SIG)
    se = (g._pred(Y[k:]) - T[k:]) ** 2 / pv
    return {"shape": shape, "run": run, "n": n, "errors": errs,
            "gate": sentinels_ok({s: r.c[names.index(s)][0] for s in NAMES}, ideal),
            "g": {v.name: [float(x) for x in r.c[j]] for j, v in enumerate(vs)},
            "se": {v.name: se[:, j] for j, v in enumerate(vs)},
            "abort": {p: float(np.mean([bool(q["abort"][p]) for q in rows])) for p in rows[0]["abort"]}}  # fmt: skip


def main():
    mode, workers = sys.argv[1], int(sys.argv[2])
    with Pool(workers) as p:
        res = p.map(one, [(mode, sh, r) for r in RUNS for sh in e0b.SHAPES], chunksize=1)
    R = {(r["shape"], r["run"]): r for r in res}
    for sh in e0b.SHAPES:
        a = R[sh, "known"]
        print(f"\n{sh}: n {a['n']}, errors {a['errors']}, failed", {p: round(v, 3) for p, v in a["abort"].items()})
        for run in RUNS:
            r = R[sh, run]
            print(f"  {run:23s}{'gate ok ' if r['gate'] else 'GATE NO '}",
                  "  ".join(f"{p.replace('log_', '')} {g[0]:.2f}[{g[1]:.2f}]" for p, g in r["g"].items()))  # fmt: skip
        print("  paired cost of losing each help (score lost, 95% CI), where above 0:")
        for run in list(sensors.SUITES)[1:]:
            d = {p: bootstrap_ci(R[sh, run]["se"][p] - a["se"][p], np.mean, seed=1) for p in a["g"]}
            print(f"    {run:10s}", {p: [round(float(x), 3) for x in c] for p, c in d.items() if c[1] > 0})
    keep = [{k: v for k, v in r.items() if k != "se"} for r in res]
    (WORK / f"analysis_{mode}.json").write_text(json.dumps(keep, indent=1))


if __name__ == "__main__":
    main()
