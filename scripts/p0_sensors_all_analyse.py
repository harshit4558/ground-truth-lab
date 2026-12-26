"""E0s stage 3 analysis (exploratory): which sensors and actions show which property.

OMP_NUM_THREADS=1 PYTHONPATH=src:scripts .venv/bin/python scripts/p0_sensors_all_analyse.py MODE WORKERS
"""

from __future__ import annotations

import json
import sys
from multiprocessing import Pool

import numpy as np
from p0_new_probes_analyse import NAMES, OWN, REF, SIG, matrix
from p0_new_probes_confirm import FORMULAS
from p0_sensors_analyse import load
from p0_sensors_simulate import WORK

from gt.analysis import e0b
from gt.analysis.estimators import bootstrap_ci
from gt.analysis.guess import StackedGuessTest
from gt.analysis.sentinels import ideal_c, sentinels_ok

NEW, ORIG = OWN + REF, e0b.PRIMS
# analysis -> (suite, original actions, new actions, extra channels). V camera, F force, T torque, C touch, A accel.
# The new actions' summaries mix camera, force and probe position, so they are used whole or not at all.
RUNS = {
    "all actions, typical": ("typical", ORIG, NEW, "VFT"),  # the reference for the paired differences
    "original only, camera": ("typical", ORIG, (), "V"),
    "original only, + force": ("typical", ORIG, (), "VF"),
    "original only, + torque": ("typical", ORIG, (), "VFT"),
    "original only, everything": ("mocap", ORIG, (), "VFTCA"),
    "original only, mocap": ("mocap", ORIG, (), "V"),
    "original only, mocap + touch": ("mocap", ORIG, (), "VC"),
    "new only, typical": ("typical", (), NEW, "T"),
    "poor camera": ("poor camera", ORIG, NEW, "VFT"),
    "good camera": ("good camera", ORIG, NEW, "VFT"),
    "mocap": ("mocap", ORIG, NEW, "VFT"),
    "+ touch": ("typical", ORIG, NEW, "VFTC"),
    "+ accel": ("typical", ORIG, NEW, "VFTA"),
    "no torque": ("typical", ORIG, NEW, "VF"),
    "no torque, mocap + accel": ("mocap", ORIG, NEW, "VFA"),
    "rough": ("rough", ORIG, NEW, "VFT"),
    "rough + mocap + accel": ("rough + mocap", ORIG, NEW, "VFTA"),
    "typical, everything": ("mocap", ORIG, NEW, "VFTCA"),
    "precise, everything": ("precise + mocap", ORIG, NEW, "VFTCA"),
}
REFERENCE = "all actions, typical"


def inputs(rows, shape, run, k):
    """Feature matrix and formula columns; missing values get the training median plus a flag column."""
    suite, orig, new, ch = RUNS[run]
    seen, ix = [r["seen"][suite] for r in rows], {}
    if new:
        Y, ix = matrix(seen, shape, new, "T" in ch, k)
    else:
        Y = np.array([r["ctx"] for r in seen])
    cols = []
    for p in orig:
        o = [r["orig"][p] for r in rows]
        cols += [[x[c][suite] for x in o] for c in "VFT" if c in ch]
        cols += [[x[n] for x in o] for c, n in (("C", "touch"), ("A", "acc")) if c in ch]
    if "A" in ch and new:
        cols.append([r["vib_acc"][suite] for r in rows])
    X = [np.array(c, float) for c in cols if len(c[0])]
    if X:
        X = np.hstack(X)
        miss = np.isnan(X)
        X = np.where(miss, np.nan_to_num(np.nanmedian(X[:k], 0)), X)
        Y = np.c_[Y, X, np.unique(miss[:, miss[:k].any(0)].astype(float), axis=1)]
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
    return {"shape": shape, "run": run, "n": n, "errors": errs, "columns": Y.shape[1],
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
        a = R[sh, REFERENCE]
        print(f"\n{sh}: n {a['n']}, errors {a['errors']}, failed", {p: round(v, 3) for p, v in a["abort"].items()})
        for run in RUNS:
            r = R[sh, run]
            print(f"  {run:29s}{'ok' if r['gate'] else 'NO'} {r['columns']:4d}",
                  "  ".join(f"{p.replace('log_', '')} {g[0]:.2f}[{g[1]:.2f}]" for p, g in r["g"].items()))  # fmt: skip
        print(f"  paired score change against '{REFERENCE}' (95% CI), where it excludes 0 and is at least 0.01:")
        for run in RUNS:
            d = {p: bootstrap_ci(a["se"][p] - R[sh, run]["se"][p], np.mean, seed=1) for p in a["g"]}
            d = {p: [round(float(x), 2) for x in c] for p, c in d.items() if c[1] * c[2] > 0 and abs(c[0]) >= 0.01}
            if d:
                print(f"    {run:29s}", d)
    keep = [{k: v for k, v in r.items() if k != "se"} for r in res]
    (WORK / f"analysis_{mode}.json").write_text(json.dumps(keep, indent=1))


if __name__ == "__main__":
    main()
