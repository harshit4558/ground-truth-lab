"""E0b-0 round 3: DEVELOPMENT runs (not validation).

Picks round-3 estimator options on dev problems that are separate from the round-3 validation problems
(different constants, different seeds). Only calibration (SBC) and contraction are looked at. Nothing here
is a pass criterion. Results go to reports/p0/_work/e0b0_r3_dev.json and are summarised in
estimator_validation.md §4.2.

Run from the repo root:
    PYTHONPATH=src .venv/bin/python scripts/p0_e0b0_r3_dev.py [workers] [out.json] [batch2|batch3|batch4]
"""

from __future__ import annotations

import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from gt.analysis import estimators as E

OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "reports/p0/_work/e0b0_r3_dev.json")
M, N_TEST = 5000, 1000
N_REP = 5
DEV_SEED = 70_000_000  # disjoint from every validation seed


def dev_e0b_like(n: int, rng: np.random.Generator):
    """12 θ: mass-like (heteroscedastic), product μ·μ_T, partial, nonlinear, 5 uninformed, 2 Gaussian.

    28-D y: 5 informative features plus 23 pure-noise features. Returns (Y, T, lo, hi, names).
    """
    lo = np.array([math.log(0.05), math.log(0.1), math.log(0.8), 0.6, -0.4] + [0.0] * 5 + [-np.inf] * 2)
    hi = np.array([math.log(1.5), math.log(0.8), math.log(1.2), 1.0, 0.4] + [1.0] * 5 + [np.inf] * 2)
    T = np.empty((n, 12))
    T[:, :10] = rng.uniform(lo[:10], hi[:10], (n, 10))
    T[:, 10:] = rng.normal(size=(n, 2))
    g = 9.81
    y = [
        np.exp(T[:, 0]) * g + rng.normal(0, 0.2, n),  # weight force: log-mass error shrinks as mass grows
        np.exp(T[:, 0] + T[:, 1] + T[:, 2]) * g + rng.normal(0, 0.2, n),  # friction force (product)
        T[:, 3] + rng.normal(0, 0.12, n),  # partial
        np.tanh(5 * T[:, 4]) + rng.normal(0, 0.1, n),  # nonlinear
        T[:, 10] + rng.normal(0, 0.3, n),  # Gaussian, observed
    ]
    Y = np.c_[np.array(y).T, rng.normal(size=(n, 23))]
    names = ["mass", "mu", "muT", "partial", "nonlin"] + [f"unif{i}" for i in range(5)] + ["gauss_obs", "gauss_null"]
    return Y, T, lo, hi, names


def dev_small(n: int, rng: np.random.Generator):
    """E0b-0-sized: 3 uniform θ (strong linear, uninformed, partial), 9-D y."""
    lo, hi = np.array([-1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0])
    T = rng.uniform(lo, hi, (n, 3))
    Y = np.c_[T[:, 0] + rng.normal(0, 0.1, n), T[:, 2] + rng.normal(0, 0.5, n), rng.normal(size=(n, 7))]
    return Y, T, lo, hi, ["strong", "unif", "partial"]


PROBLEMS = {"e0b_like": dev_e0b_like, "small": dev_small}


def _mdn_wd(wd: float):
    def make(s, lo, hi):
        return E.Bounded(E.MDN(seed=s, weight_decay=wd, patience=25 if wd == 0 else 50, max_epochs=600), lo, hi)

    return make


BATCHES = {
    # batch 1 also ran ABC+probit and ABC+heteroscedastic variants; the heteroscedastic code was removed
    # after batch 1 (it inflated uninformed contraction), so batch 1 is not reproducible from this file.
    "batch2": {
        "MDN": lambda s, lo, hi: E.MDN(seed=s),
        "MDN+probit": lambda s, lo, hi: E.Bounded(E.MDN(seed=s), lo, hi),
        "MDN+probit lr1e-3": lambda s, lo, hi: E.Bounded(E.MDN(seed=s, lr=1e-3, patience=50), lo, hi),
        "MDN+probit ens5": lambda s, lo, hi: E.Bounded(E.Ensemble(lambda q: E.MDN(seed=q), 5, s), lo, hi),
        "ABC": lambda s, lo, hi: E.ABCReg(seed=s),
        "ABC+probit+proj": lambda s, lo, hi: E.Bounded(E.ABCReg(seed=s, projection="quad"), lo, hi),
        "ABC+probit+projraw": lambda s, lo, hi: E.Bounded(E.ABCReg(seed=s, projection="quad_raw"), lo, hi),
    },
    "batch3": {f"MDN+probit wd{wd:g}": _mdn_wd(wd) for wd in (0.0, 1e-3, 1e-2, 3e-2)},  # AdamW, ≤ 600 epochs
    "batch4": {  # after the pre-freeze review: projection fitted on a 20% pilot split, centred squares
        "ABC+probit+projraw(pilot)": lambda s, lo, hi: E.Bounded(E.ABCReg(seed=s, projection="quad_raw"), lo, hi),
    },
}
VARIANTS = {k: v for b in BATCHES.values() for k, v in b.items()}


def run(args):
    prob, var, rep = args
    rng = np.random.default_rng(DEV_SEED + 1000 * rep + 17 * list(PROBLEMS).index(prob))
    Y, T, lo, hi, names = PROBLEMS[prob](M + N_TEST, rng)
    seed = DEV_SEED + rep
    t0 = time.perf_counter()
    est = VARIANTS[var](seed, lo, hi).fit(Y[:M], T[:M])
    post = est.posterior(Y[M:], T[M:], seed=seed)
    pv = np.where(np.isfinite(lo), (hi - lo) ** 2 / 12, 1.0)
    c = 1 - np.diagonal(post.cov, axis1=1, axis2=2).mean(0) / pv
    cal = E.sbc(post, T[M:])
    return {
        "problem": prob,
        "variant": var,
        "rep": rep,
        "k": getattr(est, "k_chosen", None),
        "seconds": time.perf_counter() - t0,
        "vars": {
            n: {"c": float(c[j]), "p": cal[j]["chi2_p"], "cov90": cal[j]["coverage90"]} for j, n in enumerate(names)
        },
    }


def main(workers: int, batch: str):
    variants = BATCHES[batch]
    jobs = [(p, v, r) for p in PROBLEMS for v in variants for r in range(N_REP)]
    with Pool(workers) as pool:
        res = pool.map(run, jobs, chunksize=1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    for p in PROBLEMS:
        print(f"\n== {p}  (cal = SBC p >= .01 and cov90 in [.86,.94]; reps calibrated / N_REP, mean c)")
        names = list(res[[r["problem"] for r in res].index(p)]["vars"])
        print(f"{'variant':27s} " + " ".join(f"{n[:9]:>11s}" for n in names))
        for v in variants:
            rs = [r for r in res if r["problem"] == p and r["variant"] == v]
            cells = []
            for n in names:
                ok = sum(r["vars"][n]["p"] >= 0.01 and 0.86 <= r["vars"][n]["cov90"] <= 0.94 for r in rs)
                cells.append(f"{ok}/{N_REP} {np.mean([r['vars'][n]['c'] for r in rs]):+.2f}")
            print(f"{v:27s} " + " ".join(f"{x:>11s}" for x in cells))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 7, sys.argv[3] if len(sys.argv) > 3 else "batch2")
