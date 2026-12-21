"""E0b-G2 development and investigation, reproducible (exploratory; guess_robustness_g2.md §1.1).

(a) E0b v2 data (development set): guess − sample-ideal c for the four sentinels, default and robust, all 60 configs.
(b) E0b v2 box lift F: s_null under input transforms (winsorising, rank-normal, asinh).
(c) E0b-G raw results on the old E0b-T sentinel draws, recounted against the sample-ideal c (already-seen data).
(d) Investigation: on the old T0 draws, the frozen E0b-T default s_null guess against its sample-ideal c.

Run:  PYTHONPATH=src:scripts .venv/bin/python scripts/p0_guess_robust_g2_dev.py 7
Writes reports/p0/guess_robustness_g2_dev.json.
"""

from __future__ import annotations

import json
import pickle
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import p0_e0b_analyse as A
import p0_e0b_timing_analyse as TA
import p0_e0b_v2_analyse as V
from scipy.special import ndtri

from gt.analysis import guess as G
from gt.analysis import sentinels as S

OUT = Path("reports/p0/guess_robustness_g2_dev.json")


class _QN:  # rank → normal scores fitted on the training rows
    def fit(self, Y):
        self.q = [np.sort(c) for c in Y.T]
        return self

    def __call__(self, Y):
        out = np.empty_like(Y, dtype=float)
        for j, q in enumerate(self.q):
            r = np.searchsorted(q, Y[:, j], side="left") + np.searchsorted(q, Y[:, j], side="right")
            out[:, j] = ndtri(np.clip(r / (2 * len(q)), 0.5 / len(q), 1 - 0.5 / len(q)))
        return out


class _Win:
    def __init__(self, p):
        self.p = p

    def fit(self, Y):
        self.lo, self.hi = np.quantile(Y, [self.p, 1 - self.p], axis=0)
        return self

    def __call__(self, Y):
        return np.clip(Y, self.lo, self.hi)


class _Asinh:
    def fit(self, Y):
        self.m = np.median(Y, 0)
        self.s = np.quantile(Y, 0.75, 0) - np.quantile(Y, 0.25, 0) + 1e-12
        return self

    def __call__(self, Y):
        return np.arcsinh((Y - self.m) / self.s)


TRANSFORMS = {"win005": lambda: _Win(0.005), "win001": lambda: _Win(0.001), "qn": _QN, "asinh": _Asinh}


def _guess(c, variant):
    Y, T, vars_, fm = V.data_for(c)
    n = len(T) - V.N_TEST
    lo, hi = V._bounds(vars_)
    pv = np.array([v.prior_var for v in vars_])
    seed = zlib.crc32(("v2|" + A.key(c) + "GUESS").encode()) % (2**31)
    gt = G.GuessTest(pv, lo, hi, formulas=fm, seed=seed, robust=(variant == "robust"))
    if variant in TRANSFORMS:
        mk = TRANSFORMS[variant]

        def _make(name, gt=gt):
            base = G._Ridge2 if name == "ridge2" else G._MLPReg

            class W(base):
                def fit(self, Y, T):
                    self._tf = mk().fit(Y)
                    return super().fit(self._tf(Y), T)

                def predict(self, Y):
                    return super().predict(self._tf(Y))

            return W() if name == "ridge2" else W(seed=gt.seed, categorical=gt.cat)

        gt._make = _make
    g = gt.fit(Y[:n], T[:n]).score(Y[n:], T[n:], seed=seed)
    names = [v.name for v in vars_]
    ideal = S.ideal_c({s: T[n:, names.index(s)] for s in S.SENTINELS}, Y[n:, -2], Y[n:, -1], V.S_SIGMA)
    return {"key": A.key(c), "variant": variant, "ideal": ideal,
            "sent": {s: g.c[names.index(s)][0] for s in S.SENTINELS}}  # fmt: skip


def _job(args):
    return _guess(*args)


def _summ(x):
    x = np.asarray(x)
    return {"mean": float(x.mean()), "sd": float(x.std()), "min": float(x.min()), "max": float(x.max())}


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    cfgs = TA.configs()
    lift = [c for c in cfgs if A.key(c).startswith("A|K|box|lift|F")]
    with Pool(workers) as pool:
        dev = pool.map(_job, [(c, v) for v in ("default", "robust") for c in cfgs], chunksize=1)
        tr = pool.map(_job, [(c, v) for v in ("default", "robust", *TRANSFORMS) for c in lift], chunksize=1)
    a = {v: {s: _summ([r["sent"][s] - r["ideal"][s] for r in dev if r["variant"] == v]) for s in S.SENTINELS}
         for v in ("default", "robust")}  # fmt: skip
    b = {r["variant"]: r["sent"]["s_null"] for r in tr}
    # (c) old E0b-T draws (E0b-G raw), against the sample-ideal c
    TA._patch("T0", TA.CFG)
    ideal = {}
    for c in cfgs:
        Y, T, vars_, _ = V.data_for(c)
        names, n = [v.name for v in vars_], len(T) - TA.CFG["n_test"]
        ideal[A.key(c)] = S.ideal_c({s: T[n:, names.index(s)] for s in S.SENTINELS}, Y[n:, -2], Y[n:, -1], V.S_SIGMA)
    raw = pickle.loads(Path("reports/p0/_work/guess_robust/raw.pkl").read_bytes())["E"]
    rc = {}
    for m in ("default", "robust"):
        gaps = [(r["cond"], r["robust"]["key"],
                 S.worst_gap({s: r[m]["vars"][s]["g"][0] for s in S.SENTINELS}, ideal[r["robust"]["key"]]))
                for r in raw]  # fmt: skip
        cat = [g for g in gaps if g[2] < -0.10]
        gate = [
            g
            for g, r in zip(gaps, raw, strict=True)  # the frozen gate, both tolerances
            if not S.sentinels_ok({s: r[m]["vars"][s]["g"][0] for s in S.SENTINELS}, ideal[r["robust"]["key"]])
        ]
        rc[m] = {"catastrophic_fits": len(cat), "catastrophic_configs": sorted({g[1] for g in cat}),
                 "gate_fail_fits": len(gate), "gate_fail_configs": sorted({g[1] for g in gate}),
                 "healthy_worst_gap": _summ([g[2] for g in gaps if g[2] >= -0.10]),
                 "worst": sorted(gaps, key=lambda g: g[2])[:10]}  # fmt: skip
    fz = json.loads(Path("reports/p0/timing_check_results.json").read_text())
    g0 = {x["key"]: x["vars"]["s_null"]["g"][0] for x in fz["fits"] if x["method"] == "GUESS" and x["cond"] == "T0"}
    iv = np.array([ideal[k]["s_null"] for k in g0])
    gv = np.array([g0[k] for k in g0])
    ex = {k: {"ideal": ideal[k]["s_null"], "guess_T0": g0[k]} for k in
          ("A|K|box|lift|F|expected|primary|", "P|K|box|strike+drop|F|expected|primary|")}  # fmt: skip
    t1 = {r["cond"]: r for r in raw if r["robust"]["key"] == "P|K|box|strike+drop|F|expected|primary|"}["T1"]
    g3b = {m: t1[m]["vars"]["s_null"]["g"][0] - ideal["P|K|box|strike+drop|F|expected|primary|"]["s_null"]
           for m in ("default", "robust")}  # fmt: skip
    d = {"s_null_ideal_min": float(iv.min()), "s_null_ideal_max": float(iv.max()),
         "corr_guess_ideal": float(np.corrcoef(iv, gv)[0, 1]), "mean_guess_minus_ideal": float((gv - iv).mean()),
         "examples": ex, "g3b_fit_T1_s_null_gap": g3b}  # fmt: skip
    OUT.write_text(json.dumps({"dev_E0b_v2_gap": a, "transforms_box_lift_F_s_null": b, "old_draw_recount": rc,
                               "investigation": d}, indent=1, default=float))  # fmt: skip
    print("investigation", json.dumps(d, default=float))
    print(
        json.dumps(
            {
                "dev": a,
                "transforms": b,
                "recount": {m: {k: v for k, v in x.items() if k != "worst"} for m, x in rc.items()},
            },
            indent=1,
            default=float,
        )
    )


if __name__ == "__main__":
    main()
