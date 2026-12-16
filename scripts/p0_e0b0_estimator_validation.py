"""E0b-0 estimator validation (pre-registered in reports/p0/estimator_validation.md §1).

Usage: python scripts/p0_e0b0_estimator_validation.py [round_label] [workers]
Writes reports/p0/estimator_validation_<round>.json and .md.
"""

from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from gt.analysis import estimators as E
from gt.analysis.validation_problems import all_problems

R = 10
M_TRAIN, M_TEST = 5000, 1000
OUT = Path("reports/p0")


ROUND = {
    "round1": dict(seed_offset=0, abc=dict(k=200, dof_correction=False), margin=0.0),
    "round2": dict(seed_offset=1_000_000, abc=dict(k="cv", dof_correction=True), margin=E.BIAS_MARGIN),
}
CFG = ROUND["round1"]


def make(estimator: str, categorical: bool, seed: int):
    if estimator == "MDN":
        return E.MDN(seed=seed, categorical=categorical)
    return E.ABCReg(categorical=categorical, seed=seed, **CFG["abc"])


def run_one(args):
    prob_idx, estimator, rep, label = args
    global CFG
    CFG = ROUND[label]
    prob = all_problems()[prob_idx]
    rep_seed = rep + CFG["seed_offset"]
    rng = np.random.default_rng(10_000 * prob_idx + rep_seed)
    T, Y = prob.simulate(M_TRAIN + M_TEST, rng)
    Ttr, Ytr, Tte, Yte = T[:M_TRAIN], Y[:M_TRAIN], T[M_TRAIN:], Y[M_TRAIN:]
    t0 = time.perf_counter()
    est = make(estimator, prob.categorical, seed=rep_seed).fit(Ytr, Ttr)
    post = est.posterior(Yte, Tte, seed=rep_seed)
    m = CFG["margin"]
    res = {"problem": prob.name, "estimator": estimator, "rep": rep, "vars": []}
    if prob.categorical:
        c = E.widen(E.contraction_categorical(post, prob.prior_p, seed=rep), m)
        cal = E.calibration_categorical(post, Tte)
        ok = cal["ece"] <= 0.05
        mi = E.mi_categorical_plugin(post, Tte, prob.prior_p)
        res["vars"].append({"c": c, "calibration": cal, "calibrated": ok, "mi": mi,
                            "verdict": E.verdict(c, ok, None, 0, None)})  # fmt: skip
    else:
        cs = [E.widen(c, m) for c in E.contraction(post, prob.prior_var, seed=rep)]
        cal = E.sbc(post, Tte)
        joint = E.widen(E.best_combination(post, np.sqrt(prob.prior_var), seed=rep), m) if len(cs) > 1 else None
        corr = E.mean_posterior_corr(post) if len(cs) > 1 else None
        if estimator == "MDN":
            mi = E.mi_lower_bound(post, prob.prior_entropy).tolist()
        else:
            mi = [E.mi_ksg(Tte[:, j], Yte) for j in range(len(cs))]
        for j, c in enumerate(cs):
            ok = cal[j]["chi2_p"] >= 0.01 and 0.86 <= cal[j]["coverage90"] <= 0.94
            res["vars"].append({
                "c": c, "calibration": {k: v for k, v in cal[j].items() if k != "rank_counts"},
                "rank_counts": cal[j]["rank_counts"], "calibrated": ok, "mi": mi[j],
                "verdict": E.verdict(c, ok, joint, j, None if corr is None else corr[j]),
            })  # fmt: skip
        if joint is not None:
            res["joint"] = {"c": joint[:3], "direction": joint[3].tolist()}
    res["seconds"] = time.perf_counter() - t0
    if estimator == "ABC-reg":
        res["k_chosen"] = est.k_chosen
    return res


def evaluate(results):
    rows, overall = [], {}
    for prob in all_problems():
        for est in ("MDN", "ABC-reg"):
            reps = [r for r in results if r["problem"] == prob.name and r["estimator"] == est]
            for j, name in enumerate(prob.var_names):
                vs = [r["vars"][j] for r in reps]
                ct = float(prob.truth["c"][j])
                v1 = sum(v["verdict"] == prob.truth["verdict"][j] for v in vs)
                v2 = sum(v["calibrated"] for v in vs)
                v3 = sum(v["c"][1] <= ct <= v["c"][2] for v in vs)
                mean_c = float(np.mean([v["c"][0] for v in vs]))
                v4 = abs(mean_c - ct) <= 0.05
                passed = v1 >= 9 and v2 >= 8 and v3 >= 8 and v4
                overall.setdefault(est, []).append(passed)
                mi_t = prob.truth["mi"]
                verdicts = {}
                for v in vs:
                    verdicts[v["verdict"]] = verdicts.get(v["verdict"], 0) + 1
                rows.append({
                    "problem": prob.name, "var": name, "estimator": est, "c_true": ct, "c_mean": mean_c,
                    "c_sd": float(np.std([v["c"][0] for v in vs])), "V1": v1, "V2": v2, "V3": v3, "V4": v4,
                    "pass": passed, "verdicts": verdicts, "known": prob.truth["verdict"][j],
                    "mi_true": None if mi_t is None else float(mi_t[j]),
                    "mi_mean": float(np.mean([v["mi"] for v in vs])),
                    "cal_detail": [v["calibration"] for v in vs],
                })  # fmt: skip
    return rows, {k: all(v) for k, v in overall.items()}


def write_md(rows, overall, label, meta, results):
    L = [f"### Round `{label}` ({meta['date']}, wall clock {meta['wall_s'] / 60:.1f} min, R = {R}, "
         f"M = {M_TRAIN} + {M_TEST})", ""]  # fmt: skip
    L += ["| Problem | Variable | Estimator | c true | c mean ± sd | V1 verdict ok /10 | V2 calibrated /10 "
          "| V3 CI covers /10 | V4 bias ≤ .05 | Verdicts seen | MI true / est | Pass |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        mit = "–" if r["mi_true"] is None else f"{r['mi_true']:.2f}"
        vs = ", ".join(f"{k} ×{v}" for k, v in sorted(r["verdicts"].items(), key=lambda kv: -kv[1]))
        L.append(
            f"| {r['problem']} | {r['var']} | {r['estimator']} | {r['c_true']:.3f} "
            f"| {r['c_mean']:.3f} ± {r['c_sd']:.3f}"
            f" | {r['V1']} | {r['V2']} | {r['V3']} | {'yes' if r['V4'] else 'NO'} | {vs} | {mit} / {r['mi_mean']:.2f}"
            f" | {'PASS' if r['pass'] else 'FAIL'} |"
        )
    L += ["", "**Overall (S1):** " + "; ".join(f"{k}: {'PASS' if v else 'FAIL'}" for k, v in overall.items()), ""]
    joints = [r for r in results if "joint" in r]
    if joints:
        L += ["Best-combination contraction (mean over replicates):", ""]
        for prob in sorted({r["problem"] for r in joints}):
            for est in ("MDN", "ABC-reg"):
                js = [r["joint"] for r in joints if r["problem"] == prob and r["estimator"] == est]
                d = np.mean([np.abs(j["direction"]) for j in js], 0)
                L.append(f"- {prob} {est}: c = {np.mean([j['c'][0] for j in js]):.3f}, "
                         f"|direction| ≈ {np.round(d, 2).tolist()}")  # fmt: skip
        L.append("")
    (OUT / f"estimator_validation_{label}.md").write_text("\n".join(L) + "\n")


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "round1"
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    jobs = [
        (pi, est, rep, label) for pi in range(len(all_problems())) for est in ("MDN", "ABC-reg") for rep in range(R)
    ]
    t0 = time.perf_counter()
    with Pool(workers) as pool:
        results = pool.map(run_one, jobs, chunksize=1)
    rows, overall = evaluate(results)
    meta = {"date": time.strftime("%Y-%m-%d %H:%M"), "wall_s": time.perf_counter() - t0}
    (OUT / f"estimator_validation_{label}.json").write_text(
        json.dumps({"meta": meta, "overall": overall, "rows": rows, "results": results}, indent=1, default=float)
    )
    write_md(rows, overall, label, meta, results)
    print((OUT / f"estimator_validation_{label}.md").read_text())


if __name__ == "__main__":
    main()
