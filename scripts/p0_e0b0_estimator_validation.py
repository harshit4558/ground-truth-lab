"""E0b-0 estimator validation (pre-registered in reports/p0/estimator_validation.md §1; round 3 in §4).

Usage: python scripts/p0_e0b0_estimator_validation.py [round_label] [workers]
Writes reports/p0/estimator_validation_<round>.json and .md.

Round 3 (D-140): continuous estimators run in probit coordinates for bounded priors (``E.Bounded``);
ABC-reg uses the fitted quadratic projection in θ units (``projection='quad_raw'``). Problems P1–P9.
The joint-only rule is the E0b cluster rule (S_j = {j} ∪ {k : |corr| > 0.8}). The D-139 combined
verdict is reported as a secondary result.
"""

from __future__ import annotations

import functools
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from gt.analysis import estimators as E
from gt.analysis import guess as G
from gt.analysis.validation_problems import all_problems, round3_problems

R = 10
M_TRAIN, M_TEST = 5000, 1000
OUT = Path("reports/p0")


ROUND = {
    "round1": dict(seed_offset=0, abc=dict(k=200, dof_correction=False), margin=0.0),
    "round2": dict(seed_offset=1_000_000, abc=dict(k="cv", dof_correction=True), margin=E.BIAS_MARGIN),
    "round3": dict(
        seed_offset=2_000_000,
        abc=dict(k="cv", dof_correction=True, projection="quad_raw"),
        margin=E.BIAS_MARGIN,
        bounded=True,
        cluster=True,
    ),  # fmt: skip
}
CFG = ROUND["round1"]


@functools.cache
def problems(label: str):
    """Problem list for a round, built once per process (exact truths are costly to compute)."""
    return round3_problems() if label == "round3" else all_problems()


def make(estimator: str, prob, seed: int):
    cat = prob.categorical
    if estimator == "MDN":
        est = E.MDN(seed=seed, categorical=cat)
    else:
        abc = dict(CFG["abc"])
        if cat:
            abc.pop("projection", None)  # categorical estimators unchanged in round 3
        est = E.ABCReg(categorical=cat, seed=seed, **abc)
    if CFG.get("bounded") and not cat:
        est = E.Bounded(est, *prob.bounds)
    return est


def joint_for(post, prob, j, corr, m):
    """Joint-only evidence for variable j: the plain best combination (rounds 1–2) or the E0b cluster rule."""
    D = len(prob.var_names)
    if D < 2:
        return None
    if not CFG.get("cluster"):
        return E.widen(E.best_combination(post, np.sqrt(prob.prior_var), seed=0), m)
    S = [j] + [k for k in range(D) if k != j and abs(corr[j, k]) > 0.8]
    if len(S) < 2:
        return None
    sub = E.Posterior(post.mean[:, S], post.cov[:, S][:, :, S], post.samples[:, :, S])
    jc = E.widen(E.best_combination(sub, np.sqrt(prob.prior_var[S]), seed=j), m)
    full = np.zeros(D)
    full[S] = jc[3]
    return (*jc[:3], full)


def run_one(args):
    prob_idx, estimator, rep, label = args
    global CFG
    CFG = ROUND[label]
    prob = problems(label)[prob_idx]
    rep_seed = rep + CFG["seed_offset"]
    rng = np.random.default_rng(10_000 * prob_idx + rep_seed)
    T, Y = prob.simulate(M_TRAIN + M_TEST, rng)
    Ttr, Ytr, Tte, Yte = T[:M_TRAIN], Y[:M_TRAIN], T[M_TRAIN:], Y[M_TRAIN:]
    t0 = time.perf_counter()
    if estimator == "GUESS":  # D-142: the guessing test, on the same data as the judges
        return run_guess(prob, Ytr, Ttr, Yte, Tte, rep, rep_seed, t0)
    est = make(estimator, prob, seed=rep_seed).fit(Ytr, Ttr)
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
        corr = E.mean_posterior_corr(post) if len(cs) > 1 else None
        if CFG.get("cluster"):
            joints = [joint_for(post, prob, j, corr, m) for j in range(len(cs))]
            joint = None
        else:
            joint = E.widen(E.best_combination(post, np.sqrt(prob.prior_var), seed=rep), m) if len(cs) > 1 else None
            joints = [joint] * len(cs)
        if estimator == "MDN":
            mi = E.mi_lower_bound(post, prob.prior_entropy).tolist()
        else:
            mi = [E.mi_ksg(Tte[:, j], Yte) for j in range(len(cs))]
        for j, c in enumerate(cs):
            ok = cal[j]["chi2_p"] >= 0.01 and 0.86 <= cal[j]["coverage90"] <= 0.94
            res["vars"].append({
                "c": c, "calibration": {k: v for k, v in cal[j].items() if k != "rank_counts"},
                "rank_counts": cal[j]["rank_counts"], "calibrated": ok, "mi": mi[j],
                "verdict": E.verdict(c, ok, joints[j], j, None if corr is None else corr[j]),
                "joint": None if joints[j] is None else {"c": joints[j][:3], "direction": joints[j][3].tolist()},
            })  # fmt: skip
        if joint is not None:
            res["joint"] = {"c": joint[:3], "direction": joint[3].tolist()}
    res["seconds"] = time.perf_counter() - t0
    if estimator == "ABC-reg":
        res["k_chosen"] = est.k_chosen
    return res


def evaluate(results, label="round1"):
    rows, overall = [], {}
    for prob in problems(label):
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
                if not is_stress(prob, j):  # the near-threshold stress cell is reported, not part of strict S1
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


def is_stress(prob, j) -> bool:
    return prob.name == "P8" and prob.var_names[j].startswith("r (stress")


def is_null(prob, j) -> bool:
    """Null = true contraction ≤ 0.1 (structurally absent, or swamped like a narrow product partner)."""
    return float(np.atleast_1d(prob.truth["c"])[j]) <= 0.1


def clopper_pearson_upper(k: int, n: int, alpha=0.05) -> float:
    from scipy.stats import beta

    return 1.0 if k >= n else float(beta.ppf(1 - alpha, k + 1, n - k))


def combined_summary(combined) -> dict:
    """C1 (no wrong definite verdict, all cells) and C2 (a: ≥ 60% definite on non-null non-stress cells; b: ≥ 60% on
    null cells; c: every non-null non-stress cell definite in ≥ 5/10 replicates)."""
    out = {}
    for lab, sel in (("all", lambda c: True), ("non-null", lambda c: not c["null"]),
                     ("non-null excl. stress", lambda c: not c["null"] and not c["stress"])):  # fmt: skip
        cs = [c for c in combined if sel(c)]
        n = len(cs) * R
        d = sum(c["definite"] for c in cs)
        w = sum(c["wrong_definite"] for c in cs)
        out[lab] = {"n": n, "definite": d, "wrong": w, "wrong_rate_upper95": clopper_pearson_upper(w, n)}
    out["C1_pass"] = out["all"]["wrong"] == 0
    out["replicates_with_wrong"] = len({r for c in combined for r in c["wrong_reps"]})
    nn = out["non-null excl. stress"]
    nulls = [c for c in combined if c["null"]]
    out["null"] = {"n": len(nulls) * R, "definite": sum(c["definite"] for c in nulls)}
    out["below_floor"] = [f"{c['problem']} {c['var']}" for c in combined
                          if not c["null"] and not c["stress"] and c["definite"] < 5]  # fmt: skip
    out["C2a"] = nn["definite"] >= 0.6 * nn["n"]
    out["C2b"] = out["null"]["definite"] >= 0.6 * out["null"]["n"]
    out["C2c"] = not out["below_floor"]
    out["C2_pass"] = out["C2a"] and out["C2b"] and out["C2c"]
    return out


def run_guess(prob, Ytr, Ttr, Yte, Tte, rep, rep_seed, t0):
    if prob.categorical:
        gt = G.GuessTest(categorical=True, prior_p=prob.prior_p, seed=rep_seed).fit(Ytr, Ttr)
    else:
        lo, hi = prob.bounds
        fm = prob.formulas() if hasattr(prob, "formulas") else None
        gt = G.GuessTest(prob.prior_var, lo, hi, formulas=fm, seed=rep_seed).fit(Ytr, Ttr)
    g = gt.score(Yte, Tte, seed=rep)
    vars_ = []
    for j in range(len(prob.var_names)):
        vars_.append({
            "c": g.c[j], "chosen": g.chosen[j] if not prob.categorical else g.chosen[0],
            "formula": g.formula.get(j), "pair": g.pairs[j] if g.pairs else None,
        })  # fmt: skip
    return {"problem": prob.name, "estimator": "GUESS", "rep": rep, "vars": vars_, "seconds": time.perf_counter() - t0}


def guess_eval(results, label):
    """H1 validity and tightness of the guessing test, and the D-142 hybrid verdicts per variable-replicate."""
    rows, hybrid = [], []
    for prob in problems(label):
        for j, name in enumerate(prob.var_names):
            ct = float(np.atleast_1d(prob.truth["c"])[j])
            gs, n_def, wrong_reps, verdicts = [], 0, [], {}
            for rep in range(R):
                by = {r["estimator"]: r for r in results if r["problem"] == prob.name and r["rep"] == rep}
                g = by["GUESS"]["vars"][j]
                gs.append(g)
                judges = [{"calibrated": by[e]["vars"][j]["calibrated"], "c": by[e]["vars"][j]["c"],
                           "joint": (by[e]["vars"][j].get("joint") or {}).get("c")}
                          for e in ("MDN", "ABC-reg")]  # fmt: skip
                v, _ = G.hybrid_verdict(g["c"], g["pair"], judges)
                verdicts[v] = verdicts.get(v, 0) + 1
                if v != E.INCONCL:
                    n_def += 1
                    if v != prob.truth["verdict"][j]:
                        wrong_reps.append(rep)
            est = [g["c"][0] for g in gs]
            lo_ok = sum(g["c"][1] <= ct + 0.01 for g in gs)
            fml = [g["formula"][0] for g in gs if g["formula"] is not None]
            rows.append({
                "problem": prob.name, "var": name, "c_true": ct, "g_mean": float(np.mean(est)),
                "g_sd": float(np.std(est)), "lo_le_true": lo_ok,
                "H1": bool(np.mean(est) <= ct + 0.01 + 3 * np.std(est, ddof=1) / np.sqrt(len(est))),
                "formula_mean": float(np.mean(fml)) if fml else None,
                "formula_H1": (float(np.mean(fml)) <= ct + 0.02) if fml else None,
                "chosen": sorted({g["chosen"] for g in gs}), "verdicts": verdicts, "known": prob.truth["verdict"][j],
            })  # fmt: skip
            hybrid.append({
                "problem": prob.name, "var": name, "definite": n_def, "wrong_definite": len(wrong_reps),
                "null": is_null(prob, j), "stress": is_stress(prob, j), "wrong_reps": wrong_reps,
            })  # fmt: skip
    return rows, hybrid


def combined_rule(results, label):
    """D-139 per-cell rule on each replicate: definite iff both estimators are calibrated and agree."""
    out = []
    for prob in problems(label):
        for j, name in enumerate(prob.var_names):
            n_def = n_wrong = 0
            wrong_reps = []
            for rep in range(R):
                vs = [
                    r["vars"][j] for r in results
                    if r["problem"] == prob.name and r["rep"] == rep and r["estimator"] in ("MDN", "ABC-reg")
                ]  # fmt: skip
                if len(vs) == 2 and all(v["calibrated"] for v in vs) and vs[0]["verdict"] == vs[1]["verdict"]:
                    if vs[0]["verdict"] != E.INCONCL:
                        n_def += 1
                        if vs[0]["verdict"] != prob.truth["verdict"][j]:
                            n_wrong += 1
                            wrong_reps.append(rep)
            out.append({"problem": prob.name, "var": name, "definite": n_def, "wrong_definite": n_wrong,
                        "null": is_null(prob, j), "stress": is_stress(prob, j), "wrong_reps": wrong_reps})  # fmt: skip
    return out


def write_md(rows, overall, label, meta, results, combined=None, g_rows=(), hybrid=()):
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
    if combined:
        cs = combined_summary(combined)
        L += ["**D-139 combined rule (C1: no wrong definite verdict; C2: definite in ≥ 60% of non-null, "
              "non-stress variable-replicates):**", "",
              "| Cells | Variable-replicates | Definite | Wrong definite | 95% upper bound, wrong rate |",
              "|---|---|---|---|---|"]  # fmt: skip
        for lab in ("all", "non-null", "non-null excl. stress"):
            x = cs[lab]
            L.append(f"| {lab} | {x['n']} | {x['definite']} | {x['wrong']} | {x['wrong_rate_upper95']:.3f} |")
        L += ["", f"Null cells: definite in {cs['null']['definite']}/{cs['null']['n']}. "
              f"Replicates with ≥ 1 wrong definite verdict: {cs['replicates_with_wrong']}/{R}. "
              f"Non-null cells below the 5/10 floor: {', '.join(cs['below_floor']) or 'none'}.", "",
              f"C1: {'PASS' if cs['C1_pass'] else 'FAIL'}; C2: {'PASS' if cs['C2_pass'] else 'FAIL'} "
              f"(a {'ok' if cs['C2a'] else 'FAIL'}, b {'ok' if cs['C2b'] else 'FAIL'}, "
              f"c {'ok' if cs['C2c'] else 'FAIL'})", "",
              "| Problem | Variable | Null | Definite /10 | Wrong definite |", "|---|---|---|---|---|"]  # fmt: skip
        for c in combined:
            tag = " (stress, not in S1)" if c["stress"] else ""
            L.append(f"| {c['problem']} | {c['var']}{tag} | {'yes' if c['null'] else ''} | {c['definite']} "
                     f"| {c['wrong_definite']} |")  # fmt: skip
        L.append("")
    if g_rows:
        L += ["#### Guessing test (D-142): validity H1 (mean over replicates ≤ true c + 0.01 + 3·SE)", "",
              "| Problem | Variable | c true | guess mean ± sd | lower CI ≤ truth /10 | H1 | formula mean | chosen | "
              "hybrid verdicts |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for r in g_rows:
            fm = "–" if r["formula_mean"] is None else f"{r['formula_mean']:.3f}"
            vs = ", ".join(f"{k} ×{v}" for k, v in sorted(r["verdicts"].items(), key=lambda kv: -kv[1]))
            h1 = "yes" if r["H1"] else "NO"
            L.append(f"| {r['problem']} | {r['var']} | {r['c_true']:.3f} | {r['g_mean']:.3f} ± {r['g_sd']:.3f} | "
                     f"{r['lo_le_true']} | {h1} | {fm} | {'/'.join(r['chosen'])} | {vs} |")  # fmt: skip
        L += ["", f"**H1 overall:** {'PASS' if all(r['H1'] for r in g_rows) else 'FAIL'}", ""]
        hs = combined_summary(hybrid)
        L += ["#### Hybrid rule (D-142): C1-H and C2-H", "",
              "| Cells | Variable-replicates | Definite | Wrong definite | 95% upper bound, wrong rate |",
              "|---|---|---|---|---|"]  # fmt: skip
        for lab in ("all", "non-null", "non-null excl. stress"):
            x = hs[lab]
            L.append(f"| {lab} | {x['n']} | {x['definite']} | {x['wrong']} | {x['wrong_rate_upper95']:.3f} |")
        L += ["", f"Null cells: definite in {hs['null']['definite']}/{hs['null']['n']}. "
              f"Replicates with ≥ 1 wrong definite verdict: {hs['replicates_with_wrong']}/{R}. "
              f"Non-null cells below the 5/10 floor: {', '.join(hs['below_floor']) or 'none'}.", "",
              f"C1-H: {'PASS' if hs['C1_pass'] else 'FAIL'}; C2-H: {'PASS' if hs['C2_pass'] else 'FAIL'} "
              f"(a {'ok' if hs['C2a'] else 'FAIL'}, b {'ok' if hs['C2b'] else 'FAIL'}, "
              f"c {'ok' if hs['C2c'] else 'FAIL'})", ""]  # fmt: skip
    (OUT / f"estimator_validation_{label}.md").write_text("\n".join(L) + "\n")


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "round1"
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    ests = ("MDN", "ABC-reg", "GUESS") if label == "round3" else ("MDN", "ABC-reg")
    jobs = [(pi, est, rep, label) for pi in range(len(problems(label))) for est in ests for rep in range(R)]
    t0 = time.perf_counter()
    with Pool(workers) as pool:
        results = pool.map(run_one, jobs, chunksize=1)
    rows, overall = evaluate([r for r in results if r["estimator"] != "GUESS"], label)
    combined = combined_rule(results, label)
    g_rows, hybrid = guess_eval(results, label) if label == "round3" else ([], [])
    meta = {"date": time.strftime("%Y-%m-%d %H:%M"), "wall_s": time.perf_counter() - t0}
    (OUT / f"estimator_validation_{label}.json").write_text(
        json.dumps(
            {
                "meta": meta,
                "overall": overall,
                "rows": rows,
                "combined": combined,
                "combined_summary": combined_summary(combined),
                "guess_rows": g_rows,
                "hybrid": hybrid,
                "hybrid_summary": combined_summary(hybrid) if hybrid else None,
                "results": results,
            },  # fmt: skip
            indent=1,
            default=float,
        )  # fmt: skip
    )
    write_md(rows, overall, label, meta, results, combined, g_rows, hybrid)
    print((OUT / f"estimator_validation_{label}.md").read_text())


if __name__ == "__main__":
    main()
