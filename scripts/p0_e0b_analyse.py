"""E0b analysis (pre-registered in reports/p0/identifiability_matrix.md §1.4-1.8).

Usage (from the repo root, after scripts/p0_e0b_simulate.py main):
    python scripts/p0_e0b_analyse.py [workers]

Writes reports/p0/identifiability_matrix_results.{json,csv,md}.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from gt.analysis import e0b
from gt.analysis import estimators as E

WORK = Path("reports/p0/_work/e0b")
OUT = Path("reports/p0")
LEVELS = ("optimistic", "expected", "pessimistic")
N_TEST = 1000
N_PCA = 16
N_SIZES = {"box": 3, "cylinder": 2, "sphere": 1}
HI, LO = 0.75, 0.25


# ------------------------------------------------------------------ configurations (§1.7)
def configs() -> list[dict]:
    out = []
    for cond in ("K", "G"):
        for shape in e0b.SHAPES:
            for prim in e0b.PRIMS:
                for s in e0b.SENSORS:
                    for lev in LEVELS:
                        out.append(
                            dict(part="A", cond=cond, shape=shape, row=prim, sensor=s, level=lev, summary="primary")
                        )
    for shape in e0b.SHAPES:
        for prim in e0b.PRIMS:
            for s in e0b.SENSORS:
                out.append(
                    dict(part="S", cond="K", shape=shape, row=prim, sensor=s, level="expected", summary="generic")
                )
    for cond in ("K", "G"):
        for shape in e0b.SHAPES:
            for p1, p2 in itertools.combinations(e0b.PRIMS, 2):
                out.append(
                    dict(
                        part="P",
                        cond=cond,
                        shape=shape,
                        row=f"{p1}+{p2}",
                        sensor="F",
                        level="expected",
                        summary="primary",
                    )
                )
    for prim in e0b.REL_PRIMS:
        for s in e0b.SENSORS:
            for lev in LEVELS:
                for var in ("z_att", "z_pin"):
                    out.append(
                        dict(
                            part="R", cond="K", shape="mixed", row=prim, sensor=s, level=lev, summary="primary", var=var
                        )
                    )
    return out


def key(c: dict) -> str:
    return "|".join(str(c.get(k, "")) for k in ("part", "cond", "shape", "row", "sensor", "level", "summary", "var"))


_CACHE: dict[str, dict] = {}


def load(part: str, shape: str) -> dict:
    name = f"{part}_{shape}"
    if name not in _CACHE:
        with np.load(WORK / f"{name}.npz") as z:
            _CACHE[name] = {k: z[k] for k in z.files}
    return _CACHE[name]


def pca_summary(X: np.ndarray, ctx: np.ndarray, n_train: int) -> np.ndarray:
    m, s = X[:n_train].mean(0), X[:n_train].std(0) + 1e-12
    Z = (X - m) / s
    _, _, Vt = np.linalg.svd(Z[:n_train], full_matrices=False)
    return np.c_[Z @ Vt[:N_PCA].T, ctx]


def data_for(c: dict) -> tuple[np.ndarray, np.ndarray, list[e0b.Var] | None]:
    """(Y, T, variables) for a configuration; variables is None for the categorical E0b-R."""
    if c["part"] == "R":
        d = load("R", "mixed")
        names = list(d["T_names"])
        return d[f"{c['row']}/{c['level']}/{c['sensor']}"].astype(float), d["T"][:, names.index(c["var"])], None
    part = "A-" + c["cond"]
    d = load(part, c["shape"])
    T = d["T"].astype(float)
    n_train = len(T) - N_TEST
    if c["part"] == "A":
        Y = d[f"{c['row']}/{c['level']}/{c['sensor']}"].astype(float)
    elif c["part"] == "S":
        Y = pca_summary(
            d[f"{c['row']}/raw/{c['sensor']}"].astype(float), d[f"{c['row']}/raw/ctx"].astype(float), n_train
        )
    else:  # pairs: concatenate F summaries; drop the second summary's size context (keep its abort flag)
        p1, p2 = c["row"].split("+")
        X1 = d[f"{p1}/expected/F"].astype(float)
        X2 = d[f"{p2}/expected/F"].astype(float)
        ns = N_SIZES[c["shape"]]
        X2 = np.delete(X2, np.arange(X2.shape[1] - 1 - ns, X2.shape[1] - 1), axis=1)
        Y = np.c_[X1, X2]
    vars_ = e0b.variables(c["shape"], c["cond"])
    assert [v.name for v in vars_] == list(d["T_names"])
    # sentinels (§1.5): appended to θ; s_pos observed through one extra summary feature
    rng = np.random.default_rng(zlib.crc32(key(c).encode()))
    s = rng.normal(size=(len(T), 2))
    Y = np.c_[Y, s[:, 0] + e0b.SENTINEL_SIGMA * rng.normal(size=len(T))]
    T = np.c_[T, s]
    return Y, T, vars_ + [e0b.VAR_DEFS[n] for n in e0b.SENTINELS]


# ------------------------------------------------------------------ one fit
def _calibrated(cal: dict) -> bool:
    return cal["chi2_p"] >= 0.01 and 0.86 <= cal["coverage90"] <= 0.94


def run_one(args) -> dict:
    c, est_name = args
    seed = zlib.crc32((key(c) + est_name).encode()) % (2**31)
    Y, T, vars_ = data_for(c)
    n_train = len(T) - N_TEST
    Ytr, Ttr, Yte, Tte = Y[:n_train], T[:n_train], Y[n_train:], T[n_train:]
    t0 = time.perf_counter()
    res = {"key": key(c), "estimator": est_name, "n_train": n_train, "y_dim": int(Y.shape[1]), "vars": {}}
    if vars_ is None:  # categorical relation variable
        Ttr, Tte = Ttr.astype(int), Tte.astype(int)
        est = E.MDN(seed=seed, categorical=True) if est_name == "MDN" else E.ABCReg(categorical=True, seed=seed)
        post = est.fit(Ytr, Ttr).posterior(Yte, Tte, seed=seed)
        prior = np.array([0.5, 0.5])
        ci = E.widen(E.contraction_categorical(post, prior, seed=seed))
        ece = E.calibration_categorical(post, Tte)["ece"]
        ok = ece <= 0.05
        res["vars"][c["var"]] = {
            "c": list(ci),
            "calibrated": ok,
            "cal": {"ece": ece},
            "verdict": E.verdict(ci, ok, None, 0, None),
            "mi": E.mi_categorical_plugin(post, Tte, prior),
        }
        res["sentinels_ok"] = True
    else:
        est = E.MDN(seed=seed) if est_name == "MDN" else E.ABCReg(seed=seed)
        post = est.fit(Ytr, Ttr).posterior(Yte, Tte, seed=seed)
        pv = np.array([v.prior_var for v in vars_])
        cis = [E.widen(ci) for ci in E.contraction(post, pv, seed=seed)]
        cals = E.sbc(post, Tte)
        corr = E.mean_posterior_corr(post)
        mi = E.mi_lower_bound(post, np.array([v.prior_entropy for v in vars_])) if est_name == "MDN" else None
        raw = {}
        for j, v in enumerate(vars_):
            ok = _calibrated(cals[j])
            S = [j] + [k for k in range(len(vars_)) if k != j and abs(corr[j, k]) > 0.8]
            joint = None
            if len(S) >= 2:
                sub = E.Posterior(post.mean[:, S], post.cov[:, S][:, :, S], post.samples[:, :, S])
                joint = E.widen(E.best_combination(sub, np.sqrt(pv[S]), seed=seed + j))
            verdict = E.verdict(cis[j], ok, joint, 0, corr[j, S] if joint is not None else None, HI, LO)
            raw[v.name] = {
                "c": list(cis[j]),
                "calibrated": ok,
                "cal": {k: cals[j][k] for k in ("chi2_p", "coverage90")},
                "verdict": verdict,
                "mi": None if mi is None else float(mi[j]),
                "cluster": [vars_[k].name for k in S],
                "joint": None if joint is None else {"c": list(joint[:3]), "dir": joint[3].tolist()},
            }
        sp, sn = raw["s_pos"], raw["s_null"]
        res["sentinels_ok"] = bool(
            sp["calibrated"]
            and sp["verdict"] == E.IDENT
            and abs(sp["c"][0] - e0b.SENTINEL_C_TRUE) <= 0.05
            and sn["calibrated"]
            and sn["verdict"] == E.NOT_IDENT
        )
        if not res["sentinels_ok"]:  # §1.5: every verdict of this fit counts as uncalibrated
            for name, r in raw.items():
                if name not in e0b.SENTINELS:
                    r["verdict"] = E.INCONCL
                    r["calibrated_effective"] = False
        for r in raw.values():
            r.setdefault("calibrated_effective", r["calibrated"])
        res["vars"] = raw
    if est_name == "ABC-reg":
        res["k_chosen"] = est.k_chosen
    res["seconds"] = time.perf_counter() - t0
    return res


# ------------------------------------------------------------------ combination and reporting
SHORT = {E.IDENT: "✓", E.JOINT: "J", E.PARTIAL: "~", E.NOT_IDENT: "✗"}
REASON = {"calibration": "?c", "disagreement": "?d", "straddle": "?s"}


def combine_all(cfgs, results) -> list[dict]:
    by = {(r["key"], r["estimator"]): r for r in results}
    cells = []
    for c in cfgs:
        k = key(c)
        rm, ra = by[(k, "MDN")], by[(k, "ABC-reg")]
        for name in rm["vars"]:
            if name in e0b.SENTINELS:
                continue
            vm, va = rm["vars"][name], ra["vars"][name]
            okm = vm.get("calibrated_effective", vm["calibrated"])
            oka = va.get("calibrated_effective", va["calibrated"])
            verdict, reason = e0b.combine(vm["verdict"], okm, va["verdict"], oka)
            theory_col = "attached" if name == "z_att" else "pinned" if name == "z_pin" else e0b.VAR_DEFS[name].theory
            th = e0b.THEORY.get((c["row"], c["sensor"]), {}).get(theory_col) if theory_col else None
            if verdict == E.INCONCL or th is None:
                agree = "inconclusive" if th is not None else "n/a"
            else:
                agree = "agree" if verdict == th else "disagree"
            cells.append(
                {
                    **c,
                    "var": name,
                    "theory_col": theory_col,
                    "verdict": verdict,
                    "reason": reason,
                    "theory": th,
                    "agreement": agree,
                    "c_mdn": vm["c"],
                    "c_abc": va["c"],
                    "cal_mdn": vm["calibrated"],
                    "cal_abc": va["calibrated"],
                    "sent_mdn": rm["sentinels_ok"],
                    "sent_abc": ra["sentinels_ok"],
                    "verdict_mdn": vm["verdict"],
                    "verdict_abc": va["verdict"],
                    "mi_mdn": vm.get("mi"),
                    "cluster_mdn": vm.get("cluster"),
                    "joint_mdn": vm.get("joint"),
                    "joint_abc": va.get("joint"),
                }
            )
    return cells


HP_ROWS = [("push", "V"), ("push", "F"), ("strike", "V"), ("strike", "F"), ("lift", "F"), ("drop", "V"), ("press", "F")]
HP_REL = {"z_att": [("push", "V"), ("push", "F"), ("strike", "V"), ("strike", "F"), ("lift", "F"), ("nudge_pair", "V")]}
HP_REL["z_pin"] = HP_REL["z_att"] + [("press", "F")]
THEORY_K_COLS = {"log_m", "log_mu_s", "log_mu_r", "zeta", "c_x", "c_y", "c_ecc", "log_tau", "log_mu_T"}


def hp02(cells) -> dict:
    exp = [c for c in cells if c["level"] == "expected" and c["summary"] == "primary"]
    hp = []
    for c in exp:
        rs = (c["row"], c["sensor"])
        if c["part"] == "A" and c["cond"] == "K" and rs in HP_ROWS and c["var"] in THEORY_K_COLS:
            hp.append(c)
        elif c["part"] == "A" and c["cond"] == "G" and rs in HP_ROWS and c["var"] == "log_g":
            hp.append(c)
        elif c["part"] == "R" and rs in HP_REL.get(c["var"], []):
            hp.append(c)
    n_def = sum(c["verdict"] != E.INCONCL for c in hp)
    a_ok = n_def >= 0.8 * len(hp)
    good = {E.IDENT, E.JOINT}
    groups = {
        "m": ["log_m"],
        "mu_s": ["log_mu_s"],
        "mu_r": ["log_mu_r"],
        "e": ["zeta"],
        "k": ["log_tau"],
        "c": ["c_x", "c_y", "c_ecc"],
        "mu_T": ["log_mu_T"],
        "g": ["log_g"],
        "attached": ["z_att"],
        "pinned": ["z_pin"],
    }
    b = {}
    for col, names in groups.items():
        pool = [
            c
            for c in exp
            if c["var"] in names
            and c["part"] in ("A", "P", "R")
            and (c["cond"] == "G" if col == "g" else c["cond"] == "K")
        ]
        hits = [c for c in pool if c["verdict"] in good]
        shapes_sampled = sorted({c["shape"] for c in pool})
        shapes_hit = sorted({c["shape"] for c in hits})
        b[col] = {
            "lenient": bool(hits),
            "strict": shapes_hit == shapes_sampled,
            "shapes_hit": shapes_hit,
            "shapes_sampled": shapes_sampled,
            "by": sorted({f"{c['row']} {c['sensor']} ({c['shape']})" for c in hits}),
        }
    b_ok = all(v["lenient"] for v in b.values())
    reasons = {}
    for c in hp:
        if c["verdict"] == E.INCONCL:
            reasons[c["reason"]] = reasons.get(c["reason"], 0) + 1
    return {
        "n_cells": len(hp),
        "n_definite": n_def,
        "frac_definite": n_def / max(1, len(hp)),
        "a_pass": a_ok,
        "b": b,
        "b_pass": b_ok,
        "pass": a_ok and b_ok,
        "inconclusive_reasons": reasons,
        "agreement": {k: sum(c["agreement"] == k for c in hp) for k in ("agree", "disagree", "inconclusive")},
    }


def _cell_txt(c) -> str:
    v = SHORT.get(c["verdict"], REASON.get(c["reason"], "?"))
    t = "" if c["theory"] is None else f" ({SHORT[c['theory']]})"
    cm, ca = c["c_mdn"][0], c["c_abc"][0]
    mark = " ≠" if c["agreement"] == "disagree" else ""
    return f"{v}{t}{mark} {cm:.2f}/{ca:.2f}"


def table(cells, part, cond, shape, level, summary="primary", rows=None) -> list[str]:
    sel = [
        c
        for c in cells
        if c["part"] == part
        and c["cond"] == cond
        and c["shape"] == shape
        and c["level"] == level
        and c["summary"] == summary
    ]
    if not sel:
        return []
    vars_ = list(dict.fromkeys(c["var"] for c in sel))
    rows = rows or list(dict.fromkeys((c["row"], c["sensor"]) for c in sel))
    L = ["| Row | " + " | ".join(vars_) + " |", "|---|" + "---|" * len(vars_)]
    for r in rows:
        cs = {c["var"]: c for c in sel if (c["row"], c["sensor"]) == r}
        if not cs:
            continue
        L.append(f"| {r[0]} {r[1]} | " + " | ".join(_cell_txt(cs[v]) if v in cs else "" for v in vars_) + " |")
    return L


def write_md(cells, hp, meta, results) -> str:
    L = [
        f"Generated {meta['date']} (analysis wall clock {meta['wall_s'] / 60:.1f} min). "
        f"Analysis script SHA-256 `{meta['script_sha'][:16]}…`, "
        f"pre-registration §1 SHA-256 `{meta['prereg_sha'][:16]}…`.",
        "",
        "Cell format: `verdict (theory) [≠ if it disagrees] c_MDN/c_ABC` (point estimates of contraction). "
        "Verdicts: ✓ identifiable, J joint only, ~ partial, ✗ not identifiable; inconclusive: ?c calibration "
        "(incl. sentinel failure), ?d estimators disagree, ?s CI straddles a threshold.",
        "",
    ]
    L += [
        "### HP0-2",
        "",
        f"- (a) definite verdicts: **{hp['n_definite']} / {hp['n_cells']} = {hp['frac_definite']:.0%}** "
        f"(criterion ≥ 80%): **{'PASS' if hp['a_pass'] else 'FAIL'}**. "
        f"Inconclusive reasons: {hp['inconclusive_reasons']}.",
        f"- Agreement with theory over the HP0-2 cells: {hp['agreement']}.",
        f"- (b) each variable identifiable or joint by ≥ 1 primitive set: **{'PASS' if hp['b_pass'] else 'FAIL'}**",
        "",
    ]
    L += [
        "| Variable | Lenient (≥ 1 shape) | Strict (every sampled shape) | Shapes hit | Identified by |",
        "|---|---|---|---|---|",
    ]
    for col, v in hp["b"].items():
        by = "; ".join(v["by"][:6]) + (" …" if len(v["by"]) > 6 else "")
        L.append(
            f"| {col} | {'yes' if v['lenient'] else 'NO'} | {'yes' if v['strict'] else 'no'} | "
            f"{', '.join(v['shapes_hit'])} | {by} |"
        )
    L += ["", f"**HP0-2 overall: {'PASS' if hp['pass'] else 'FAIL'}**", ""]
    for cond, title in (("K", "Condition K (g known)"), ("G", "Condition G (g varies)")):
        for lev in LEVELS:
            L += [f"### {title}, {lev} noise", ""]
            for shape in e0b.SHAPES:
                L += [f"**{shape}**", ""] + table(cells, "A", cond, shape, lev) + [""]
    L += ["### Primitive pairs (F summaries, expected noise)", ""]
    for cond in ("K", "G"):
        for shape in e0b.SHAPES:
            L += [f"**Condition {cond}, {shape}**", ""] + table(cells, "P", cond, shape, "expected") + [""]
    L += ["### Sensitivity: generic PCA-16 trajectory summary (condition K, expected noise)", ""]
    for shape in e0b.SHAPES:
        L += [f"**{shape}**", ""] + table(cells, "S", "K", shape, "expected", "generic") + [""]
    prim = {
        (c["shape"], c["row"], c["sensor"], c["var"]): c["verdict"]
        for c in cells
        if c["part"] == "A" and c["cond"] == "K" and c["level"] == "expected"
    }
    gen = [c for c in cells if c["part"] == "S"]
    both = [
        c
        for c in gen
        if c["verdict"] != E.INCONCL
        and prim.get((c["shape"], c["row"], c["sensor"], c["var"])) not in (None, E.INCONCL)
    ]
    diff = [c for c in both if c["verdict"] != prim[(c["shape"], c["row"], c["sensor"], c["var"])]]
    L += [f"Primary vs generic, cells definite under both: {len(both)}; differing: {len(diff)}.", ""]
    for c in diff:
        L.append(
            f"- {c['shape']} {c['row']} {c['sensor']} {c['var']}: primary "
            f"{prim[(c['shape'], c['row'], c['sensor'], c['var'])]}, generic {c['verdict']}"
        )
    L += ["", "### Relations (E0b-R)", ""]
    for lev in LEVELS:
        L += [f"**{lev} noise**", ""] + table(cells, "R", "K", "mixed", lev) + [""]
    L += ["### Estimator health", ""]
    for est in ("MDN", "ABC-reg"):
        rs = [r for r in results if r["estimator"] == est and not r["key"].startswith("R|")]
        L.append(
            f"- {est}: sentinels passed in {sum(r['sentinels_ok'] for r in rs)} / {len(rs)} continuous fits; "
            f"median fit time {np.median([r['seconds'] for r in rs]):.0f} s."
        )
    return "\n".join(L) + "\n"


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    cfgs = configs()
    jobs = [(c, est) for c in cfgs for est in ("MDN", "ABC-reg")]
    jobs.sort(key=lambda j: 0 if j[1] == "MDN" else 1)  # long MDN fits first
    t0 = time.perf_counter()
    with Pool(workers) as pool:
        results = []
        for i, r in enumerate(pool.imap_unordered(run_one, jobs, chunksize=1)):
            results.append(r)
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(jobs)} fits, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    cells = combine_all(cfgs, results)
    hp = hp02(cells)
    prereg = Path("reports/p0/identifiability_matrix.md").read_text().split("## 2.")[0]
    meta = {
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "wall_s": time.perf_counter() - t0,
        "script_sha": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "prereg_sha": hashlib.sha256(prereg.encode()).hexdigest(),
    }
    (OUT / "identifiability_matrix_results.json").write_text(
        json.dumps({"meta": meta, "hp02": hp, "cells": cells, "fits": results}, default=float)
    )
    with open(OUT / "identifiability_matrix_results.csv", "w", newline="") as f:
        cols = [
            "part",
            "cond",
            "shape",
            "row",
            "sensor",
            "level",
            "summary",
            "var",
            "theory_col",
            "theory",
            "verdict",
            "reason",
            "agreement",
            "c_mdn",
            "c_abc",
            "cal_mdn",
            "cal_abc",
            "sent_mdn",
            "sent_abc",
            "verdict_mdn",
            "verdict_abc",
            "mi_mdn",
        ]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for c in cells:
            w.writerow(
                {
                    **c,
                    "c_mdn": "{:.3f} [{:.3f}, {:.3f}]".format(*c["c_mdn"][:3]),
                    "c_abc": "{:.3f} [{:.3f}, {:.3f}]".format(*c["c_abc"][:3]),
                }
            )
    (OUT / "identifiability_matrix_results.md").write_text(write_md(cells, hp, meta, results))
    print(json.dumps({k: v for k, v in hp.items() if k != "b"}, indent=1))


if __name__ == "__main__":
    main()
