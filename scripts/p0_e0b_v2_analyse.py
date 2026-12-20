"""E0b v2 analysis (pre-registered in reports/p0/identifiability_matrix_v2.md §1).

Same configurations, cells and HP0-2 criteria as E0b v1 (scripts/p0_e0b_analyse.py, imported unchanged), with:
  * body-frame summaries (F-22 fix), re-simulated on fresh seeds (reports/p0/_work/e0b_v2);
  * judges in the round-3 configuration validated in E0b-0 (probit coordinates L = 199, ABC quad_raw
    projection, cluster joint rule);
  * the guessing test (D-142) and the hybrid rule as primary verdicts, D-139 reported alongside;
  * four sentinels (Gaussian s_pos / s_null as v1, plus uniform s_unull and the mid-range s_mid, c ≈ 0.80);
  * a 0.10 upper-side margin on hybrid "partial" (u < 0.65), from round 3's worst u − truth (−0.059);
  * E0b-R: ABC is not used as hybrid support (F-27); MDN only.

Usage (from the repo root, PYTHONPATH=src:scripts):
    python scripts/p0_e0b_v2_analyse.py [workers]

Writes reports/p0/identifiability_matrix_v2_results.{json,csv,md}.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import p0_e0b_analyse as A  # v1 cell definitions, configurations and HP0-2 scoring (unchanged)

from gt.analysis import e0b
from gt.analysis import estimators as E
from gt.analysis import guess as G

WORK = Path("reports/p0/_work/e0b_v2")
A.WORK = WORK  # v1 loader reads the v2 data
OUT = Path("reports/p0")
PREREG = Path("reports/p0/identifiability_matrix_v2.md")
N_TEST = A.N_TEST
HI, LO = 0.75, 0.25
PARTIAL_U_MAX = 0.65  # hybrid "partial" needs every judge's widened upper CI < 0.65 (prereg §1.2 change 6)
S_MID_U_MIN = 0.70  # a judge whose u(s_mid) < 0.803 − 0.10 breaks the margin's assumption: uncalibrated (§1.3)
G0 = 9.81

# ------------------------------------------------------------------ sentinels (prereg §1.2 change 7, §1.3)
S_SIGMA = 0.30
SENT = {
    "s_pos": dict(kind="normal", observed=True, c=e0b.SENTINEL_C_TRUE, verdict=E.IDENT),  # 0.917
    "s_null": dict(kind="normal", observed=False, c=0.0, verdict=E.NOT_IDENT),
    "s_unull": dict(kind="uniform", observed=False, c=0.0, verdict=E.NOT_IDENT),
    "s_mid": dict(kind="uniform", observed=True, c=0.803, verdict=E.IDENT),  # exact: grid, 2 × 400k draws
}
SENT_VARS = [e0b.Var(n, -1.0, 1.0, None, "normal" if d["kind"] == "normal" else "uniform") for n, d in SENT.items()]


def _bounds(vars_) -> tuple[np.ndarray, np.ndarray]:
    lo = np.array([v.lo if v.kind == "uniform" else -np.inf for v in vars_])
    hi = np.array([v.hi if v.kind == "uniform" else np.inf for v in vars_])
    return lo, hi


def data_for(c: dict):
    """(Y, T, variables, formulas); variables is None for the categorical E0b-R."""
    if c["part"] == "R":
        d = A.load("R", "mixed")
        names = list(d["T_names"])
        return d[f"{c['row']}/{c['level']}/{c['sensor']}"].astype(float), d["T"][:, names.index(c["var"])], None, None
    d = A.load("A-" + c["cond"], c["shape"])
    T = d["T"].astype(float)
    n_train = len(T) - N_TEST
    lift_at = None  # column of the lift hold mean F_z, for the mass formula (prereg §1.2 change 4)
    if c["part"] == "A":
        Y = d[f"{c['row']}/{c['level']}/{c['sensor']}"].astype(float)
        lift_at = LIFT_FZ if (c["row"], c["sensor"]) == ("lift", "F") else None
    elif c["part"] == "S":
        Y = A.pca_summary(
            d[f"{c['row']}/raw/{c['sensor']}"].astype(float), d[f"{c['row']}/raw/ctx"].astype(float), n_train
        )
    else:
        p1, p2 = c["row"].split("+")
        X1 = d[f"{p1}/expected/F"].astype(float)
        X2 = d[f"{p2}/expected/F"].astype(float)
        ns = A.N_SIZES[c["shape"]]
        X2 = np.delete(X2, np.arange(X2.shape[1] - 1 - ns, X2.shape[1] - 1), axis=1)
        Y = np.c_[X1, X2]
        lift_at = LIFT_FZ if p1 == "lift" else (X1.shape[1] + LIFT_FZ if p2 == "lift" else None)
    vars_ = e0b.variables(c["shape"], c["cond"])
    assert [v.name for v in vars_] == list(d["T_names"])
    rng = np.random.default_rng(zlib.crc32(("v2|" + A.key(c)).encode()))
    S = np.c_[rng.normal(size=(len(T), 2)), rng.uniform(-1, 1, size=(len(T), 2))]  # s_pos, s_null, s_unull, s_mid
    Y = np.c_[Y, S[:, 0] + S_SIGMA * rng.normal(size=len(T)), S[:, 3] + S_SIGMA * rng.normal(size=len(T))]
    T = np.c_[T, S]
    vars_ = vars_ + SENT_VARS
    D = len(vars_)
    formulas = {}
    if lift_at is not None:
        jm = [v.name for v in vars_].index("log_m")
        formulas[jm] = lambda Y, k=lift_at: np.log(np.clip(-Y[:, k], 1e-3, None) / G0)  # F_hold = −m·g
    formulas[D - 4] = lambda Y: Y[:, -2]  # s_pos read-off (sentinel formula: exercises the formula path)
    return Y, T, vars_, formulas


LIFT_FZ = 12  # lift F summary: 10 vision features (6 + 4 body-frame), then mean F (x, y, z) over the hold


# ------------------------------------------------------------------ one fit
def _calibrated(cal: dict) -> bool:
    return cal["chi2_p"] >= 0.01 and 0.86 <= cal["coverage90"] <= 0.94


def _judge(est_name, Ytr, Ttr, Yte, Tte, vars_, seed):
    lo, hi = _bounds(vars_)
    base = E.MDN(seed=seed) if est_name == "MDN" else E.ABCReg(seed=seed, k="cv", projection="quad_raw")
    est = E.Bounded(base, lo, hi)
    post = est.fit(Ytr, Ttr).posterior(Yte, Tte, seed=seed)
    pv = np.array([v.prior_var for v in vars_])
    cis = [E.widen(ci) for ci in E.contraction(post, pv, seed=seed)]
    cals = E.sbc(post, Tte)
    corr = E.mean_posterior_corr(post)
    out = {}
    for j, v in enumerate(vars_):
        ok = _calibrated(cals[j])
        S = [j] + [k for k in range(len(vars_)) if k != j and abs(corr[j, k]) > 0.8]
        joint = None
        if len(S) >= 2:
            sub = E.Posterior(post.mean[:, S], post.cov[:, S][:, :, S], post.samples[:, :, S])
            joint = E.widen(E.best_combination(sub, np.sqrt(pv[S]), seed=seed + j))
        out[v.name] = {
            "c": list(cis[j]),
            "calibrated": ok,
            "cal": {k: cals[j][k] for k in ("chi2_p", "coverage90")},
            "verdict": E.verdict(cis[j], ok, joint, 0, corr[j, S] if joint is not None else None, HI, LO),
            "cluster": [vars_[k].name for k in S],
            "joint": None if joint is None else {"c": list(joint[:3]), "dir": joint[3].tolist()},
        }
    sp, sn, su = out["s_pos"], out["s_null"], out["s_unull"]
    ok_sent = bool(
        sp["calibrated"]
        and sp["verdict"] == E.IDENT
        and abs(sp["c"][0] - SENT["s_pos"]["c"]) <= 0.05
        and sn["calibrated"]
        and sn["verdict"] == E.NOT_IDENT
        and su["calibrated"]
        and su["verdict"] == E.NOT_IDENT
        and out["s_mid"]["c"][2] >= S_MID_U_MIN  # tests the 0.10 margin's assumption directly (review 5)
    )
    for name, r in out.items():  # §1.3: a judge failing its sentinels is uncalibrated for the whole fit
        r["calibrated_effective"] = r["calibrated"] and (ok_sent or name in SENT)
    return out, ok_sent, (est.k_chosen if est_name == "ABC-reg" else None)


def run_one(args) -> dict:
    c, method = args
    seed = zlib.crc32(("v2|" + A.key(c) + method).encode()) % (2**31)
    Y, T, vars_, formulas = data_for(c)
    n_train = len(T) - N_TEST
    Ytr, Ttr, Yte, Tte = Y[:n_train], T[:n_train], Y[n_train:], T[n_train:]
    t0 = time.perf_counter()
    res = {"key": A.key(c), "method": method, "n_train": n_train, "y_dim": int(Y.shape[1]), "vars": {}}
    if vars_ is None:  # categorical relation variable
        Ttr, Tte = Ttr.astype(int), Tte.astype(int)
        prior = np.array([0.5, 0.5])
        if method == "GUESS":
            g = G.GuessTest(categorical=True, prior_p=prior, seed=seed).fit(Ytr, Ttr).score(Yte, Tte, seed=seed)
            res["vars"][c["var"]] = {"g": list(g.c[0]), "chosen": g.chosen[0], "pair": None, "formula": None}
        else:
            est = E.MDN(seed=seed, categorical=True) if method == "MDN" else E.ABCReg(categorical=True, seed=seed)
            post = est.fit(Ytr, Ttr).posterior(Yte, Tte, seed=seed)
            ci = E.widen(E.contraction_categorical(post, prior, seed=seed))
            ok = E.calibration_categorical(post, Tte)["ece"] <= 0.05
            res["vars"][c["var"]] = {"c": list(ci), "calibrated": ok, "calibrated_effective": ok, "joint": None,
                                     "verdict": E.verdict(ci, ok, None, 0, None)}  # fmt: skip
        res["sentinels_ok"] = True
    elif method == "GUESS":
        lo, hi = _bounds(vars_)
        pv = np.array([v.prior_var for v in vars_])
        g = G.GuessTest(pv, lo, hi, formulas=formulas, seed=seed).fit(Ytr, Ttr).score(Yte, Tte, seed=seed)
        for j, v in enumerate(vars_):
            pair = g.pairs[j]
            res["vars"][v.name] = {
                "g": list(g.c[j]),
                "chosen": g.chosen[j],
                "formula": None if j not in g.formula else list(g.formula[j]),
                "pair": None if pair is None else {**pair, "members": [vars_[k].name for k in pair["members"]]},
            }
    else:
        res["vars"], res["sentinels_ok"], k = _judge(method, Ytr, Ttr, Yte, Tte, vars_, seed)
        if k is not None:
            res["k_chosen"] = k
    res["seconds"] = time.perf_counter() - t0
    return res


# ------------------------------------------------------------------ theory corrections (D-140 c, stated in advance)
# (row, sensor, theory column, shape) -> corrected theory verdict; reasons in the pre-registration §1.4.
THEORY_V2 = {
    ("press", "F", "pinned", "mixed"): E.NOT_IDENT,  # a purely normal load cannot tell a pin from table support
    # a pushed sphere rolls or slides depending on μ_s·μ_T, which leaves visibly different trajectories: partial
    # (v1 §2.2: definite ~ from push V and F, c 0.60 / 0.57, both judges calibrated and agreeing)
    ("push", "V", "mu_s", "sphere"): E.PARTIAL,
    ("push", "F", "mu_s", "sphere"): E.PARTIAL,
}


# ------------------------------------------------------------------ verdicts
def hybrid(gv, judges) -> tuple[str, str]:
    """D-142 hybrid (validated in E0b-0 round 3) plus the v2 upper-side margin on "partial" (prereg §1.2 change 6)."""
    pair = None if gv["pair"] is None else {"c": gv["pair"]["c"], "w": gv["pair"]["w"]}
    jl = [{"calibrated": j["calibrated_effective"], "c": j["c"],
           "joint": None if j.get("joint") is None else j["joint"]["c"]} for j in judges]  # fmt: skip
    v, why = G.hybrid_verdict(gv["g"], pair, jl, HI, LO)
    if v == E.PARTIAL and max(j["c"][2] for j in jl) >= PARTIAL_U_MAX:
        return E.INCONCL, "near-threshold"
    return v, why


def fit_sentinel_ok(by_m: dict, judges_for) -> bool:
    """A fit's hybrid verdicts stand only if no sentinel gets a wrong definite hybrid verdict (prereg §1.3)."""
    for name, d in SENT.items():
        v, _ = hybrid(by_m["GUESS"]["vars"][name], judges_for(name))
        if v != E.INCONCL and v != d["verdict"]:
            return False
    return True


def combine_all(cfgs, results) -> list[dict]:
    by = {(r["key"], r["method"]): r for r in results}
    cells = []
    for c in cfgs:
        k = A.key(c)
        rm, ra, rg = by[(k, "MDN")], by[(k, "ABC-reg")], by[(k, "GUESS")]
        rel = c["part"] == "R"
        bym = {"MDN": rm, "ABC-reg": ra, "GUESS": rg}

        def judges_for(name, bym=bym, rel=rel):
            js = [bym["MDN"]["vars"][name], dict(bym["ABC-reg"]["vars"][name])]
            if rel:  # F-27: ABC cannot be the calibrated support for a relation target, but still counts in u
                js[1]["calibrated_effective"] = False
            return js

        sent_ok = True if rel else fit_sentinel_ok(bym, judges_for)
        for name in rm["vars"]:
            if name in SENT:
                continue
            vm, va, vg = rm["vars"][name], ra["vars"][name], rg["vars"][name]
            hv, hwhy = hybrid(vg, judges_for(name))
            if not sent_ok and hv != E.INCONCL:
                hv, hwhy = E.INCONCL, "sentinel"
            dv, dwhy = e0b.combine(vm["verdict"], vm["calibrated_effective"], va["verdict"], va["calibrated_effective"])
            theory_col = "attached" if name == "z_att" else "pinned" if name == "z_pin" else e0b.VAR_DEFS[name].theory
            th = e0b.THEORY.get((c["row"], c["sensor"]), {}).get(theory_col) if theory_col else None
            th = THEORY_V2.get((c["row"], c["sensor"], theory_col, c["shape"]), th)
            agree = "n/a" if th is None else "inconclusive" if hv == E.INCONCL else "agree" if hv == th else "disagree"
            cells.append({
                **c, "var": name, "theory_col": theory_col, "theory": th, "verdict": hv, "reason": hwhy,
                "agreement": agree, "verdict_d139": dv, "reason_d139": dwhy, "g": vg["g"], "g_chosen": vg["chosen"],
                "g_formula": vg.get("formula"), "g_pair": vg.get("pair"), "g_lo_minus_075": vg["g"][1] - HI,
                "c_mdn": vm["c"], "c_abc": va["c"],
                "cal_mdn": vm["calibrated_effective"], "cal_abc": va["calibrated_effective"],
                "sent_mdn": rm.get("sentinels_ok"), "sent_abc": ra.get("sentinels_ok"), "sent_hybrid": sent_ok,
                "verdict_mdn": vm["verdict"], "verdict_abc": va["verdict"],
            })  # fmt: skip
    return cells


def sentinel_report(cfgs, results) -> dict:
    """Per sentinel: hybrid verdicts, guess bias, judge calibration (continuous fits only)."""
    by = {(r["key"], r["method"]): r for r in results}
    out = {n: {"hybrid": {}, "g": [], "cal_mdn": 0, "cal_abc": 0, "n": 0, "u_minus_true": {"MDN": [], "ABC-reg": []}}
           for n in SENT}  # fmt: skip
    for c in cfgs:
        if c["part"] == "R":
            continue
        k = A.key(c)
        for n in SENT:
            js = [by[(k, m)]["vars"][n] for m in ("MDN", "ABC-reg")]
            v, _ = hybrid(by[(k, "GUESS")]["vars"][n], js)
            o = out[n]
            o["hybrid"][v] = o["hybrid"].get(v, 0) + 1
            o["g"].append(by[(k, "GUESS")]["vars"][n]["g"][0])
            o["cal_mdn"] += js[0]["calibrated"]
            o["cal_abc"] += js[1]["calibrated"]
            for m, jv in zip(("MDN", "ABC-reg"), js, strict=True):
                o["u_minus_true"][m].append(jv["c"][2] - SENT[n]["c"])
            o["n"] += 1
    for n, o in out.items():
        g = np.array(o.pop("g"))
        o["g_mean"], o["g_sd"], o["c_true"] = float(g.mean()), float(g.std()), SENT[n]["c"]
        o["u_minus_true"] = {m: [float(q) for q in np.percentile(v, (0, 5, 50))] for m, v in o["u_minus_true"].items()}
    return out


# ------------------------------------------------------------------ reporting
def _cell_txt(c) -> str:
    code = {"calibration": "c", "joint possible": "j", "straddle": "s", "sentinel": "S", "near-threshold": "n"}
    v = A.SHORT.get(c["verdict"], "?" + code.get(c["reason"], "?"))
    t = "" if c["theory"] is None else f" ({A.SHORT[c['theory']]})"
    mark = " ≠" if c["agreement"] == "disagree" else ""
    return f"{v}{t}{mark} {c['g'][0]:.2f}"


def table(cells, part, cond, shape, level, summary="primary") -> list[str]:
    sel = [c for c in cells if (c["part"], c["cond"], c["shape"], c["level"], c["summary"]) ==
           (part, cond, shape, level, summary)]  # fmt: skip
    if not sel:
        return []
    vars_ = list(dict.fromkeys(c["var"] for c in sel))
    rows = list(dict.fromkeys((c["row"], c["sensor"]) for c in sel))
    L = ["| Row | " + " | ".join(vars_) + " |", "|---|" + "---|" * len(vars_)]
    for r in rows:
        cs = {c["var"]: c for c in sel if (c["row"], c["sensor"]) == r}
        L.append(f"| {r[0]} {r[1]} | " + " | ".join(_cell_txt(cs[v]) if v in cs else "" for v in vars_) + " |")
    return L


def _hp_lines(hp, title) -> list[str]:
    L = [f"### HP0-2, {title}", "",
         f"- (a) definite: **{hp['n_definite']} / {hp['n_cells']} = {hp['frac_definite']:.0%}** (criterion ≥ 80%): "
         f"**{'PASS' if hp['a_pass'] else 'FAIL'}**. Inconclusive reasons: {hp['inconclusive_reasons']}.",
         f"- Agreement with theory: {hp['agreement']}.",
         f"- (b) every variable identifiable or joint by ≥ 1 set: **{'PASS' if hp['b_pass'] else 'FAIL'}**", "",
         "| Variable | Lenient | Strict | Shapes hit | Identified by |", "|---|---|---|---|---|"]  # fmt: skip
    for col, v in hp["b"].items():
        by = "; ".join(v["by"][:6]) + (" …" if len(v["by"]) > 6 else "")
        L.append(f"| {col} | {'yes' if v['lenient'] else 'NO'} | {'yes' if v['strict'] else 'no'} | "
                 f"{', '.join(v['shapes_hit'])} | {by} |")  # fmt: skip
    return L + ["", f"**HP0-2 overall ({title}): {'PASS' if hp['pass'] else 'FAIL'}**", ""]


def write_md(cells, hp, hp_d, sent, meta, results) -> str:
    L = [f"Generated {meta['date']} (analysis wall clock {meta['wall_s'] / 60:.1f} min). Script SHA-256 "
         f"`{meta['script_sha'][:16]}…`, pre-registration §1 SHA-256 `{meta['prereg_sha'][:16]}…`.", "",
         "Cell format: `hybrid verdict (theory) [≠ if it disagrees] guess lower-bound estimate`. ✓ identifiable, "
         "J joint only, ~ partial, ✗ not identifiable; inconclusive `?` + first letter of the reason (c calibration, "
         "j joint possible, s straddle, S sentinel, n near-threshold).", ""]  # fmt: skip
    L += _hp_lines(hp, "hybrid rule (primary)") + _hp_lines(hp_d, "D-139 rule (secondary)")
    L += ["### Sentinels (continuous fits)", "", "| Sentinel | c true | guess mean ± sd | hybrid verdicts | "
          "MDN calibrated | ABC calibrated |", "|---|---|---|---|---|---|"]  # fmt: skip
    for n, o in sent.items():
        L.append(f"| {n} | {o['c_true']:.3f} | {o['g_mean']:.3f} ± {o['g_sd']:.3f} | {o['hybrid']} | "
                 f"{o['cal_mdn']}/{o['n']} | {o['cal_abc']}/{o['n']} |")  # fmt: skip
    um = sent["s_mid"]["u_minus_true"]
    L += ["", "s_mid, judges' widened upper CI minus truth (min / 5th pct / median): "
          + "; ".join(f"{m} {a:+.3f} / {b:+.3f} / {c:+.3f}" for m, (a, b, c) in um.items()), ""]  # fmt: skip
    for cond, title in (("K", "Condition K (g known)"), ("G", "Condition G (g varies)")):
        for lev in A.LEVELS:
            L += [f"### {title}, {lev} noise", ""]
            for shape in e0b.SHAPES:
                L += [f"**{shape}**", ""] + table(cells, "A", cond, shape, lev) + [""]
    L += ["### Primitive pairs (F summaries, expected noise)", ""]
    for cond in ("K", "G"):
        for shape in e0b.SHAPES:
            L += [f"**Condition {cond}, {shape}**", ""] + table(cells, "P", cond, shape, "expected") + [""]
    L += ["### Sensitivity: generic PCA-16 summary (condition K, expected noise)", ""]
    for shape in e0b.SHAPES:
        L += [f"**{shape}**", ""] + table(cells, "S", "K", shape, "expected", "generic") + [""]
    L += ["### Relations (E0b-R)", ""]
    for lev in A.LEVELS:
        L += [f"**{lev} noise**", ""] + table(cells, "R", "K", "mixed", lev) + [""]
    L += ["### Method health", ""]
    for m in ("MDN", "ABC-reg", "GUESS"):
        rs = [r for r in results if r["method"] == m and not r["key"].startswith("R|")]
        extra = (f"sentinels passed in {sum(r['sentinels_ok'] for r in rs)} / {len(rs)} continuous fits; "
                 if m != "GUESS" else "")  # fmt: skip
        L.append(f"- {m}: {extra}median fit time {np.median([r['seconds'] for r in rs]):.0f} s.")
    return "\n".join(L) + "\n"


def check_sim_freeze() -> None:
    """The analysis refuses to run if the simulation code changed since the v2 simulation freeze."""
    f = Path("reports/p0/_work/e0b_v2_sim_freeze.txt")
    for line in f.read_text().splitlines()[1:]:
        h, path = line.split()
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == h, f"{path} changed since the sim freeze"


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    if WORK == Path("reports/p0/_work/e0b_v2"):
        check_sim_freeze()
    cfgs = A.configs()
    jobs = [(c, m) for c in cfgs for m in ("MDN", "ABC-reg", "GUESS")]
    jobs.sort(key=lambda j: {"MDN": 0, "GUESS": 1, "ABC-reg": 2}[j[1]])
    t0 = time.perf_counter()
    with Pool(workers) as pool:
        results = []
        for i, r in enumerate(pool.imap_unordered(run_one, jobs, chunksize=1)):
            results.append(r)
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(jobs)} fits, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    cells = combine_all(cfgs, results)
    hp = A.hp02(cells)
    hp_d = A.hp02([{**c, "verdict": c["verdict_d139"], "reason": c["reason_d139"]} for c in cells])
    sent = sentinel_report(cfgs, results)
    prereg = PREREG.read_text().split("## 2.")[0]
    meta = {"date": time.strftime("%Y-%m-%d %H:%M"), "wall_s": time.perf_counter() - t0,
            "script_sha": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "prereg_sha": hashlib.sha256(prereg.encode()).hexdigest()}  # fmt: skip
    (OUT / "identifiability_matrix_v2_results.json").write_text(
        json.dumps(
            {"meta": meta, "hp02": hp, "hp02_d139": hp_d, "sentinels": sent, "cells": cells, "fits": results},
            default=float,
        )  # fmt: skip
    )
    cols = ["part", "cond", "shape", "row", "sensor", "level", "summary", "var", "theory_col", "theory", "verdict",
            "reason", "agreement", "verdict_d139", "g", "g_chosen", "c_mdn", "c_abc", "cal_mdn", "cal_abc"]  # fmt: skip
    with open(OUT / "identifiability_matrix_v2_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for c in cells:
            fmt = "{:.3f} [{:.3f}, {:.3f}]"
            w.writerow({**c, "g": fmt.format(*c["g"][:3]), "c_mdn": fmt.format(*c["c_mdn"][:3]),
                        "c_abc": fmt.format(*c["c_abc"][:3])})  # fmt: skip
    (OUT / "identifiability_matrix_v2_results.md").write_text(write_md(cells, hp, hp_d, sent, meta, results))
    print(json.dumps({"hybrid": {k: v for k, v in hp.items() if k != "b"},
                      "d139": {k: v for k, v in hp_d.items() if k != "b"}}, indent=1, default=float))  # fmt: skip


if __name__ == "__main__":
    assert math.isclose(SENT["s_pos"]["c"], 0.9174, abs_tol=1e-3)
    main()
