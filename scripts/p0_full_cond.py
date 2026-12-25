"""E0c-1: the full-conditional joint rule (D-154 B). Pre-registration: reports/p0/full_cond.md §1.

Part K: known answers (round 3, P10, P11, P12, new P13 and P14); marginal and full-conditional guesses, robust=True.
Part S: the 240 E0b-T fits × 3 sentinel draws; stored robust marginals (E0c-0) + new full conditionals.
Part N: controls inside the T1 E0b-T fits: unobserved sentinels, and synthetic 3-way joint sentinels (0.90, 0.70).
Part R: resplits: T1 fits refitted on 3 new train/test splits with new seeds, scored under all three rules.
Part E: frozen studies re-scored with stored default marginals + default full conditionals (descriptive).

Run from the repo root, one part per process (parts are independent and are saved separately):
  OMP_NUM_THREADS=1 PYTHONPATH=src:scripts .venv/bin/python scripts/p0_full_cond.py run K 2
  ... run S 2 | run N 1 | run R 2 | run E 2        then:  ... analyse
"""

from __future__ import annotations

import functools
import hashlib
import itertools
import json
import os
import pickle
import re
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import p0_joint_screen as SC  # patches EV.problems for "joint" and "screen"

from gt.analysis import estimators as E
from gt.analysis import fullcond as F
from gt.analysis import guess as G
from gt.analysis import validation_full as VF

EV, A, V, TA, M, JR = SC.EV, SC.A, SC.V, SC.TA, SC.M, SC.JR
REPORT, OUT = Path("reports/p0/full_cond.md"), Path("reports/p0")
WORK = Path("reports/p0/_work/full_cond")
FREEZE = Path("reports/p0/_work/full_cond_freeze.txt")
NAMES, DRAWS, HI = SC.NAMES, SC.DRAWS, 0.75
LABELS = (("round3", 10), ("joint", 2), ("screen", 1), ("full", 2))
# §1.4 criteria
J1_TOL, J3_MIN = 0.01, 9
T2_MIN = 0.90  # share of certificates (held in any resplit) that hold in all three
N2_MIN = 0.95  # share of the 0.90 joint controls certified
SIG90, SIG70 = np.sqrt(1 / 0.90 - 1), np.sqrt(1 / 0.70 - 1)

_PREV = EV.problems


@functools.cache
def _full_problems():
    return [VF.MultiWay(), VF.Nonlinear()]


EV.ROUND["full"] = {**EV.ROUND["round3"], "seed_offset": 7_000_000}


@functools.cache
def _problems(label):
    """Exact truths are slow to integrate (P8 ≈ 2 min), so each problem list is built once and cached on disk."""
    pf = WORK / f"problems_{label}.pkl"
    if pf.exists():
        return pickle.loads(pf.read_bytes())
    probs = _full_problems() if label == "full" else _PREV(label)
    WORK.mkdir(parents=True, exist_ok=True)
    tmp = pf.with_suffix(f".tmp{os.getpid()}")
    tmp.write_bytes(pickle.dumps(probs))
    tmp.rename(pf)
    return probs


EV.problems = _problems


def _real(names):
    return [i for i, n in enumerate(names) if n not in NAMES]


# ------------------------------------------------------------------ jobs
def k_one(args):
    label, pi, rep = args
    EV.CFG = EV.ROUND[label]
    prob, Ytr, Ttr, Yte, Tte = JR._r3_data(pi, rep, label)
    seed = rep + EV.ROUND[label]["seed_offset"]
    out = {"label": label, "problem": prob.name, "rep": rep}
    if label == "full":
        out["judges"] = {e: EV.run_one((pi, e, rep, label)) for e in ("MDN", "ABC-reg")}
    if prob.categorical:
        g = G.GuessTest(categorical=True, prior_p=prob.prior_p, seed=seed, robust=True).fit(Ytr, Ttr)
        out["g"], out["full"] = [list(x) for x in g.score(Yte, Tte, seed=rep).c], [None]
        return out
    lo, hi = prob.bounds
    fm = prob.formulas() if hasattr(prob, "formulas") else None
    g = G.GuessTest(prob.prior_var, lo, hi, formulas=fm, seed=seed, robust=True).fit(Ytr, Ttr).score(Yte, Tte, seed=rep)
    D = len(prob.var_names)
    out["g"] = [list(x) for x in g.c]
    out["full"] = [
        None if (r := F.full_conditional(Ytr, Ttr, Yte, Tte, j, range(D), prob.prior_var, lo, hi, seed=seed,
                                         formulas=fm)) is None else list(r)
        for j in range(D)
    ]  # fmt: skip
    return out


def _fit_data(c, draw):
    Y, T, vars_, fm = SC.data_draw(c, draw)
    n = len(T) - V.N_TEST
    lo, hi = V._bounds(vars_)
    pv = np.array([v.prior_var for v in vars_])
    seed = zlib.crc32(("v2|" + A.key(c) + "GUESS").encode()) % (2**31)
    return Y[:n], T[:n], Y[n:], T[n:], pv, lo, hi, fm, seed, [v.name for v in vars_]


def s_one(args):
    """Full conditionals of one E0b-T fit where the marginal is uncertified. orig also under default (Part E)."""
    c, cond, draw, gs = args
    JR._use("T", cond)
    Ytr, Ttr, Yte, Tte, pv, lo, hi, fm, seed, names = _fit_data(c, draw)
    real = _real(names)
    out = {"cond": cond, "key": A.key(c), "draw": draw, "names": names}
    # ≈ 18 jobs re-fit the marginals: the rebuilt data must give the stored values
    if zlib.crc32(f"{cond}{draw}{A.key(c)}".encode()) % 40 == 0:
        g = G.GuessTest(pv, lo, hi, formulas=fm, seed=seed, robust=True).fit(Ytr, Ttr).score(Yte, Tte, seed=seed)
        assert [list(x) for x in g.c] == gs["robust"], "stored marginals not reproduced"
        out["checked"] = True
    for m in ("robust", "default") if draw == "orig" else ("robust",):
        out[m] = [None if j not in real or gs[m][j][1] >= HI else
                  list(F.full_conditional(Ytr, Ttr, Yte, Tte, j, real, pv, lo, hi, seed=seed, robust=m == "robust",
                                          formulas=fm)) for j in range(len(names))]  # fmt: skip
    return out


def n_one(args):
    """Null: the unobserved sentinels given every real variable. Joint: two synthetic 3-way sums added to y."""
    c, cond = args
    JR._use("T", cond)
    Ytr, Ttr, Yte, Tte, pv, lo, hi, fm, seed, names = _fit_data(c, "orig")
    real, n = _real(names), len(Ytr)
    out = {"cond": cond, "key": A.key(c), "null": {
        s: list(F.full_conditional(Ytr, Ttr, Yte, Tte, names.index(s), real, pv, lo, hi, seed=seed))
        for s in ("s_null", "s_unull")}}  # fmt: skip
    rng = np.random.default_rng(zlib.crc32(("joint|" + A.key(c)).encode()))
    X = rng.normal(size=(n + len(Yte), 6))
    ys = np.c_[X[:, :3].sum(1) + SIG90 * rng.normal(size=len(X)), X[:, 3:].sum(1) + SIG70 * rng.normal(size=len(X))]
    Y2, T2 = np.c_[np.r_[Ytr, Yte], ys], np.c_[np.r_[Ttr, Tte], X]
    pv2, lo2, hi2 = np.r_[pv, np.ones(6)], np.r_[lo, np.full(6, -np.inf)], np.r_[hi, np.full(6, np.inf)]
    D = len(names)
    known, a = [*real, *range(D, D + 6)], (Y2[:n], T2[:n], Y2[n:], T2[n:])
    out["joint"] = {k: list(F.full_conditional(*a, D + i, known, pv2, lo2, hi2, seed=seed))
                    for k, i in (("0.90", 0), ("0.70", 3))}  # fmt: skip
    return out


def r_one(args):
    """One T1 fit on a new random train/test split with a new seed: marginals, clusters and all conditionals."""
    c, k = args
    JR._use("T", "T1")
    Ytr, Ttr, Yte, Tte, pv, lo, hi, fm, seed0, names = _fit_data(c, "orig")
    Y, T, n = np.r_[Ytr, Yte], np.r_[Ttr, Tte], len(Ytr)
    seed = zlib.crc32(f"resplit{k}|{A.key(c)}".encode()) % (2**31)
    ix = np.random.default_rng(seed).permutation(len(Y))
    a = (Y[ix[:n]], T[ix[:n]], Y[ix[n:]], T[ix[n:]])
    g8, g6, _ = SC._guess(*a, pv, lo, hi, fm, seed, seed, robust=True)
    p8, p6, cache, real = SC._pairs(g8), SC._pairs(g6), {}, _real(names)
    kw = dict(robust=True, cache=cache)
    return {"key": A.key(c), "k": k, "names": names, "g": [list(x) for x in g8.c], "pair8": p8, "pair6": p6,
            "cond8": SC._conds(*a, g8, p8, pv, lo, hi, fm, seed, **kw),
            "cond6": SC._conds(*a, g6, p6, pv, lo, hi, fm, seed, **kw),
            "full": [None if j not in real or g8.c[j][1] >= HI else
                     list(F.full_conditional(*a, j, real, pv, lo, hi, seed=seed, formulas=fm))
                     for j in range(len(names))]}  # fmt: skip


def e_one(args):
    study, key, gs = args
    JR._use(study)
    Ytr, Ttr, Yte, Tte, pv, lo, hi, fm, seed, names = _fit_data(JR._cfg_of(key), "orig")
    real = _real(names)
    return {"study": study, "key": key, "names": names, "full": [
        None if j not in real or gs[j][1] >= HI else
        list(F.full_conditional(Ytr, Ttr, Yte, Tte, j, real, pv, lo, hi, seed=seed, robust=False, formulas=fm))
        for j in range(len(names))]}  # fmt: skip


def _stored(part):
    return pickle.loads((SC.WORK / f"part_{part}.pkl").read_bytes())["res"]


def jobs(part):
    if part == "K":
        return k_one, [(lab, pi, rep) for lab, n in LABELS for pi in range(n) for rep in range(EV.R)]
    if part == "S":
        cf = {A.key(c): c for c in TA.configs()}
        return s_one, [(cf[r["key"]], r["cond"], r["draw"], {m: r[m]["g"] for m in ("robust", "default")})
                       for r in _stored("S")]  # fmt: skip
    if part == "N":
        return n_one, [(c, "T1") for c in TA.configs()]
    if part == "R":
        return r_one, [(c, k) for k in range(3) for c in TA.configs()]
    return e_one, [(r["study"], r["key"], r["g"]) for r in _stored("E")]


# ------------------------------------------------------------------ analysis
def part_k(res):
    st = SC._stored_k()
    for r in _stored("K"):
        if r["label"] == "screen":
            for e, jr in r["judges"].items():
                st[("screen", r["problem"], e, r["rep"])] = jr
    by = {(r["label"], r["problem"], r["rep"]): r for r in res}
    hyb, val = [], []
    for label, _ in LABELS:
        for prob in EV.problems(label):
            truth, jt, ft = VF.marginal_truth(prob), VF.joint_truth(prob), VF.full_truth(prob)
            for j, name in enumerate(prob.var_names):
                verd, wrong, conds, nj = {}, [], [], 0
                for rep in range(EV.R):
                    r = by[(label, prob.name, rep)]
                    js = r.get("judges") or {e: st[(label, prob.name, e, rep)] for e in ("MDN", "ABC-reg")}
                    judges = [{"calibrated": js[e]["vars"][j]["calibrated"], "c": js[e]["vars"][j]["c"],
                               "joint": (js[e]["vars"][j].get("joint") or {}).get("c")}
                              for e in ("MDN", "ABC-reg")]  # fmt: skip
                    v, _ = F.marginal_verdict(r["g"][j], judges)
                    verd[v] = verd.get(v, 0) + 1
                    joint = F.certificate(r["g"][j], r["full"][j]) == "JOINT"
                    nj += joint
                    if v not in (E.INCONCL, truth[j]) or (joint and not jt[j]):
                        wrong.append(rep)
                    if r["full"][j] is not None:
                        conds.append(r["full"][j])
                hyb.append({"label": label, "problem": prob.name, "var": name, "known": truth[j], "joint_true": jt[j],
                            "verdicts": verd, "joint_certified": nj,
                            "definite": EV.R - verd.get(E.INCONCL, 0), "wrong_definite": len(wrong),
                            "wrong_reps": wrong, "null": EV.is_null(prob, j),
                            "stress": EV.is_stress(prob, j)})  # fmt: skip
                if conds and not (prob.name == "P8" and j == 0):  # P8 log m: exact conditional not computed
                    e = np.array([c[0] for c in conds])
                    tol = J1_TOL + 3 * e.std(ddof=1) / np.sqrt(len(e))
                    val.append({"problem": prob.name, "var": name, "true": float(ft[j]), "mean": float(e.mean()),
                                "J1": bool(e.mean() <= ft[j] + tol)})  # fmt: skip
    summ = EV.combined_summary([h for h in hyb if h["label"] == "round3"])
    get = {(h["problem"], h["var"]): h["joint_certified"] for h in hyb}
    power = {f"{p} {v}": get[(p, v)] for p, v in
             [("P2", "log m"), ("P2", "log μ"), ("P10", "B1 knife-edge: a"), ("P10", "B2 low loading: a"),
              ("P10", "B4 corr 0.80: a"),
              ("P12", "C1 mid corr joint: a"), ("P12", "C4 above screen: a")]
             + [("P13", n) for n in EV.problems("full")[0].var_names if not n.startswith("M2")]}  # fmt: skip
    nw = sum(h["wrong_definite"] for h in hyb)
    return {"hybrid": hyb, "validity": val, "summary_round3": summ, "power": power, "J1": all(v["J1"] for v in val),
            "J2": nw == 0, "J2_wrong": nw, "J3": all(n >= J3_MIN for n in power.values()),
            "J4": bool(summ["C1_pass"] and summ["C2_pass"])}  # fmt: skip


RULES = {"D-151": lambda o, f, j: SC._cert(o["g"][j], o["pair8"][j], o["cond8"][j]),
         "screen": lambda o, f, j: SC._cert(o["g"][j], o["pair6"][j], o["cond6"][j]),
         "full": lambda o, f, j: F.certificate(o["g"][j], f[j])}  # fmt: skip


def _stability(groups):
    """groups: [(id, names, [(marginal/pair record, full list) × 3 runs])]. Counts per rule."""
    out = {}
    for rule, fn in RULES.items():
        r = {k: 0 for k in ("variable_fits", "certificates", "joint", "flips", "label_changes", "any", "all",
                            "all_same")} | {"list": []}  # fmt: skip
        for gid, names, runs in groups:
            for j in _real(names):
                ct = [fn(o, f, j) for o, f in runs]
                r["variable_fits"] += 1
                r["certificates"] += sum(map(bool, ct))
                r["joint"] += ct.count("JOINT")
                fl = sum(bool(a) != bool(b) for a, b in itertools.combinations(ct, 2))
                r["flips"] += fl
                r["label_changes"] += sum(a != b for a, b in itertools.combinations(ct, 2))
                r["any"] += any(ct)
                r["all"] += all(ct)
                r["all_same"] += all(ct) and len(set(ct)) == 1
                if fl:
                    r["list"].append((*gid, names[j], ct))
        r["held"] = r["all"] / max(r["any"], 1)
        r["held_same_label"] = r["all_same"] / max(r["any"], 1)
        out[rule] = r
    return out


def part_s(res):
    old = {(r["cond"], r["key"], r["draw"]): r for r in _stored("S")}
    new = {(r["cond"], r["key"], r["draw"]): r for r in res}
    fits = sorted({k[:2] for k in old})
    out = _stability([((c, k), old[(c, k, "orig")]["names"],
                       [(old[(c, k, d)]["robust"], new[(c, k, d)]["robust"]) for d in DRAWS]) for c, k in fits])
    lost = [(c, k, d, names[j]) for (c, k, d), o in old.items() for names in [o["names"]] for j in _real(names)
            if RULES["D-151"](o["robust"], None, j) == "JOINT"
            and not F.certificate(o["robust"]["g"][j], new[(c, k, d)]["robust"][j])]  # fmt: skip
    out.update(lost_from_D151=lost, checked=sum("checked" in r for r in res))
    out["T1"] = out["full"]["flips"] <= out["screen"]["flips"]
    return out


def part_r(res):
    by = {(r["key"], r["k"]): r for r in res}
    keys = sorted({r["key"] for r in res})
    out = _stability([((k,), by[(k, 0)]["names"], [(by[(k, i)], by[(k, i)]["full"]) for i in range(3)]) for k in keys])
    h = {r: out[r]["held"] for r in RULES}
    out["T2"] = h["full"] >= T2_MIN and h["full"] >= h["D-151"] and h["full"] >= h["screen"]
    out["T2_with_same_label"] = out["full"]["held_same_label"] >= T2_MIN
    return out


def part_n(res):
    est = [x[0] for r in res for x in r["null"].values()]
    j9, j7 = ([r["joint"][k] for r in res] for k in ("0.90", "0.70"))
    out = {"n_null": len(est), "max_null_est": float(max(est)), "n_fits": len(res),
           "cert_090": float(np.mean([x[1] >= HI for x in j9])), "cert_070": int(sum(x[1] >= HI for x in j7)),
           "mean_090": float(np.mean([x[0] for x in j9])), "mean_070": float(np.mean([x[0] for x in j7]))}  # fmt: skip
    out["N1"], out["N2"] = max(est) <= 0.10, out["cert_090"] >= N2_MIN and out["cert_070"] == 0
    return out


def _hyb(gv, judges, joint=True):
    """One label per cell: joint if certified, else the marginal verdict (``joint=False``: marginal verdict only)."""
    jl = [{"calibrated": j["calibrated_effective"], "c": j["c"],
           "joint": None if j.get("joint") is None else j["joint"]["c"]} for j in judges]  # fmt: skip
    if "full" not in gv:  # relation fits: one categorical variable, no partners
        return JR._hybrid_d151(gv, judges)
    if joint and F.certificate(gv["g"], gv["full"]) == "JOINT":
        return E.JOINT, ""
    v, why = F.marginal_verdict(gv["g"], jl)
    if v == E.PARTIAL and max(j["c"][2] for j in jl) >= V.PARTIAL_U_MAX:
        return E.INCONCL, "near-threshold"
    return v, why


def _rescore(cfgs, fits, full):
    """Cells under the new rule, each with ``marginal`` (verdict on c(j | y)) and ``joint_shown``."""
    fits2 = []
    for f in fits:
        if f["method"] == "GUESS" and f["key"] in full:
            nm, fc = full[f["key"]]
            f = {**f, "vars": {n: {**v, "full": fc[nm.index(n)]} for n, v in f["vars"].items()}}
        fits2.append(f)
    orig, res = V.hybrid, []
    try:
        for joint in (True, False):
            V.hybrid = functools.partial(_hyb, joint=joint)
            res.append(V.combine_all(cfgs, fits2))
    finally:
        V.hybrid = orig
    return [{**a, "marginal": b["verdict"], "marginal_reason": b["reason"], "joint_shown": a["verdict"] == E.JOINT}
            for a, b in zip(*res, strict=True)]  # fmt: skip


def _why_changed(o, n) -> str:
    if n["verdict"] == E.JOINT:
        return "certificate gained"
    if o["verdict"] == E.JOINT:
        return "certificate lost"
    if "sentinel" in (o["reason"], n["reason"]):
        return "sentinel gate"
    return "guard removed" if o["reason"].startswith("joint possible") else "other"


def part_e(eres, sres):
    e151 = pickle.loads(SC.JR_RAW.read_bytes())["E"]
    c151 = {}
    for r in e151:
        for n, c in r["cond_c"].items():
            c151.setdefault((r["study"], r["cond"]), {})[(r["key"], n)] = c
    out = {"changes": {}, "counts": {}, "n_cells": {}, "cells": {}, "lost_joint": {}, "why": {}}

    def add(study, old, new, tc=""):
        ch, n = JR._diff(old, new, tc)
        out["changes"].setdefault(study, []).extend(ch)
        out["n_cells"][study] = out["n_cells"].get(study, 0) + n
        for lab, cells in (("D-151", old), ("full", new)):
            d = out["counts"].setdefault(study, {}).setdefault(lab, {})
            for c in cells:
                d[c["verdict"]] = d.get(c["verdict"], 0) + 1
        ob = {(A.key(c), c["var"]): c for c in old}
        w = out["why"].setdefault(study, {})
        for c in new:
            o = ob[(A.key(c), c["var"])]
            if o["verdict"] != c["verdict"]:
                k = _why_changed(o, c)
                w[k] = w.get(k, 0) + 1
        keep = ("part", "cond", "shape", "row", "sensor", "level", "summary", "var", "verdict", "reason", "g",
                "marginal", "marginal_reason", "joint_shown")  # fmt: skip
        out["cells"].setdefault(study, []).extend({"timing": tc, **{k: c[k] for k in keep}} for c in new)
        o151 = {(tc, A.key(c), c["var"]): c["verdict"] for c in old}
        held = (E.JOINT, E.IDENT)
        lost = [c for c in new if o151[(tc, A.key(c), c["var"])] == E.JOINT and c["verdict"] not in held]
        out["lost_joint"][study] = out["lost_joint"].get(study, 0) + len(lost)

    v2 = json.loads(JR.V2_JSON.read_text())
    for study, path in (("v2", JR.V2_JSON), ("m12", JR.M12_JSON)):
        JR._use(study)
        d = json.loads(path.read_text())
        full = {r["key"]: (r["names"], r["full"]) for r in eres if r["study"] == study}
        cfgs = ([JR._cfg_of(k) for k in dict.fromkeys(f["key"] for f in d["fits"])] if study == "v2"
                else M.select(v2["cells"])[0])  # fmt: skip
        new = _rescore(cfgs, d["fits"], full)
        add(study, JR._cells(cfgs, d["fits"], c151.get((study, None), {})), new)
    t = json.loads(JR.T_JSON.read_text())
    for cd in TA.CONDS:
        JR._use("T", cd)
        fits = [f for f in t["fits"] if f["cond"] == cd]
        full = {r["key"]: (r["names"], r["default"]) for r in sres if r["cond"] == cd and r["draw"] == "orig"}
        add("T", JR._cells(TA.configs(), fits, c151.get(("T", cd), {})), _rescore(TA.configs(), fits, full), cd)
    return out


# ------------------------------------------------------------------ freeze and main
FROZEN = ["scripts/p0_full_cond.py", "src/gt/analysis/fullcond.py", "src/gt/analysis/validation_full.py",
          "tests/analysis/test_fullcond.py", *[str(SC.WORK / f"part_{p}.pkl") for p in "SKE"],
          *[str(WORK / f"problems_{lab}.pkl") for lab, _ in LABELS],
          *SC.FROZEN_FILES]  # fmt: skip


def prereg_sha():
    s = REPORT.read_text()
    m = re.search(r"^### 1\.\d+ Freeze", s, re.M)
    return hashlib.sha256(s[s.index("## 1. Pre-registration") : m.start()].encode()).hexdigest()


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_freeze():
    FREEZE.write_text("\n".join([f"{prereg_sha()}  PREREG§1", *[f"{_sha(p)}  {p}" for p in FROZEN]]) + "\n")


def check_freeze():
    d = dict(reversed(ln.split("  ", 1)) for ln in FREEZE.read_text().splitlines())
    assert d["PREREG§1"] == prereg_sha(), "pre-registration changed"
    bad = [p for p in FROZEN if d.get(p) != _sha(p)]
    assert not bad, f"freeze mismatch: {bad}"


def main():
    mode = sys.argv[1]
    if mode == "freeze":
        write_freeze()
        return check_freeze()
    check_freeze()
    WORK.mkdir(parents=True, exist_ok=True)
    stamp = {"freeze": _sha(FREEZE), "prereg": prereg_sha()}  # any frozen file changing changes the freeze file
    if mode == "run":
        part, workers, t0 = sys.argv[2], int(sys.argv[3]), time.time()
        fn, js = jobs(part)
        with Pool(workers) as pool:
            res = pool.map(fn, js, chunksize=1)
        (WORK / f"part_{part}.pkl").write_bytes(pickle.dumps({"res": res, **stamp}))
        return print(part, len(res), f"{(time.time() - t0) / 60:.1f} min")
    d = {}
    for p in "KSNRE":
        x = pickle.loads((WORK / f"part_{p}.pkl").read_bytes())
        assert {k: x[k] for k in stamp} == stamp, f"stale part {p}"
        d[p] = x["res"]
    r = {"K": part_k(d["K"]), "S": part_s(d["S"]), "N": part_n(d["N"]), "R": part_r(d["R"])}
    r["E"] = part_e(d["E"], d["S"])
    crit = {**{k: r["K"][k] for k in ("J1", "J2", "J3", "J4")}, "T1": r["S"]["T1"], "T2": r["R"]["T2"],
            "N1": r["N"]["N1"], "N2": r["N"]["N2"]}  # fmt: skip
    r["outcome"] = "ADOPT" if all(crit.values()) else "DO NOT ADOPT"
    r["criteria"], r["meta"] = crit, {**stamp, "date": time.strftime("%Y-%m-%d %H:%M")}
    (OUT / "full_cond_results.json").write_text(json.dumps(r, indent=1, default=float))
    print(r["outcome"], crit)


if __name__ == "__main__":
    main()
