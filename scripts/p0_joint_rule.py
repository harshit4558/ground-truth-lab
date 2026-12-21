"""E0b-J: validate the D-151 joint-only rule (conditional guess) and re-test the robust guess with it (E0b-G3).

Pre-registration: reports/p0/joint_rule.md §1.

Part K (known answers): the round-3 suite (same data and seeds; stored judge results; guess re-run as an integrity
check) and the new P10 "joint regimes" and P11 "narrow partner" problems (fresh replicates, judges + guess).
Conditional guesses are scored against exact conditional contractions (P2, P7, P10, P11).
Part E (frozen studies, descriptive): E0b v2, the M = 12,000 re-run and E0b-T re-scored with the D-151 rule.
Part R (E0b-G3): the E0b-G2 design on fresh sentinel draws ("g3|"), with D-151 certificates.

Run from the repo root:  PYTHONPATH=src:scripts .venv/bin/python scripts/p0_joint_rule.py 7
"""

from __future__ import annotations

import functools
import hashlib
import json
import pickle
import re
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import p0_e0b0_estimator_validation as EV
import p0_e0b_analyse as A
import p0_e0b_timing_analyse as TA
import p0_e0b_v2_analyse as V

from gt.analysis import estimators as E
from gt.analysis import guess as G
from gt.analysis import joint as J
from gt.analysis import sentinels as S
from gt.analysis import validation_joint as VJ

V2_WORK, V2_NTEST = Path("reports/p0/_work/e0b_v2"), 1000
M12_WORK, M12_NTEST = Path("reports/p0/_work/e0b_v2_m12"), 2000
import p0_e0b_v2_m12 as M  # noqa: E402  (its import patches A/V to M12; every job sets its own study below)

REPORT = Path("reports/p0/joint_rule.md")
OUT = Path("reports/p0")
WORK = Path("reports/p0/_work/joint_rule")
FREEZE = Path("reports/p0/_work/joint_rule_freeze.txt")
R3_JSON = Path("reports/p0/estimator_validation_round3.json")
V2_JSON = Path("reports/p0/identifiability_matrix_v2_results.json")
M12_JSON = Path("reports/p0/identifiability_matrix_v2_m12_results.json")
T_JSON = Path("reports/p0/timing_check_results.json")
NAMES = list(V.SENT)
P10_SEED_OFFSET = 5_000_000
# §1.4 criteria
J1_TOL = 0.01  # validity: mean conditional guess ≤ exact conditional c + 0.01 + 3·SE
J3_MIN = 9  # power: of 10 replicates
CATASTROPHIC, K1_MIN_CONFIGS, K2_MAX_CONFIGS = -0.10, 2, 1
G4_TOL, G4_MIN_FRAC, G4_CERT_DROP = 0.02, 0.98, 0.01

_ORIG_PROBLEMS = EV.problems
E0BG_RAW = Path("reports/p0/_work/guess_robust/raw.pkl")


@functools.cache
def _joint_problems() -> list:
    return [VJ.JointRegimes(), VJ.NarrowPartner()]


def _problems(label):
    return _joint_problems() if label == "joint" else _ORIG_PROBLEMS(label)


EV.problems = _problems  # module level, so spawned workers are patched too
EV.ROUND["joint"] = {**EV.ROUND["round3"], "seed_offset": P10_SEED_OFFSET}


def _use(study: str, cond: str | None = None) -> None:
    """Point the frozen analysis modules at one study's data."""
    if study == "T":
        TA._patch(cond, TA.CFG)
        return
    w, n = {"v2": (V2_WORK, V2_NTEST), "m12": (M12_WORK, M12_NTEST)}[study]
    if A.WORK != w or V.WORK != w:
        A.WORK = V.WORK = w
        A._CACHE.clear()
    A.N_TEST = V.N_TEST = n


def _norm(x):
    return json.loads(json.dumps(x, default=float))


# ================================================================== Part K: known answers
def _r3_data(pi: int, rep: int, label: str):
    prob = EV.problems(label)[pi]
    rng = np.random.default_rng(10_000 * pi + rep + EV.ROUND[label]["seed_offset"])
    T, Y = prob.simulate(EV.M_TRAIN + EV.M_TEST, rng)
    n = EV.M_TRAIN
    return prob, Y[:n], T[:n], Y[n:], T[n:]


def k_one(args) -> dict:
    """Guess (+ conditional guesses) for one (problem, replicate); judges too for P10."""
    pi, rep, label = args
    EV.CFG = EV.ROUND[label]
    prob, Ytr, Ttr, Yte, Tte = _r3_data(pi, rep, label)
    rep_seed = rep + EV.ROUND[label]["seed_offset"]
    out = {"label": label, "problem": prob.name, "rep": rep}
    if label == "joint":
        out["judges"] = {e: EV.run_one((pi, e, rep, label)) for e in ("MDN", "ABC-reg")}
    gr = EV.run_guess(prob, Ytr, Ttr, Yte, Tte, rep, rep_seed, time.perf_counter())
    out["guess"] = gr
    if prob.categorical:
        return out
    lo, hi = prob.bounds
    fm = prob.formulas() if hasattr(prob, "formulas") else None
    cond, cond_exact = {}, {}
    for j, gv in enumerate(gr["vars"]):
        if J.needs_conditional(gv["c"], gv["pair"]):  # verdict route: the guess's own cluster partners
            cond[j] = J.conditional_guess(Ytr, Ttr, Yte, Tte, j, gv["pair"]["members"][1:], prob.prior_var, lo, hi,
                                          seed=rep_seed, formulas=fm)  # fmt: skip
    for j, (_, partners) in VJ.cond_truth(prob).items():  # validity route: the exact partners
        cond_exact[j] = J.conditional_guess(
            Ytr, Ttr, Yte, Tte, j, partners, prob.prior_var, lo, hi, seed=rep_seed, formulas=fm
        )
    out["cond"], out["cond_exact"] = cond, cond_exact
    return out


def part_k(res: list[dict]) -> dict:
    r3 = json.loads(R3_JSON.read_text())
    stored = {(r["problem"], r["estimator"], r["rep"]): r for r in r3["results"]}
    mismatch, hyb, val = [], [], []
    by = {(r["label"], r["problem"], r["rep"]): r for r in res}
    for label in ("round3", "joint"):
        for prob in EV.problems(label):
            truth = (
                [(v,) for v in prob.truth["verdict"]]
                if prob.categorical
                else [VJ.acceptable(prob, j) for j in range(len(prob.var_names))]
            )
            ct = {} if prob.categorical else VJ.cond_truth(prob)
            for j, name in enumerate(prob.var_names):
                verd, verd_old, n_def, wrong, n_pair = {}, {}, 0, [], 0
                conds = []
                for rep in range(EV.R):
                    r = by[(label, prob.name, rep)]
                    gv = r["guess"]["vars"][j]
                    if label == "round3":
                        sg = stored[(prob.name, "GUESS", rep)]["vars"][j]
                        if _norm(gv["c"]) != sg["c"] or _norm((gv["pair"] or {}).get("c")) != (sg["pair"] or {}).get(
                            "c"
                        ):
                            mismatch.append(f"{prob.name} {name} rep {rep}")
                        jr = {e: stored[(prob.name, e, rep)] for e in ("MDN", "ABC-reg")}
                    else:
                        jr = r["judges"]
                    judges = [{"calibrated": jr[e]["vars"][j]["calibrated"], "c": jr[e]["vars"][j]["c"],
                               "joint": (jr[e]["vars"][j].get("joint") or {}).get("c")}
                              for e in ("MDN", "ABC-reg")]  # fmt: skip
                    cnd = r.get("cond", {}).get(j)
                    n_pair += gv["pair"] is not None
                    v, _ = J.hybrid_verdict_d151(gv["c"], gv["pair"], None if cnd is None else cnd[0], judges)
                    vo, _ = G.hybrid_verdict(gv["c"], gv["pair"], judges)
                    verd[v] = verd.get(v, 0) + 1
                    verd_old[vo] = verd_old.get(vo, 0) + 1
                    if v != E.INCONCL:
                        n_def += 1
                        if v not in truth[j]:
                            wrong.append(rep)
                    if j in r.get("cond_exact", {}):
                        conds.append(r["cond_exact"][j][0])
                hyb.append({"label": label, "problem": prob.name, "var": name, "definite": n_def,
                            "wrong_definite": len(wrong), "wrong_reps": wrong, "null": EV.is_null(prob, j),
                            "stress": EV.is_stress(prob, j), "known": "/".join(truth[j]), "verdicts": verd,
                            "cluster_formed": n_pair,
                            "verdicts_old_rule": verd_old})  # fmt: skip
                if conds:
                    est = np.array([c[0] for c in conds])
                    se = est.std(ddof=1) / np.sqrt(len(est))
                    val.append({"problem": prob.name, "var": name, "cond_true": ct[j][0], "mean": float(est.mean()),
                                "sd": float(est.std()), "lo_le_true": int(sum(c[1] <= ct[j][0] + 0.01 for c in conds)),
                                "J1": bool(est.mean() <= ct[j][0] + J1_TOL + 3 * se)})  # fmt: skip
    r3h = [h for h in hyb if h["label"] == "round3"]
    summ = EV.combined_summary(r3h)
    get = {(h["problem"], h["var"]): h for h in hyb}
    power = {
        "P2 log m": get[("P2", "log m")]["verdicts"].get(E.JOINT, 0),
        "P2 log μ": get[("P2", "log μ")]["verdicts"].get(E.JOINT, 0),
        "P10 B1 a": get[("P10", "B1 knife-edge: a")]["verdicts"].get(E.JOINT, 0),
        "P10 B2 a": get[("P10", "B2 low loading: a")]["verdicts"].get(E.JOINT, 0),
        "P10 B1 b": get[("P10", "B1 knife-edge: b")]["verdicts"].get(E.IDENT, 0),
        "P10 B2 b": get[("P10", "B2 low loading: b")]["verdicts"].get(E.IDENT, 0),
        "P10 B3 b": get[("P10", "B3 cond 0.70: b")]["verdicts"].get(E.IDENT, 0),
        "P11 log a": get[("P11", "log a (wide)")]["verdicts"].get(E.IDENT, 0),
    }
    wrong_all = sum(h["wrong_definite"] for h in hyb)
    out = {
        "integrity_mismatch": mismatch, "validity": val, "hybrid": hyb, "summary_round3": summ, "power": power,
        "J1": all(v["J1"] for v in val), "J2": wrong_all == 0, "J2_wrong": wrong_all,
        "J3": all(n >= J3_MIN for n in power.values()), "J4": bool(summ["C1_pass"] and summ["C2_pass"]),
    }  # fmt: skip
    out["rule_ok"] = out["J1"] and out["J2"] and out["J3"] and out["J4"]
    return out


# ================================================================== Part E: frozen studies re-scored (descriptive)
def _cfg_of(key: str) -> dict:
    p = key.split("|")
    c = dict(part=p[0], cond=p[1], shape=p[2], row=p[3], sensor=p[4], level=p[5], summary=p[6])
    if p[7]:
        c["var"] = p[7]
    assert A.key(c) == key, (key, A.key(c))
    return c


def e_one(args) -> dict:
    """Conditional guesses for every GUESS variable of one frozen fit where the D-151 rule needs one."""
    study, cond, key, gvars = args
    _use(study, cond)
    c = _cfg_of(key)
    Y, T, vars_, fm = V.data_for(c)
    names = [v.name for v in vars_]
    n = len(T) - V.N_TEST
    lo, hi = V._bounds(vars_)
    pv = np.array([v.prior_var for v in vars_])
    seed = zlib.crc32(("v2|" + key + "GUESS").encode()) % (2**31)
    out = {}
    for name, gv in gvars.items():
        if J.needs_conditional(gv["g"], gv["pair"]):
            j = names.index(name)
            partners = [names.index(m) for m in gv["pair"]["members"][1:]]
            out[name] = J.conditional_guess(
                Y[:n], T[:n], Y[n:], T[n:], j, partners, pv, lo, hi, seed=seed, formulas=fm
            )[0]
    return {"study": study, "cond": cond, "key": key, "cond_c": out}


def _hybrid_d151(gv, judges):
    pair = None if gv["pair"] is None else {"c": gv["pair"]["c"], "w": gv["pair"]["w"]}
    jl = [{"calibrated": j["calibrated_effective"], "c": j["c"],
           "joint": None if j.get("joint") is None else j["joint"]["c"]} for j in judges]  # fmt: skip
    v, why = J.hybrid_verdict_d151(gv["g"], pair, gv.get("cond"), jl, V.HI)
    if v == E.PARTIAL and max(j["c"][2] for j in jl) >= V.PARTIAL_U_MAX:
        return E.INCONCL, "near-threshold"
    return v, why


def _cells(cfgs, fits, conds=None):
    """V.combine_all with the frozen rule (conds None) or the D-151 rule (conds: {(key, var): cond c})."""
    if conds is None:
        return V.combine_all(cfgs, fits)
    fits2 = []
    for f in fits:
        if f["method"] == "GUESS":
            f = {**f, "vars": {n: {**v, "cond": conds.get((f["key"], n))} for n, v in f["vars"].items()}}
        fits2.append(f)
    orig = V.hybrid
    V.hybrid = _hybrid_d151
    try:
        return V.combine_all(cfgs, fits2)
    finally:
        V.hybrid = orig


def _cid(c) -> tuple:
    return (c.get("tcond", ""), A.key(c), c["var"])


def _diff(old, new, tcond="") -> tuple[list, int]:
    o = {(tcond, A.key(c), c["var"]): c for c in old}
    ch = []
    for c in new:
        k = (tcond, A.key(c), c["var"])
        if o[k]["verdict"] != c["verdict"]:
            ch.append({"study_cond": tcond, "key": A.key(c), "var": c["var"], "old": o[k]["verdict"],
                       "new": c["verdict"], "reason": c["reason"], "g": c["g"],
                       "pair": (c.get("g_pair") or {}).get("c"), "w": (c.get("g_pair") or {}).get("w")})  # fmt: skip
    return ch, len(new)


def e_jobs() -> list:
    jobs = []
    for study, path in (("v2", V2_JSON), ("m12", M12_JSON), ("T", T_JSON)):
        for f in json.loads(path.read_text())["fits"]:
            if f["method"] != "GUESS" or not any(J.needs_conditional(v["g"], v["pair"]) for v in f["vars"].values()):
                continue
            jobs.append(
                (study, f.get("cond"), f["key"], {n: {"g": v["g"], "pair": v["pair"]} for n, v in f["vars"].items()})
            )
    return jobs


def part_e(eres: list[dict]) -> dict:
    conds = {}
    for r in eres:
        for n, c in r["cond_c"].items():
            conds[(r["study"], r["cond"], r["key"], n)] = c

    def cmap(study, cond):
        return {(k, n): c for (s, cd, k, n), c in conds.items() if s == study and cd == cond}

    out = {"integrity_mismatch": [], "changes": {}, "n_cells": {}, "cond_values": []}
    for (s, cd, k, n), c in sorted(conds.items(), key=lambda x: str(x[0])):
        out["cond_values"].append({"study": s, "cond": cd, "key": k, "var": n, "cond_c": c})
    # E0b v2 (frozen cells) and M = 12,000 (merged as frozen; re-run selection unchanged)
    _use("v2")
    v2 = json.loads(V2_JSON.read_text())
    cfgs = [_cfg_of(k) for k in dict.fromkeys(f["key"] for f in v2["fits"])]
    old_v2 = _cells(cfgs, v2["fits"])
    fz = {(A.key(c), c["var"]): c["verdict"] for c in v2["cells"]}
    out["integrity_mismatch"] += [
        f"v2 {A.key(c)} {c['var']}" for c in old_v2 if fz[(A.key(c), c["var"])] != c["verdict"]
    ]
    new_v2 = _cells(cfgs, v2["fits"], cmap("v2", None))
    out["changes"]["v2"], out["n_cells"]["v2"] = _diff(old_v2, new_v2)
    m12 = json.loads(M12_JSON.read_text())
    mcfgs, inc_ids, all_ids = M.select(v2["cells"])
    old_m = _cells(mcfgs, m12["fits"])
    fzm = {(A.key(c), c["var"]): c["verdict"] for c in m12["new_cells"]}
    out["integrity_mismatch"] += [
        f"m12 {A.key(c)} {c['var']}" for c in old_m if fzm[(A.key(c), c["var"])] != c["verdict"]
    ]
    new_m = _cells(mcfgs, m12["fits"], cmap("m12", None))
    out["changes"]["m12"], out["n_cells"]["m12"] = _diff(old_m, new_m)
    hp = {}
    for lab, first, rer in (("frozen rule", v2["cells"], old_m), ("D-151", new_v2, new_m)):
        for rule, ids in (("i", (inc_ids, all_ids)), ("ii", (all_ids,))):
            merged, _ = M.merge(first, rer, *ids)
            h = A.hp02(merged)
            hp[f"{lab}, rule {rule}"] = {"n_definite": h["n_definite"], "n_cells": h["n_cells"],
                                          "a_pass": h["a_pass"], "b_pass": h["b_pass"],
                                          "b_lenient": {k: v["lenient"] for k, v in h["b"].items()},
                                          "joint": sum(c["verdict"] == E.JOINT for c in M.hp_set(merged))}  # fmt: skip
    fzh = {"i": m12["hp02"], "ii": m12["hp02_rule_ii"]}
    for rule in ("i", "ii"):  # the frozen rule must reproduce the frozen M12 HP0-2 counts
        h0, fh = hp[f"frozen rule, rule {rule}"], fzh[rule]
        if any(h0[f] != fh[f] for f in ("n_definite", "n_cells", "a_pass", "b_pass")):
            out["integrity_mismatch"].append(f"m12 hp02 rule {rule}")
    out["hp02_m12"] = hp
    # E0b-T
    t = json.loads(T_JSON.read_text())
    out["changes"]["T"], out["n_cells"]["T"] = [], 0
    for cd in TA.CONDS:
        _use("T", cd)
        fits = [f for f in t["fits"] if f["cond"] == cd]
        old_t = _cells(TA.configs(), fits)
        fzt = {(A.key(c), c["var"]): c["verdict"] for c in t["cells"][cd]}
        out["integrity_mismatch"] += [f"T {cd} {A.key(c)} {c['var']}" for c in old_t
                                      if fzt[(A.key(c), c["var"])] != c["verdict"]]  # fmt: skip
        ch, n = _diff(old_t, _cells(TA.configs(), fits, cmap("T", cd)), cd)
        out["changes"]["T"] += ch
        out["n_cells"]["T"] += n
    return out


# ================================================================== Part R: robust re-test (E0b-G3)
def data_g3(c: dict, redraw: bool = True):
    Y, T, vars_, fm = V.data_for(c)
    if not redraw:
        return Y, T, vars_, fm
    assert [v.name for v in vars_][-4:] == NAMES
    Y, T = Y.copy(), T.copy()
    rng = np.random.default_rng(zlib.crc32(("g3|" + A.key(c)).encode()))
    n = len(T)
    Snew = np.c_[rng.normal(size=(n, 2)), rng.uniform(-1, 1, size=(n, 2))]
    T[:, -4:] = Snew
    Y[:, -2] = Snew[:, 0] + V.S_SIGMA * rng.normal(size=n)
    Y[:, -1] = Snew[:, 3] + V.S_SIGMA * rng.normal(size=n)
    return Y, T, vars_, fm


def r_one(args) -> dict:
    c, cond, redraw = args
    _use("T", cond)
    Y, T, vars_, fm = data_g3(c, redraw)
    Y0, T0 = V.data_for(c)[:2]
    k = Y.shape[1] - 2
    assert np.array_equal(Y[:, :k], Y0[:, :k]) and np.array_equal(T[:, :-4], T0[:, :-4])
    if redraw:
        assert not np.array_equal(T[:, -4:], T0[:, -4:])
    n = len(T) - TA.CFG["n_test"]
    seed = zlib.crc32(("v2|" + A.key(c) + "GUESS").encode()) % (2**31)
    lo, hi = V._bounds(vars_)
    pv = np.array([v.prior_var for v in vars_])
    names = [v.name for v in vars_]
    te = slice(n, None)
    ideal = S.ideal_c({s: T[te, names.index(s)] for s in NAMES}, Y[te, -2], Y[te, -1], V.S_SIGMA)
    out = {"cond": cond, "key": A.key(c), "ideal": ideal, "redraw": redraw}
    for rob in (False, True):
        g = G.GuessTest(pv, lo, hi, formulas=fm, seed=seed, robust=rob).fit(Y[:n], T[:n]).score(Y[te], T[te], seed=seed)
        vs = {}
        for j, name in enumerate(names):
            p = g.pairs[j]
            pair = None if p is None else {"c": list(p["c"]), "w": p["w"], "members": p["members"]}
            cnd = None
            if redraw and pair is not None and g.c[j][1] < 0.75:  # also below the pair bar, for _best_lo (rev. 17)
                cnd = list(J.conditional_guess(Y[:n], T[:n], Y[te], T[te], j, p["members"][1:], pv, lo, hi,
                                               seed=seed, robust=rob, formulas=fm)[0])  # fmt: skip
            vs[name] = {"g": list(g.c[j]), "chosen": g.chosen[j], "pair": pair, "cond": cnd}
        out["robust" if rob else "default"] = vs
    return out


def _cert_lo(gv) -> float | None:
    """D-151 certifying routes: IDENT (marginal lower ≥ 0.75) or JOINT (pair and conditional lower ≥ 0.75)."""
    los = [gv["g"][1]] if gv["g"][1] >= 0.75 else []
    p, cd = gv.get("pair"), gv.get("cond")
    if p is not None and cd is not None and p["c"][1] >= 0.75 and cd[1] >= 0.75:
        los.append(min(p["c"][1], cd[1]))
    return max(los) if los else None


def _best_lo(gv) -> float:
    los = [gv["g"][1]]
    p, cd = gv.get("pair"), gv.get("cond")
    if p is not None and cd is not None:
        los.append(min(p["c"][1], cd[1]))
    return max(los)


def r_integrity(res0: list[dict]) -> list[str]:
    """Original sentinels: default = frozen E0b-T guess; robust = E0b-G robust guess (g, pair c, chosen)."""
    fz = json.loads(T_JSON.read_text())
    ref_d = {(x["cond"], x["key"]): x["vars"] for x in fz["fits"] if x["method"] == "GUESS"}
    ref_r = {(r["cond"], r["robust"]["key"]): _norm(r["robust"]["vars"])
             for r in pickle.loads(E0BG_RAW.read_bytes())["E"]}  # fmt: skip
    assert len(res0) == len(ref_d) == len(ref_r) == 240
    assert {(r["cond"], r["key"]) for r in res0} == set(ref_d) == set(ref_r)
    bad = []
    for r in res0:
        for m, ref in (("default", ref_d), ("robust", ref_r)):
            rf = ref[(r["cond"], r["key"])]
            for n, v in r[m].items():
                if (_norm(v["g"]) != rf[n]["g"] or v["chosen"] != rf[n]["chosen"]
                        or _norm((v["pair"] or {}).get("c")) != (rf[n]["pair"] or {}).get("c")):  # fmt: skip
                    bad.append(f"{m} {r['cond']} {r['key']} {n}")
    return bad


def part_r(res: list[dict]) -> dict:
    fits, real = [], []
    for r in res:
        row = {"cond": r["cond"], "key": r["key"]}
        for m in ("default", "robust"):
            ge = {s: r[m][s]["g"][0] for s in NAMES}
            row[f"gap_{m}"] = {s: ge[s] - r["ideal"][s] for s in NAMES}
            row[f"worst_{m}"] = S.worst_gap(ge, r["ideal"])
            row[f"ok_{m}"] = S.sentinels_ok(ge, r["ideal"])
        fits.append(row)
        for name, gd in r["default"].items():
            if name in NAMES:
                continue
            gr = r["robust"][name]
            cd, cr = _cert_lo(gd), _cert_lo(gr)
            real.append({"cond": r["cond"], "key": r["key"], "var": name, "default": gd["g"], "robust": gr["g"],
                         "d": gr["g"][0] - gd["g"][0], "cert_default": cd is not None, "cert_robust": cr is not None,
                         "lost": bool(cd is not None and cr is None and _best_lo(gr) < cd - G4_CERT_DROP),
                         "cond_default": gd["cond"], "cond_robust": gr["cond"],
                         "pair_default": (gd["pair"] or {}).get("c"), "pair_robust": (gr["pair"] or {}).get("c"),
                         "chosen": f"{gd['chosen']} → {gr['chosen']}"})  # fmt: skip

    def cfg(fs):
        return sorted({f["key"] for f in fs})

    cat_d = [f for f in fits if f["worst_default"] < CATASTROPHIC]
    cat_r = [f for f in fits if f["worst_robust"] < CATASTROPHIC]
    gate_r = [f for f in fits if not f["ok_robust"]]
    gate_d = [f for f in fits if not f["ok_default"]]
    frac = sum(x["d"] >= -G4_TOL for x in real) / len(real)
    lost = [x for x in real if x["lost"]]
    return {
        "K1": len(cfg(cat_d)) >= K1_MIN_CONFIGS, "K2": not cat_r and len(cfg(gate_r)) <= K2_MAX_CONFIGS,
        "K3": frac >= G4_MIN_FRAC and not lost,
        "configs_catastrophic_default": cfg(cat_d), "n_catastrophic_default": len(cat_d),
        "n_catastrophic_robust": len(cat_r), "configs_gate_fail_robust": cfg(gate_r), "n_gate_fail_robust": len(gate_r),
        "configs_gate_fail_default": cfg(gate_d), "n_gate_fail_default": len(gate_d),
        "worst_robust": min(f["worst_robust"] for f in fits),
        "G4_frac": frac, "G4_n": len(real), "G4_n_cert": sum(x["cert_default"] for x in real), "lost": lost,
        "flips": [x for x in real if x["cert_default"] != x["cert_robust"]],
        "worst": sorted(real, key=lambda x: x["d"])[:10],
        "joint_certs": [x for x in real if x["cond_default"] is not None or x["cond_robust"] is not None],
        "fits_failing": [f for f in fits if not (f["ok_default"] and f["ok_robust"])],
    }  # fmt: skip


# ================================================================== outcome, freeze, report
def outcome(k: dict, e: dict, r_int: list, r: dict) -> dict:
    if k["integrity_mismatch"] or e["integrity_mismatch"] or r_int:
        return {"overall": "INVALID", "rule": None, "robust": None}
    rule = "ADOPT" if k["rule_ok"] else "DO NOT ADOPT"
    if rule != "ADOPT":
        robust = "NOT EVALUATED"
    elif not r["K1"]:
        robust = "NOT INFORMATIVE"
    else:
        robust = "ADOPT" if r["K2"] and r["K3"] else "DO NOT ADOPT"
    return {"overall": f"rule {rule}; robust {robust}", "rule": rule, "robust": robust}


def prereg_text() -> str:
    s = REPORT.read_text()
    m = re.search(r"^### 1\.\d+ Freeze", s, re.M)
    assert m, "Freeze heading not found"
    return s[s.index("## 1. Pre-registration") : m.start()]


FROZEN_FILES = [
    "scripts/p0_joint_rule.py",
    "scripts/p0_joint_rule_dev.py",
    "scripts/p0_e0b0_estimator_validation.py",
    "scripts/p0_e0b_timing_analyse.py",
    "scripts/p0_e0b_v2_analyse.py",
    "scripts/p0_e0b_v2_m12.py",
    "scripts/p0_e0b_analyse.py",
    "src/gt/analysis/joint.py",
    "src/gt/analysis/validation_joint.py",
    "src/gt/analysis/validation_problems.py",
    "src/gt/analysis/guess.py",
    "src/gt/analysis/sentinels.py",
    "src/gt/analysis/e0b.py",
    "src/gt/analysis/noise.py",
    "src/gt/analysis/estimators.py",
    "src/gt/lab/spec.py",
    "src/gt/lab/builder.py",
    "src/gt/lab/runner.py",
    "src/gt/lab/sim.py",
    "src/gt/lab/primitives.py",
    "tests/analysis/test_joint.py",
    "tests/analysis/test_sentinels.py",
    "tests/analysis/test_guess_robust.py",
    str(E0BG_RAW),
    str(R3_JSON),
    str(V2_JSON),
    str(M12_JSON),
    str(T_JSON),
] + [f"{w}/{f}.npz" for w in (V2_WORK, M12_WORK) for f in ("A-G_box", "A-G_cylinder", "A-G_sphere", "A-K_box",
                                                              "A-K_cylinder", "A-K_sphere", "R_mixed")] + [
    f"reports/p0/_work/e0b_timing/{c}/A-K_{s}.npz" for c in TA.CONDS
     for s in ("box", "cylinder", "sphere")]  # fmt: skip


def check_freeze() -> None:
    listed, pre = {}, None
    for ln in FREEZE.read_text().splitlines():
        if not ln.strip() or ln.startswith("#"):
            continue
        m = re.match(r"^([0-9a-f]{64})\s+(\S.*)$", ln)
        assert m, ln
        sha, path = m.groups()
        if path == "PREREG§1":
            pre = sha
            continue
        listed[path] = sha
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha, f"freeze mismatch: {path}"
    missing = [p for p in FROZEN_FILES if p not in listed]
    assert not missing, f"freeze lacks {missing}"
    assert pre == hashlib.sha256(prereg_text().encode()).hexdigest(), "pre-registration §1 changed"


def _c(x) -> str:
    return "–" if x is None else f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"


def write_md(o, k, e, r_int, r, meta) -> str:
    L = ["# E0b-J: D-151 joint-only rule and robust re-test, results", "",
         "> **Scope (S4).** These results describe what is identifiable **in principle**, in the simulator, from the "
         "stated summaries and noise model. They are not evidence that any learned model will learn them.", "",
         f"Generated {meta['date']} (wall clock {meta['wall_s'] / 60:.1f} min). Pre-registration `joint_rule.md` §1 "
         f"(SHA-256 `{meta['prereg_sha'][:16]}…`).", "", f"## Outcome: **{o['overall']}**", "",
         "| Check | Result | Pass |", "|---|---|---|",
         f"| Integrity: round-3 guess re-run | {len(k['integrity_mismatch'])} mismatches | "
         f"{not k['integrity_mismatch']} |",
         f"| Integrity: frozen cells reproduced (v2, M12, E0b-T) | {len(e['integrity_mismatch'])} mismatches | "
         f"{not e['integrity_mismatch']} |",
         f"| Integrity: original sentinels (default = E0b-T, robust = E0b-G) | {len(r_int)} mismatches | {not r_int} |",
         f"| J1 validity (conditional guess ≤ exact + 0.01 + 3·SE) | {sum(v['J1'] for v in k['validity'])}/"
         f"{len(k['validity'])} | {k['J1']} |",
         f"| J2 no wrong definite verdict (round-3 suite + P10 + P11) | {k['J2_wrong']} wrong | {k['J2']} |",
         f"| J3 power (≥ {J3_MIN}/10 each) | {k['power']} | {k['J3']} |",
         f"| J4 round-3 C1 and C2 under D-151 | C1 {k['summary_round3']['C1_pass']}, C2 "
         f"{k['summary_round3']['C2_pass']} | {k['J4']} |",
         f"| K1 positive control (≥ {K1_MIN_CONFIGS} configurations catastrophic, default) | "
         f"{len(r['configs_catastrophic_default'])} ({r['n_catastrophic_default']} fits) | {r['K1']} |",
         f"| K2 repair (robust: 0 catastrophic; ≤ {K2_MAX_CONFIGS} configuration failing the gate) | "
         f"{r['n_catastrophic_robust']}; {len(r['configs_gate_fail_robust'])} | {r['K2']} |",
         f"| K3 no harm (Δ ≥ −0.02 in ≥ 98%; no D-151 certificate lost) | {r['G4_frac']:.2%} of {r['G4_n']}; "
         f"{len(r['lost'])} lost of {r['G4_n_cert']} | {r['K3']} |", "",
         "## Part K: conditional guess validity (exact partners)", "",
         "| Problem | Variable | exact c(j given partners) | mean ± sd | lower ≤ truth + 0.01 (/10) | J1 |",
         "|---|---|---|---|---|---|"]  # fmt: skip
    L += [f"| {v['problem']} | {v['var']} | {v['cond_true']:.3f} | {v['mean']:.3f} ± {v['sd']:.3f} | "
          f"{v['lo_le_true']} | {v['J1']} |" for v in k["validity"]]  # fmt: skip
    L += [
        "",
        "## Part K: hybrid verdicts (D-151 vs loading rule)",
        "",
        "| Problem | Variable | known (D-151) | D-151 verdicts | loading-rule verdicts | wrong | cluster formed |",
        "|---|---|---|---|---|---|---|",
    ]
    L += [f"| {h['problem']} | {h['var']} | {h['known']} | {h['verdicts']} | {h['verdicts_old_rule']} | "
          f"{h['wrong_definite']} | {h['cluster_formed']}/10 |"
          for h in k["hybrid"] if h["problem"] in ("P2", "P7", "P8", "P10", "P11")]  # fmt: skip
    L += ["", "## Part E: frozen studies re-scored with D-151 (descriptive)", ""]
    for st in ("v2", "m12", "T"):
        ch = e["changes"][st]
        L += [
            f"### {st}: {len(ch)} changed cells of {e['n_cells'][st]}",
            "",
            "| Cond | Fit | Variable | frozen | D-151 | reason | pair c | loadings |",
            "|---|---|---|---|---|---|---|---|",
        ]
        L += [f"| {x['study_cond']} | {x['key']} | {x['var']} | {x['old']} | {x['new']} | {x['reason']} | "
              f"{_c(x['pair'])} | {x['w']} |" for x in ch]  # fmt: skip
        L.append("")
    L += [
        "M12 HP0-2 (merged; re-run selection fixed from the frozen first run):",
        "",
        *[f"- {k}: {v}" for k, v in e["hp02_m12"].items()],
        "",
        "### Conditional guesses computed",
        "",
        "| Study | Cond | Fit | Variable | c(j given partners) |",
        "|---|---|---|---|---|",
    ]
    L += [f"| {x['study']} | {x['cond']} | {x['key']} | {x['var']} | {_c(x['cond_c'])} |" for x in e["cond_values"]]
    L += ["", "## Part R: robust re-test on fresh sentinels (E0b-G3)", "",
          f"Default gate failures: {r['n_gate_fail_default']} fits ({', '.join(r['configs_gate_fail_default'])}). "
          f"Robust worst gap: {r['worst_robust']:+.3f}.", "",
          "### Certificate flips", "",
          "| Cond | Fit | Variable | default | robust | cond default | cond robust | chosen |",
          "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    L += [f"| {x['cond']} | {x['key']} | {x['var']} | {_c(x['default'])} | {_c(x['robust'])} | "
          f"{_c(x['cond_default'])} | "
          f"{_c(x['cond_robust'])} | {x['chosen']} |" for x in r["flips"]]  # fmt: skip
    L += [
        "",
        "### Joint candidates (conditional guess computed)",
        "",
        "| Cond | Fit | Variable | cond default | cond robust | cert default | cert robust |",
        "|---|---|---|---|---|---|---|",
    ]
    L += [f"| {x['cond']} | {x['key']} | {x['var']} | {_c(x['cond_default'])} | {_c(x['cond_robust'])} | "
          f"{x['cert_default']} | {x['cert_robust']} |" for x in r["joint_certs"]]  # fmt: skip
    return "\n".join(L) + "\n"


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 6
    study = "--no-freeze" not in sys.argv
    raw = WORK / ("raw.pkl" if study else "raw_nostudy.pkl")
    out_dir = OUT if study else WORK
    pre_sha = hashlib.sha256(prereg_text().encode()).hexdigest()
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if study:
        check_freeze()
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if "--analyse-only" not in sys.argv:
        kj = [(pi, rep, "round3") for pi in range(len(EV.problems("round3"))) for rep in range(EV.R)]
        kj += [(pi, rep, "joint") for pi in range(2) for rep in range(EV.R)]
        rj = [(c, cd, rd) for rd in (False, True) for cd in TA.CONDS for c in TA.configs()]
        with Pool(workers) as pool:
            kres = pool.map(k_one, kj, chunksize=1)
            eres = pool.map(e_one, e_jobs(), chunksize=1)
            rres = pool.map(r_one, rj, chunksize=1)
        raw.write_bytes(pickle.dumps({"study": study, "prereg_sha": pre_sha, "script_sha": script_sha,
                                      "K": kres, "E": eres, "R": rres}))  # fmt: skip
    d = pickle.loads(raw.read_bytes())
    assert d["study"] == study and d["prereg_sha"] == pre_sha and d["script_sha"] == script_sha, "stale raw results"
    k = part_k(d["K"])
    e = part_e(d["E"])
    r_int = r_integrity([x for x in d["R"] if not x["redraw"]])
    r = part_r([x for x in d["R"] if x["redraw"]])
    o = outcome(k, e, r_int, r)
    meta = {"date": time.strftime("%Y-%m-%d %H:%M"), "wall_s": time.perf_counter() - t0, "study": study,
            "prereg_sha": pre_sha, "script_sha": script_sha, **o}  # fmt: skip
    if study:
        check_freeze()
    (out_dir / "joint_rule_results.json").write_text(
        json.dumps({"meta": meta, "K": k, "E": e, "R_integrity": r_int, "R": r}, indent=1, default=float)
    )
    (out_dir / "joint_rule_results.md").write_text(write_md(o, k, e, r_int, r, meta))
    print(o)


if __name__ == "__main__":
    main()
