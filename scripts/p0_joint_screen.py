"""E0c-0: the screened joint rule (D-152 (2)): D-151 with the cluster formed at |residual corr| > 0.6, not 0.8.

Pre-registration: reports/p0/joint_screen.md §1.

Part K (known answers): round-3 suite (stored judges), P10 and P11 (judges stored by E0b-J), new P12 "screen
regimes" (fresh replicates, judges + guess). One `ScreenedGuess` fit per replicate is scored at 0.8 (integrity
against the stored guesses) and at the screen. Conditional guesses are scored against exact values.
Part S (stability, the purpose of the study): the 240 E0b-T fits on three sentinel draws (original, "g3|", "g4|"),
default and robust; certificate flips between draws under D-151 and the screened rule, classified by cause.
Part E (descriptive): E0b v2 and M12 guess fits re-fitted (integrity at 0.8) and re-scored with the screened rule.

Run from the repo root:  PYTHONPATH=src:scripts .venv/bin/python scripts/p0_joint_screen.py 7
"""

from __future__ import annotations

import functools
import hashlib
import itertools
import json
import pickle
import re
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import p0_joint_rule as JR  # noqa: I001  (patches EV.problems for "joint"; imports A, V, TA, M)

from gt.analysis import estimators as E
from gt.analysis import guess as G
from gt.analysis import joint as J
from gt.analysis import sentinels as S
from gt.analysis import validation_screen as VS
from gt.analysis.screen import SCREEN, ScreenedGuess, guard_band, hybrid_verdict_screen

EV, A, V, TA, M = JR.EV, JR.A, JR.V, JR.TA, JR.M

REPORT = Path("reports/p0/joint_screen.md")
OUT = Path("reports/p0")
WORK = Path("reports/p0/_work/joint_screen")
FREEZE = Path("reports/p0/_work/joint_screen_freeze.txt")
JR_RAW = Path("reports/p0/_work/joint_rule/raw.pkl")
NAMES = JR.NAMES
OLD_THR = 0.8
DRAWS = ("orig", "g3", "g4")
P12_SEED_OFFSET = 6_000_000
HI = 0.75
# §1.4 criteria
J1_TOL, J3_MIN = 0.01, 9
S1_MAX = 3  # cluster-caused certificate flips, robust, screened rule, over the 3 draw pairs × 1,920
KNIFE_BAND = 0.05  # S3: partner |corr| within ±0.05 of the cut-off counts as on the knife-edge
F48 = {"cluster gone": 7, "cluster new": 2, "IDENT bar": 4}  # D-151, default, orig vs g3 (reproduction check)

_PREV = JR.EV.problems  # already patched by p0_joint_rule for "joint"


@functools.cache
def _screen_problems() -> list:
    return [VS.ScreenRegimes()]


def _problems(label):
    return _screen_problems() if label == "screen" else _PREV(label)


EV.problems = _problems
EV.ROUND["screen"] = {**EV.ROUND["round3"], "seed_offset": P12_SEED_OFFSET}


def _norm(x):
    return json.loads(json.dumps(x, default=float))


def _pairs(g) -> list:
    return [None if p is None else {"members": [int(m) for m in p["members"]], "c": list(p["c"]), "w": p["w"]}
            for p in g.pairs]  # fmt: skip


def _guess(Ytr, Ttr, Yte, Tte, pv, lo, hi, fm, fit_seed, score_seed, robust=False, cat=False, prior_p=None):
    """One fit, scored at 0.8 and at the screen. Returns (scored at 0.8, scored at the screen, resid corr)."""
    if cat:
        sg = ScreenedGuess(categorical=True, prior_p=prior_p, seed=fit_seed).fit(Ytr, Ttr)
        return sg.score(Yte, Tte, seed=score_seed), None, None
    sg = ScreenedGuess(pv, lo, hi, formulas=fm, seed=fit_seed, robust=robust).fit(Ytr, Ttr)
    g8 = sg.score(Yte, Tte, seed=score_seed)
    g6 = sg.recluster(SCREEN).score(Yte, Tte, seed=score_seed)
    assert all(np.array_equal(a, b) for a, b in zip(g8.c, g6.c, strict=True))
    return g8, g6, sg.resid_corr


def _conds(Ytr, Ttr, Yte, Tte, g, pairs, pv, lo, hi, fm, seed, robust=False, cache=None) -> list:
    """Conditional guess per variable where the rule needs it (marginal lower < 0.75, a cluster exists)."""
    cache = {} if cache is None else cache
    out = []
    for j, p in enumerate(pairs):
        if p is None or g.c[j][1] >= HI:
            out.append(None)
            continue
        key = (j, tuple(p["members"][1:]))
        if key not in cache:
            cache[key] = list(J.conditional_guess(Ytr, Ttr, Yte, Tte, j, p["members"][1:], pv, lo, hi, seed=seed,
                                                  robust=robust, formulas=fm)[0])  # fmt: skip
        out.append(cache[key])
    return out


# ================================================================== Part K: known answers
def k_one(args) -> dict:
    pi, rep, label = args
    EV.CFG = EV.ROUND[label]
    prob, Ytr, Ttr, Yte, Tte = JR._r3_data(pi, rep, label)
    rep_seed = rep + EV.ROUND[label]["seed_offset"]
    out = {"label": label, "problem": prob.name, "rep": rep}
    if label == "screen":
        out["judges"] = {e: EV.run_one((pi, e, rep, label)) for e in ("MDN", "ABC-reg")}
    if prob.categorical:
        g8, _, _ = _guess(Ytr, Ttr, Yte, Tte, None, None, None, None, rep_seed, rep, cat=True, prior_p=prob.prior_p)
        out["g"], out["pair8"] = [list(x) for x in g8.c], [None]
        return out
    lo, hi = prob.bounds
    fm = prob.formulas() if hasattr(prob, "formulas") else None
    g8, g6, rc = _guess(Ytr, Ttr, Yte, Tte, prob.prior_var, lo, hi, fm, rep_seed, rep)
    p8, p6 = _pairs(g8), _pairs(g6)
    cache = {}
    out.update(g=[list(x) for x in g8.c], pair8=p8, pair6=p6, resid_corr=rc.tolist(),
               cond8=_conds(Ytr, Ttr, Yte, Tte, g8, p8, prob.prior_var, lo, hi, fm, rep_seed, cache=cache),
               cond6=_conds(Ytr, Ttr, Yte, Tte, g6, p6, prob.prior_var, lo, hi, fm, rep_seed, cache=cache),
               guard=[guard_band(rc, j) for j in range(len(prob.var_names))])  # fmt: skip
    out["cond_exact"] = {}
    for j, (_, partners) in VS.cond_truth(prob).items():
        key = (j, tuple(partners))
        if key not in cache:
            cache[key] = list(J.conditional_guess(Ytr, Ttr, Yte, Tte, j, partners, prob.prior_var, lo, hi,
                                                  seed=rep_seed, formulas=fm)[0])  # fmt: skip
        out["cond_exact"][j] = cache[key]
    return out


def _stored_k():
    r3 = json.loads(JR.R3_JSON.read_text())
    st = {("round3", r["problem"], r["estimator"], r["rep"]): r for r in r3["results"]}
    for r in pickle.loads(JR_RAW.read_bytes())["K"]:
        if r["label"] == "joint":
            st[("joint", r["problem"], "GUESS", r["rep"])] = _norm(r["guess"])
            st[("joint", r["problem"], "COND", r["rep"])] = {int(j): _norm(list(c[0])) for j, c in r["cond"].items()}
            for e, jr in r["judges"].items():
                st[("joint", r["problem"], e, r["rep"])] = _norm(jr)
    return st


def part_k(res: list[dict]) -> dict:
    st = _stored_k()
    by = {(r["label"], r["problem"], r["rep"]): r for r in res}
    mismatch, hyb, val = [], [], []
    for label in ("round3", "joint", "screen"):
        for prob in EV.problems(label):
            truth = ([(v,) for v in prob.truth["verdict"]] if prob.categorical
                     else [VS.acceptable(prob, j) for j in range(len(prob.var_names))])  # fmt: skip
            truth151 = ([(v,) for v in prob.truth["verdict"]] if prob.categorical
                        else [VS.acceptable_d151(prob, j) for j in range(len(prob.var_names))])  # fmt: skip
            ct = {} if prob.categorical else VS.cond_truth(prob)
            for j, name in enumerate(prob.var_names):
                verd, verd151, wrong, wrong151, n_def, n6, n8, conds, ng = {}, {}, [], [], 0, 0, 0, [], 0
                for rep in range(EV.R):
                    r = by[(label, prob.name, rep)]
                    if label != "screen":  # integrity: the 0.8 scoring must equal the stored guess
                        sg = st[(label, prob.name, "GUESS", rep)]["vars"][j]
                        p8 = r["pair8"][j] if not prob.categorical else None
                        sp = sg.get("pair") or {}
                        bad = _norm(r["g"][j]) != _norm(sg["c"]) or _norm((p8 or {}).get("c")) != _norm(sp.get("c"))
                        bad |= _norm((p8 or {}).get("members")) != _norm(sp.get("members"))
                        if label == "joint" and j in st[(label, prob.name, "COND", rep)]:
                            bad |= _norm(r["cond8"][j]) != st[(label, prob.name, "COND", rep)][j]
                        if bad:
                            mismatch.append(f"{label} {prob.name} {name} rep {rep}")
                        jr = {e: st[(label, prob.name, e, rep)] for e in ("MDN", "ABC-reg")}
                    else:
                        jr = r["judges"]
                    judges = [{"calibrated": jr[e]["vars"][j]["calibrated"], "c": jr[e]["vars"][j]["c"],
                               "joint": (jr[e]["vars"][j].get("joint") or {}).get("c")}
                              for e in ("MDN", "ABC-reg")]  # fmt: skip
                    if prob.categorical:
                        v, _ = G.hybrid_verdict(r["g"][j], None, judges)
                        v151 = v
                    else:
                        p6, p8 = r["pair6"][j], r["pair8"][j]
                        n6 += p6 is not None
                        n8 += p8 is not None
                        ng += bool(r["guard"][j])
                        v, _ = hybrid_verdict_screen(r["g"][j], p6, r["cond6"][j], judges, r["guard"][j])
                        v151, _ = J.hybrid_verdict_d151(r["g"][j], p8, r["cond8"][j], judges)
                    verd[v] = verd.get(v, 0) + 1
                    verd151[v151] = verd151.get(v151, 0) + 1
                    if v != E.INCONCL:
                        n_def += 1
                        if v not in truth[j]:
                            wrong.append(rep)
                    if v151 != E.INCONCL and v151 not in truth151[j]:
                        wrong151.append(rep)
                    if not prob.categorical and j in r["cond_exact"]:
                        conds.append(r["cond_exact"][j])
                hyb.append({"label": label, "problem": prob.name, "var": name, "known": "/".join(truth[j]),
                            "verdicts": verd, "verdicts_d151": verd151, "definite": n_def,
                            "wrong_definite": len(wrong), "wrong_reps": wrong, "wrong_d151": len(wrong151),
                            "null": EV.is_null(prob, j), "stress": EV.is_stress(prob, j),
                            "cluster_screen": n6, "cluster_08": n8, "guard_band": ng,
                            "known_d151": "/".join(truth151[j])})  # fmt: skip
                if conds:
                    est = np.array([c[0] for c in conds])
                    se = est.std(ddof=1) / np.sqrt(len(est))
                    val.append({"problem": prob.name, "var": name, "cond_true": float(ct[j][0]),
                                "mean": float(est.mean()), "sd": float(est.std()),
                                "lo_le_true": int(sum(c[1] <= ct[j][0] + 0.01 for c in conds)),
                                "J1": bool(est.mean() <= ct[j][0] + J1_TOL + 3 * se)})  # fmt: skip
    summ = EV.combined_summary([h for h in hyb if h["label"] == "round3"])
    get = {(h["problem"], h["var"]): h for h in hyb}
    power = {
        "P2 log m": (("P2", "log m"), E.JOINT), "P2 log μ": (("P2", "log μ"), E.JOINT),
        "P10 B1 a": (("P10", "B1 knife-edge: a"), E.JOINT), "P10 B2 a": (("P10", "B2 low loading: a"), E.JOINT),
        "P10 B4 a": (("P10", "B4 corr 0.80: a"), E.JOINT), "P12 C1 a": (("P12", "C1 mid corr joint: a"), E.JOINT),
        "P10 B1 b": (("P10", "B1 knife-edge: b"), E.IDENT), "P10 B2 b": (("P10", "B2 low loading: b"), E.IDENT),
        "P10 B3 b": (("P10", "B3 cond 0.70: b"), E.IDENT), "P11 log a": (("P11", "log a (wide)"), E.IDENT),
    }  # fmt: skip
    power = {k: get[key]["verdicts"].get(v, 0) for k, (key, v) in power.items()}
    wrong_all = sum(h["wrong_definite"] for h in hyb)
    out = {"integrity_mismatch": mismatch, "validity": val, "hybrid": hyb, "summary_round3": summ, "power": power,
           "J1": all(v["J1"] for v in val), "J2": wrong_all == 0, "J2_wrong": wrong_all,
           "J3": all(n >= J3_MIN for n in power.values()),
           "J4": bool(summ["C1_pass"] and summ["C2_pass"])}  # fmt: skip
    out["rule_ok"] = out["J1"] and out["J2"] and out["J3"] and out["J4"]
    return out


# ================================================================== Part S: stability under sentinel redraws
def data_draw(c: dict, draw: str):
    Y, T, vars_, fm = V.data_for(c)
    if draw == "orig":
        return Y, T, vars_, fm
    assert [v.name for v in vars_][-4:] == NAMES
    Y, T = Y.copy(), T.copy()
    rng = np.random.default_rng(zlib.crc32((f"{draw}|" + A.key(c)).encode()))
    n = len(T)
    Snew = np.c_[rng.normal(size=(n, 2)), rng.uniform(-1, 1, size=(n, 2))]
    T[:, -4:] = Snew
    Y[:, -2] = Snew[:, 0] + V.S_SIGMA * rng.normal(size=n)
    Y[:, -1] = Snew[:, 3] + V.S_SIGMA * rng.normal(size=n)
    return Y, T, vars_, fm


def s_one(args) -> dict:
    c, cond, draw = args
    JR._use("T", cond)
    Y, T, vars_, fm = data_draw(c, draw)
    if draw == "g3":  # the same draw as E0b-J Part R
        Yj, Tj = JR.data_g3(c, True)[:2]
        assert np.array_equal(Y, Yj) and np.array_equal(T, Tj)
    n = len(T) - TA.CFG["n_test"]
    seed = zlib.crc32(("v2|" + A.key(c) + "GUESS").encode()) % (2**31)
    lo, hi = V._bounds(vars_)
    pv = np.array([v.prior_var for v in vars_])
    names = [v.name for v in vars_]
    te = slice(n, None)
    ideal = S.ideal_c({s: T[te, names.index(s)] for s in NAMES}, Y[te, -2], Y[te, -1], V.S_SIGMA)
    out = {"cond": cond, "key": A.key(c), "draw": draw, "names": names}
    for rob in (False, True):
        g8, g6, rc = _guess(Y[:n], T[:n], Y[te], T[te], pv, lo, hi, fm, seed, seed, robust=rob)
        p8, p6 = _pairs(g8), _pairs(g6)
        cache = {}
        c8 = _conds(Y[:n], T[:n], Y[te], T[te], g8, p8, pv, lo, hi, fm, seed, robust=rob, cache=cache)
        c6 = _conds(Y[:n], T[:n], Y[te], T[te], g6, p6, pv, lo, hi, fm, seed, robust=rob, cache=cache)
        ge = {s: g8.c[names.index(s)][0] for s in NAMES}
        out["robust" if rob else "default"] = {
            "g": [list(x) for x in g8.c], "chosen": list(g8.chosen), "pair8": p8, "pair6": p6, "cond8": c8,
            "cond6": c6, "resid_corr": rc.tolist(), "gate_ok": bool(S.sentinels_ok(ge, ideal)),
            "worst_gap": float(S.worst_gap(ge, ideal)),
        }  # fmt: skip
    return out


def _cert(g, pair, cond) -> str:
    """'IDENT', 'JOINT' or '' (no certificate) under the D-151 decision with the given cluster."""
    if g[1] >= HI:
        return "IDENT"
    if pair is not None and pair["c"][1] >= HI and cond is not None and cond[1] >= HI:
        return "JOINT"
    return ""


def _cause(a: dict, b: dict) -> str:
    """Why a certificate differs between two draws (a, b: {g, pair, cond, cert})."""
    if max(a["g"][1], b["g"][1]) >= HI:
        return "IDENT bar"
    if (a["pair"] is None) != (b["pair"] is None):
        return "cluster"
    if a["pair"] is not None and (a["pair"]["members"] != b["pair"]["members"]):
        return "cluster"
    if min(a["pair"]["c"][1], b["pair"]["c"][1]) < HI:
        return "pair bar"
    return "cond bar"


def s_integrity(res: list[dict]) -> list[str]:
    """0.8 scoring reproduces stored guesses: marginal, chosen, pair c and members, and conditional guesses.
    orig default = frozen E0b-T (+ E0b-J Part E conditional guesses); orig robust = E0b-G; g3 = E0b-J Part R."""
    fz = json.loads(JR.T_JSON.read_text())
    ref = {("orig", "default", x["cond"], x["key"]): x["vars"] for x in fz["fits"] if x["method"] == "GUESS"}
    for r in pickle.loads(JR.E0BG_RAW.read_bytes())["E"]:
        ref[("orig", "robust", r["cond"], r["robust"]["key"])] = _norm(r["robust"]["vars"])
    jr = pickle.loads(JR_RAW.read_bytes())
    cref = {}
    for r in jr["R"]:
        if r["redraw"]:
            for m in ("default", "robust"):
                ref[("g3", m, r["cond"], r["key"])] = _norm(r[m])
                for n, v in r[m].items():
                    if v["cond"] is not None:
                        cref[("g3", m, r["cond"], r["key"], n)] = _norm(v["cond"])
    for r in jr["E"]:
        if r["study"] == "T":
            for n, c in r["cond_c"].items():
                cref[("orig", "default", r["cond"], r["key"], n)] = _norm(list(c))
    bad, n_cond = [], 0
    for r in res:
        if r["draw"] == "g4":
            continue
        for m in ("default", "robust"):
            rf, x = ref[(r["draw"], m, r["cond"], r["key"])], r[m]
            for j, n in enumerate(r["names"]):
                rp = rf[n]["pair"] or {}
                b = _norm(x["g"][j]) != rf[n]["g"] or x["chosen"][j] != rf[n]["chosen"]
                b |= _norm((x["pair8"][j] or {}).get("c")) != rp.get("c")
                if "members" in rp:
                    b |= _norm((x["pair8"][j] or {}).get("members")) != rp["members"]
                ck = (r["draw"], m, r["cond"], r["key"], n)
                if ck in cref:
                    n_cond += 1
                    b |= _norm(x["cond8"][j]) != cref[ck]
                if b:
                    bad.append(f"{r['draw']} {m} {r['cond']} {r['key']} {n}")
    assert n_cond > 0
    return bad


def part_s(res: list[dict]) -> dict:
    by = {(r["cond"], r["key"], r["draw"]): r for r in res}
    fits = sorted({(r["cond"], r["key"]) for r in res})
    out = {"flips": [], "counts": {}, "gate_fail": [], "joint_certs": {}, "unique_unstable": {},
           "ident_bar_cluster_diff": {}, "gated_flips": {}}  # fmt: skip
    for m in ("default", "robust"):
        for rule, pk, ck in (("D-151", "pair8", "cond8"), ("screen", "pair6", "cond6")):
            tag = f"{m} {rule}"
            cnt, unstable, ibc, gated = {}, set(), 0, 0
            for cond, key in fits:
                rs = {d: by[(cond, key, d)][m] for d in DRAWS}
                names = by[(cond, key, "orig")]["names"]
                gate = all(rs[d]["gate_ok"] for d in DRAWS)
                if m == "robust" and rule == "screen" and not gate:
                    out["gate_fail"].append((cond, key))
                for j, n in enumerate(names):
                    if n in NAMES:
                        continue
                    st = {d: {"g": rs[d]["g"][j], "pair": rs[d][pk][j], "cond": rs[d][ck][j]} for d in DRAWS}
                    for d in DRAWS:
                        st[d]["cert"] = _cert(st[d]["g"], st[d]["pair"], st[d]["cond"])
                        st[d]["gcert"] = st[d]["cert"] if rs[d]["gate_ok"] else ""  # production: gate demotes
                        if st[d]["cert"] == "JOINT":
                            out["joint_certs"][tag] = out["joint_certs"].get(tag, 0) + 1
                    for a, b in itertools.combinations(DRAWS, 2):
                        if bool(st[a]["gcert"]) != bool(st[b]["gcert"]):
                            gated += 1
                        if bool(st[a]["cert"]) == bool(st[b]["cert"]):
                            continue
                        unstable.add((cond, key, n))
                        cause = _cause(st[a], st[b])
                        mem = [None if st[d]["pair"] is None else st[d]["pair"]["members"] for d in (a, b)]
                        if cause == "IDENT bar" and mem[0] != mem[1]:
                            ibc += 1
                        if m == "robust" and not gate:
                            cause += " (gate fail)"
                        cnt[(f"{a}-{b}", cause)] = cnt.get((f"{a}-{b}", cause), 0) + 1
                        rc = [by[(cond, key, d)][m]["resid_corr"][j] for d in (a, b)]
                        part = sorted({k for mm in mem if mm for k in mm[1:]})
                        out["flips"].append({
                            "setting": m, "rule": rule, "pair": f"{a}-{b}", "cond": cond, "key": key, "var": n,
                            "cause": cause, "cert": (st[a]["cert"], st[b]["cert"]),
                            "g_lo": (st[a]["g"][1], st[b]["g"][1]),
                            "corr": {names[k]: (round(rc[0][k], 3), round(rc[1][k], 3)) for k in part},
                            "pair_lo": tuple(None if st[d]["pair"] is None else st[d]["pair"]["c"][1] for d in (a, b)),
                            "cond_lo": tuple(None if st[d]["cond"] is None else st[d]["cond"][1] for d in (a, b)),
                        })  # fmt: skip
            out["counts"][tag] = {f"{k[0]} | {k[1]}": v for k, v in sorted(cnt.items())}
            out["unique_unstable"][tag] = len(unstable)
            out["ident_bar_cluster_diff"][tag] = ibc
            out["gated_flips"][tag] = gated

    def n_cause(tag, causes):
        tot = 0
        for k, v in out["counts"][tag].items():
            if k.split(" | ")[1].split(" (")[0] in causes:
                tot += v
        return tot

    jc = ("cluster", "pair bar", "cond bar")
    tags = [f"{m} {r}" for m in ("default", "robust") for r in ("D-151", "screen")]
    out["n_cluster"] = {t: n_cause(t, ("cluster",)) for t in tags}
    out["n_joint_related"] = {t: n_cause(t, jc) for t in tags}
    f48 = {"cluster gone": 0, "cluster new": 0, "IDENT bar": 0}
    for f in out["flips"]:
        if f["setting"] == "default" and f["rule"] == "D-151" and f["pair"] == "orig-g3":
            if f["cause"] == "IDENT bar":
                f48["IDENT bar"] += 1
            elif f["cause"] == "cluster":
                f48["cluster gone" if f["cert"][0] else "cluster new"] += 1
            else:
                f48[f["cause"]] = f48.get(f["cause"], 0) + 1
    out["F48_reproduced"] = f48 == F48
    out["F48_counts"] = f48
    out["knife_edge"] = _knife(res)
    out["S1"] = (out["n_cluster"]["robust screen"] <= S1_MAX
                 and out["n_cluster"]["robust screen"] <= out["n_cluster"]["robust D-151"])  # fmt: skip
    out["S2"] = out["n_joint_related"]["robust screen"] <= out["n_joint_related"]["robust D-151"]
    out["S3"] = out["knife_edge"]["0.6"] < out["knife_edge"]["0.8"]
    out["guard_flips"] = _guard_flips(res)
    out["corr_hist"] = _corr_hist(res)
    return out


def _guard_flips(res: list[dict]) -> dict:
    """Descriptive (/code-review finding 3): uncertified real variables (marginal lower < 0.75, no certified screened
    cluster) whose guard-band flag differs between two draws, i.e. marginal verdict ↔ inconclusive; robust."""
    by = {(r["cond"], r["key"], r["draw"]): r for r in res}
    n = 0
    for cond, key in sorted({(r["cond"], r["key"]) for r in res}):
        names = by[(cond, key, "orig")]["names"]
        xs = {d: by[(cond, key, d)]["robust"] for d in DRAWS}
        for j, nm in enumerate(names):
            if nm in NAMES:
                continue
            flags = {}
            for d, x in xs.items():
                p = x["pair6"][j]
                if x["g"][j][1] < HI and not (p is not None and p["c"][1] >= HI):
                    flags[d] = guard_band(x["resid_corr"], j)
            n += sum(flags[a] != flags[b] for a, b in itertools.combinations(DRAWS, 2) if a in flags and b in flags)
    return {"robust, 3 draw pairs": n}


def _knife(res: list[dict]) -> dict:
    """S3: (fit, draw, j, k) with j a real variable whose marginal lower CI < 0.75, k another real variable, and
    | |residual corr| − cut-off | < KNIFE_BAND; robust, all draws; at each cut-off (0.5, the guard band's lower edge,
    is descriptive: it moves verdicts between marginal and inconclusive, never a certificate)."""
    out = {"0.5": 0, "0.6": 0, "0.8": 0}
    for r in res:
        x = r["robust"]
        rc = np.abs(np.array(x["resid_corr"]))
        idx = [i for i, n in enumerate(r["names"]) if n not in NAMES]
        for j in idx:
            if x["g"][j][1] >= HI:
                continue
            for k in idx:
                if k == j:
                    continue
                for t in (0.5, 0.6, 0.8):
                    if abs(rc[j, k] - t) < KNIFE_BAND:
                        out[f"{t}"] += 1
    return out


def _corr_hist(res: list[dict]) -> dict:
    """Distribution of |residual corr| between real variables (robust, all draws): where the cut-offs fall."""
    bins = [0, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0001]
    vals = []
    for r in res:
        rc = np.abs(np.array(r["robust"]["resid_corr"]))
        idx = [i for i, n in enumerate(r["names"]) if n not in NAMES]
        vals += [rc[a, b] for a, b in itertools.combinations(idx, 2)]
    h, _ = np.histogram(vals, bins=bins)
    return {f"{bins[i]:.2f}–{min(bins[i + 1], 1):.2f}": int(h[i]) for i in range(len(h))}


# ================================================================== Part E: v2 and M12 re-scored (descriptive)
def e_one(args) -> dict:
    study, key = args
    JR._use(study)
    c = JR._cfg_of(key)
    Y, T, vars_, fm = V.data_for(c)
    n = len(T) - V.N_TEST
    lo, hi = V._bounds(vars_)
    pv = np.array([v.prior_var for v in vars_])
    seed = zlib.crc32(("v2|" + key + "GUESS").encode()) % (2**31)
    g8, g6, rc = _guess(Y[:n], T[:n], Y[n:], T[n:], pv, lo, hi, fm, seed, seed)
    p8, p6 = _pairs(g8), _pairs(g6)
    cache = {}
    c8 = _conds(Y[:n], T[:n], Y[n:], T[n:], g8, p8, pv, lo, hi, fm, seed, cache=cache)
    c6 = _conds(Y[:n], T[:n], Y[n:], T[n:], g6, p6, pv, lo, hi, fm, seed, cache=cache)
    return {"study": study, "key": key, "names": [v.name for v in vars_], "g": [list(x) for x in g8.c],
            "chosen": list(g8.chosen), "pair8": p8, "pair6": p6, "cond8": c8, "cond6": c6,
            "guard": [guard_band(rc, j) for j in range(len(vars_))], "resid_corr": rc.tolist()}  # fmt: skip


def e_jobs() -> list:
    jobs = []
    for study, path in (("v2", JR.V2_JSON), ("m12", JR.M12_JSON)):
        jobs += [
            (study, f["key"])
            for f in json.loads(path.read_text())["fits"]
            if f["method"] == "GUESS" and not f["key"].startswith("R|")
        ]  # E0b-R is categorical: no clusters
    return jobs


def _fits_screen(fits, er: dict) -> list:
    out = []
    for f in fits:
        if f["method"] == "GUESS" and f["key"] in er:  # E0b-R (categorical) fits stay as frozen
            r = er[f["key"]]
            vs = {}
            for j, n in enumerate(r["names"]):
                p6 = r["pair6"][j]
                vs[n] = {**f["vars"][n], "pair": p6, "cond": r["cond6"][j], "guard": r["guard"][j]}
            f = {**f, "vars": vs}
        out.append(f)
    return out


def _hybrid_screen(gv, judges):
    """`JR._hybrid_d151` with the screened cluster and the guard band."""
    pair = None if gv["pair"] is None else {"c": gv["pair"]["c"], "w": gv["pair"]["w"]}
    jl = [{"calibrated": j["calibrated_effective"], "c": j["c"],
           "joint": None if j.get("joint") is None else j["joint"]["c"]} for j in judges]  # fmt: skip
    v, why = hybrid_verdict_screen(gv["g"], pair, gv.get("cond"), jl, bool(gv.get("guard")), V.HI)
    if v == E.PARTIAL and max(j["c"][2] for j in jl) >= V.PARTIAL_U_MAX:
        return E.INCONCL, "near-threshold"
    return v, why


def _cells_screen(cfgs, fits):
    orig = V.hybrid
    V.hybrid = _hybrid_screen
    try:
        return V.combine_all(cfgs, fits)
    finally:
        V.hybrid = orig


def _reasons(old, new) -> dict:
    """Verdict and inconclusive-reason counts under D-151 and the screened rule (power cost, review 20 finding 7)."""
    out = {}
    for lab, cells in (("D-151", old), ("screen", new)):
        d = {}
        for c in cells:
            k = c["verdict"] + (f" ({c['reason']})" if c["verdict"] == E.INCONCL else "")
            d[k] = d.get(k, 0) + 1
        out[lab] = dict(sorted(d.items()))
    return out


def part_e(eres: list[dict], sres: list[dict]) -> dict:
    jr_e = pickle.loads(JR_RAW.read_bytes())["E"]
    conds151 = {(r["study"], r["cond"], r["key"], n): c for r in jr_e for n, c in r["cond_c"].items()}

    def c151(study, cond):
        return {(k, n): c for (s, cd, k, n), c in conds151.items() if s == study and cd == cond}

    out = {"integrity_mismatch": [], "changes": {}, "n_cells": {}, "reasons": {}}
    for study, path in (("v2", JR.V2_JSON), ("m12", JR.M12_JSON)):
        JR._use(study)
        d = json.loads(path.read_text())
        er = {r["key"]: r for r in eres if r["study"] == study}
        for f in d["fits"]:
            if f["method"] != "GUESS" or f["key"].startswith("R|"):
                continue
            r = er[f["key"]]
            for j, n in enumerate(r["names"]):
                fp = f["vars"][n]["pair"] or {}
                b = _norm(r["g"][j]) != f["vars"][n]["g"] or r["chosen"][j] != f["vars"][n]["chosen"]
                b |= _norm((r["pair8"][j] or {}).get("c")) != fp.get("c")
                b |= _norm((r["pair8"][j] or {}).get("members")) != fp.get("members")
                ck = (study, None, f["key"], n)
                if ck in conds151:
                    b |= _norm(r["cond8"][j]) != _norm(list(conds151[ck]))
                if b:
                    out["integrity_mismatch"].append(f"{study} {f['key']} {n}")
        if study == "v2":
            cfgs = [JR._cfg_of(k) for k in dict.fromkeys(f["key"] for f in d["fits"])]
        else:
            v2 = json.loads(JR.V2_JSON.read_text())
            cfgs, inc_ids, all_ids = M.select(v2["cells"])
        old = JR._cells(cfgs, d["fits"], c151(study, None))
        new = _cells_screen(cfgs, _fits_screen(d["fits"], er))
        out["changes"][study], out["n_cells"][study] = JR._diff(old, new)
        out["reasons"][study] = _reasons(old, new)
        if study == "v2":
            v2_151, v2_scr = old, new
        else:
            hp = {}
            for lab, first, rer in (("D-151", v2_151, old), ("screen", v2_scr, new)):
                for rule, ids in (("i", (inc_ids, all_ids)), ("ii", (all_ids,))):
                    merged, _ = M.merge(first, rer, *ids)
                    h = A.hp02(merged)
                    hp[f"{lab}, rule {rule}"] = {"n_definite": h["n_definite"], "n_cells": h["n_cells"],
                                                  "a_pass": h["a_pass"], "b_pass": h["b_pass"],
                                                  "b_len": {a: b["lenient"] for a, b in h["b"].items()}}  # fmt: skip
            out["hp02_m12"] = hp
    # E0b-T, default, original draws (from Part S)
    t = json.loads(JR.T_JSON.read_text())
    sr = {(r["cond"], r["key"]): r for r in sres if r["draw"] == "orig"}
    out["changes"]["T"], out["n_cells"]["T"] = [], 0
    for cd in TA.CONDS:
        JR._use("T", cd)
        fits = [f for f in t["fits"] if f["cond"] == cd]
        er = {}
        for f in fits:
            if f["method"] == "GUESS":
                r = sr[(cd, f["key"])]
                er[f["key"]] = {
                    "names": r["names"],
                    "pair6": r["default"]["pair6"],
                    "cond6": r["default"]["cond6"],
                    "guard": [guard_band(r["default"]["resid_corr"], j) for j in range(len(r["names"]))],
                }
        old = JR._cells(TA.configs(), fits, c151("T", cd))
        new = _cells_screen(TA.configs(), _fits_screen(fits, er))
        ch, n = JR._diff(old, new, cd)
        out["changes"]["T"] += ch
        out["n_cells"]["T"] += n
        for lab, d in _reasons(old, new).items():
            tot = out["reasons"].setdefault("T", {}).setdefault(lab, {})
            for a, b in d.items():
                tot[a] = tot.get(a, 0) + b
    return out


# ================================================================== outcome, freeze, report
def outcome(k: dict, s_int: list, s: dict, e: dict) -> dict:
    if k["integrity_mismatch"] or s_int or e["integrity_mismatch"] or not s["F48_reproduced"]:
        return {"overall": "INVALID"}
    ok = k["rule_ok"] and s["S1"] and s["S2"] and s["S3"]
    return {"overall": "ADOPT" if ok else "DO NOT ADOPT"}


def prereg_text() -> str:
    s = REPORT.read_text()
    m = re.search(r"^### 1\.\d+ Freeze", s, re.M)
    assert m, "Freeze heading not found"
    return s[s.index("## 1. Pre-registration") : m.start()]


FROZEN_FILES = [
    "scripts/p0_joint_screen.py",
    "scripts/p0_joint_rule.py",
    "scripts/p0_e0b0_estimator_validation.py",
    "scripts/p0_e0b_timing_analyse.py",
    "scripts/p0_e0b_v2_analyse.py",
    "scripts/p0_e0b_v2_m12.py",
    "scripts/p0_e0b_analyse.py",
    "src/gt/analysis/screen.py",
    "src/gt/analysis/validation_screen.py",
    "src/gt/analysis/joint.py",
    "src/gt/analysis/validation_joint.py",
    "src/gt/analysis/validation_problems.py",
    "src/gt/analysis/guess.py",
    "src/gt/analysis/sentinels.py",
    "src/gt/analysis/e0b.py",
    "src/gt/analysis/noise.py",
    "src/gt/analysis/estimators.py",
    "tests/analysis/test_screen.py",
    "tests/analysis/test_joint.py",
    str(JR_RAW),
    str(JR.E0BG_RAW),
    str(JR.R3_JSON),
    str(JR.V2_JSON),
    str(JR.M12_JSON),
    str(JR.T_JSON),
] + [f"{w}/{f}.npz" for w in (JR.V2_WORK, JR.M12_WORK) for f in ("A-G_box", "A-G_cylinder", "A-G_sphere",
                                                                  "A-K_box", "A-K_cylinder", "A-K_sphere",
                                                                  "R_mixed")] + [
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


def write_freeze() -> None:
    lines = [f"# E0c-0 freeze {time.strftime('%Y-%m-%d %H:%M')}",
             f"{hashlib.sha256(prereg_text().encode()).hexdigest()}  PREREG§1"]  # fmt: skip
    lines += [f"{hashlib.sha256(Path(p).read_bytes()).hexdigest()}  {p}" for p in FROZEN_FILES]
    FREEZE.parent.mkdir(parents=True, exist_ok=True)
    FREEZE.write_text("\n".join(lines) + "\n")


def _c(x) -> str:
    return "–" if x is None else f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"


def write_md(o, k, s_int, s, e, meta) -> str:
    L = ["# E0c-0: screened joint rule (cluster at |residual corr| > 0.6), results", "",
         "> **Scope (S4).** These results describe what is identifiable **in principle**, in the simulator, from the "
         "stated summaries and noise model. They are not evidence that any learned model will learn them.", "",
         f"Generated {meta['date']} (wall clock {meta['wall_s'] / 60:.1f} min). Pre-registration `joint_screen.md` §1 "
         f"(SHA-256 `{meta['prereg_sha'][:16]}…`).", "", f"## Outcome: **{o['overall']}**", "",
         "| Check | Result | Pass |", "|---|---|---|",
         f"| Integrity: Part K guesses at 0.8 = stored | {len(k['integrity_mismatch'])} mismatches | "
         f"{not k['integrity_mismatch']} |",
         f"| Integrity: Part S guesses at 0.8 = stored (orig, g3) | {len(s_int)} mismatches | {not s_int} |",
         f"| Integrity: Part E guesses at 0.8 = frozen (v2, M12) | {len(e['integrity_mismatch'])} mismatches | "
         f"{not e['integrity_mismatch']} |",
         f"| Integrity: F-48 reproduced (D-151, default, orig vs g3) | {s['F48_counts']} | {s['F48_reproduced']} |",
         f"| J1 validity | {sum(v['J1'] for v in k['validity'])}/{len(k['validity'])} | {k['J1']} |",
         f"| J2 no wrong definite verdict | {k['J2_wrong']} wrong | {k['J2']} |",
         f"| J3 power (≥ {J3_MIN}/10 each) | {k['power']} | {k['J3']} |",
         f"| J4 round-3 C1 and C2 | C1 {k['summary_round3']['C1_pass']}, C2 {k['summary_round3']['C2_pass']} | "
         f"{k['J4']} |",
         f"| S1 cluster-caused flips (robust, screened) ≤ {S1_MAX} and ≤ D-151 | "
         f"{s['n_cluster']['robust screen']} vs {s['n_cluster']['robust D-151']} | {s['S1']} |",
         f"| S2 JOINT-related flips, screened ≤ D-151 (robust) | {s['n_joint_related']['robust screen']} vs "
         f"{s['n_joint_related']['robust D-151']} | {s['S2']} |",
         f"| S3 knife-edge partner correlations (±{KNIFE_BAND}), 0.6 < 0.8 | {s['knife_edge']} | {s['S3']} |", "",
         "## Part S: flips by setting, rule, draw pair and cause", ""]  # fmt: skip
    for kk, v in s["counts"].items():
        L.append(f"- **{kk}:** {v if v else 'none'}")
    L += ["", f"Cluster-caused: {s['n_cluster']}. JOINT-related: {s['n_joint_related']}. "
          f"JOINT certificates (variable-fit-draws): {s['joint_certs']}. Robust fits failing the gate in any draw: "
          f"{len(s['gate_fail'])}. Unique unstable variable-fits: {s['unique_unstable']}. IDENT-bar flips with a "
          f"cluster difference: {s['ident_bar_cluster_diff']}. Flips after the gate demotes failing fits "
          f"(production): {s['gated_flips']}. Guard-band flag flips (marginal ↔ inconclusive): {s['guard_flips']}.",
          "",
          "| Residual abs. corr between real variables (robust, all draws) | count |",
          "|---|---|", *[f"| {a} | {b} |" for a, b in s["corr_hist"].items()], "", "### Flips", "",
          "| Setting | Rule | Draws | Cond | Fit | Variable | Cause | cert | g lower | partner corr | pair lower | "
          "cond lower |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip

    def f3(t):
        return "(" + ", ".join("–" if x is None else f"{x:.3f}" for x in t) + ")"

    L += [f"| {f['setting']} | {f['rule']} | {f['pair']} | {f['cond']} | {f['key']} | {f['var']} | {f['cause']} | "
          f"{f['cert']} | {f3(f['g_lo'])} | {f['corr']} | {f3(f['pair_lo'])} | {f3(f['cond_lo'])} |"
          for f in s["flips"]]  # fmt: skip
    L += ["", "## Part K: conditional guess validity (exact partners)", "",
          "| Problem | Variable | exact c(j given partners) | mean ± sd | lower ≤ truth + 0.01 (/10) | J1 |",
          "|---|---|---|---|---|---|"]  # fmt: skip
    L += [f"| {v['problem']} | {v['var']} | {v['cond_true']:.3f} | {v['mean']:.3f} ± {v['sd']:.3f} | "
          f"{v['lo_le_true']} | {v['J1']} |" for v in k["validity"]]  # fmt: skip
    L += ["", "## Part K: verdicts (screened vs D-151)", "",
          "| Problem | Variable | known (screened / D-151) | screened | D-151 | wrong (screened / D-151) | "
          "cluster formed (0.6 / 0.8) | guard band |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    L += [f"| {h['problem']} | {h['var']} | {h['known']} / {h['known_d151']} | {h['verdicts']} | "
          f"{h['verdicts_d151']} | {h['wrong_definite']} / {h['wrong_d151']} | {h['cluster_screen']} / "
          f"{h['cluster_08']} | {h['guard_band']}/10 |"
          for h in k["hybrid"] if h["problem"] in ("P2", "P7", "P8", "P10", "P11", "P12")]  # fmt: skip
    L += ["", "Round-3 problems not listed (P1, P3a, P3b, P4, P5, P6, P9): see the JSON; their exact correlations "
          "are < 0.6 and their truths are unchanged.", "",
          "## Part E: re-scored against D-151 (descriptive)", ""]  # fmt: skip
    for st in ("v2", "m12", "T"):
        ch = e["changes"][st]
        L += [f"### {st}: {len(ch)} changed cells of {e['n_cells'][st]}", "",
              "| Cond | Fit | Variable | D-151 | screened | reason | pair c |",
              "|---|---|---|---|---|---|---|"]  # fmt: skip
        L += [f"| {x['study_cond']} | {x['key']} | {x['var']} | {x['old']} | {x['new']} | {x['reason']} | "
              f"{_c(x['pair'])} |" for x in ch]  # fmt: skip
        L.append("")
    L += ["Verdict and reason counts (D-151 vs screened):", ""]
    for st, d in e["reasons"].items():
        L += [f"- **{st}** D-151: {d['D-151']}", f"- **{st}** screened: {d['screen']}"]
    L += ["", "M12 HP0-2 (descriptive):", "", *[f"- {a}: {b}" for a, b in e["hp02_m12"].items()]]
    return "\n".join(L) + "\n"


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 6
    if "--write-freeze" in sys.argv:
        write_freeze()
        check_freeze()
        print("frozen")
        return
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
        kj += [(pi, rep, lab) for lab, npb in (("joint", 2), ("screen", 1)) for pi in range(npb) for rep in range(EV.R)]
        sj = [(c, cd, d) for d in DRAWS for cd in TA.CONDS for c in TA.configs()]
        part = {}
        with Pool(workers) as pool:  # each part is saved as it finishes (deviation 1: a crash lost a full run)
            for name, fn, jobs in (("S", s_one, sj), ("K", k_one, kj), ("E", e_one, e_jobs())):
                pf = WORK / f"part_{name}.pkl"
                if pf.exists():
                    part[name] = pickle.loads(pf.read_bytes())
                    assert part[name]["script_sha"] == script_sha and part[name]["prereg_sha"] == pre_sha
                else:
                    part[name] = {"res": pool.map(fn, jobs, chunksize=1), "script_sha": script_sha,
                                  "prereg_sha": pre_sha}  # fmt: skip
                    pf.write_bytes(pickle.dumps(part[name]))
        sres, kres, eres = part["S"]["res"], part["K"]["res"], part["E"]["res"]
        raw.write_bytes(pickle.dumps({"study": study, "prereg_sha": pre_sha, "script_sha": script_sha,
                                      "K": kres, "S": sres, "E": eres}))  # fmt: skip
    d = pickle.loads(raw.read_bytes())
    assert d["study"] == study and d["prereg_sha"] == pre_sha and d["script_sha"] == script_sha, "stale raw results"
    k = part_k(d["K"])
    s_int = s_integrity(d["S"])
    s = part_s(d["S"])
    e = part_e(d["E"], d["S"])
    o = outcome(k, s_int, s, e)
    meta = {"date": time.strftime("%Y-%m-%d %H:%M"), "wall_s": time.perf_counter() - t0, "study": study,
            "prereg_sha": pre_sha, "script_sha": script_sha, **o}  # fmt: skip
    if study:
        check_freeze()
    (out_dir / "joint_screen_results.json").write_text(
        json.dumps({"meta": meta, "K": k, "S_integrity": s_int, "S": s, "E": e}, indent=1, default=float)
    )
    (out_dir / "joint_screen_results.md").write_text(write_md(o, k, s_int, s, e, meta))
    print(o)


if __name__ == "__main__":
    main()
