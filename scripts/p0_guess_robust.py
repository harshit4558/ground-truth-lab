"""E0b-G: validate the robust guessing test (D-148, F-38). Pre-registration: reports/p0/guess_robustness.md §1.

Part V (validity): the round-3 known-answer suite (`p0_e0b0_estimator_validation.py`, label round3, same seeds)
with the guess switched to robust=True. Judges are unchanged. Criteria H1, C1-H, C2-H as in round 3.

Part H (heavy tails, known answer): θ ~ N(0, 1) seen through y = θ + 0.5·t₂ noise, a null θ0, two Cauchy nuisance
columns; R = 10, M = 5,000 + 1,000; H1-type criterion with the exact c (1-D quadrature).

Part E (repair, no harm): every E0b-T GUESS fit (4 conditions × 60 configs, same seeds and data) re-scored with
robust=True, plus robust=False as an integrity check against the frozen results in `timing_check_results.json`.

Run from the repo root:  PYTHONPATH=src:scripts .venv/bin/python scripts/p0_guess_robust.py 7
"""

from __future__ import annotations

import hashlib
import json
import pickle
import re
import sys
import time
import types
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import p0_e0b0_estimator_validation as EV
import p0_e0b_timing_analyse as TA
import p0_e0b_v2_analyse as V

from gt.analysis import guess as G

REPORT = Path("reports/p0/guess_robustness.md")
OUT = Path("reports/p0")
WORK = Path("reports/p0/_work/guess_robust")
FREEZE = Path("reports/p0/_work/guess_robustness_freeze.txt")
FROZEN_TIMING = Path("reports/p0/timing_check_results.json")
SENT_TRUTH = {n: d["c"] for n, d in V.SENT.items()}
G3A_MIN_REPAIRED = 15  # of the 17 fits failing under the default (§1.4)
G4_TOL, G4_MIN_FRAC = 0.02, 0.98  # §1.4
G4_CERT_DROP = 0.01  # a certificate counts as lost only if its lower CI also falls by more than this (§1.4)
G3B_ERR_GROWTH = 0.02  # a default-passing fit is "broken" only if its worst sentinel error also grew by more (§1.4)
INSPECTED = {("T1", "A|K|box|drop|F|expected|primary|"), ("T2", "P|K|box|drop+press|F|expected|primary|")}  # §1.1
HT_C = 0.5712  # exact c of Part H's θ: ht_truth(0) = 0.57063, ht_truth(1) = 0.57185 (§1.3)
HT_R, HT_M_TRAIN, HT_M_TEST, HT_SEED = 10, 5000, 1000, 4_000_000


class _RobustGuessTest(G.GuessTest):
    def __init__(self, *a, **k):
        k.setdefault("robust", True)
        super().__init__(*a, **k)


def _install_robust() -> None:
    """Point the frozen scripts' `G` at a copy of the guess module whose GuessTest defaults to robust=True."""
    shim = types.ModuleType("guess_robust_shim")
    shim.__dict__.update(G.__dict__)
    shim.GuessTest = _RobustGuessTest
    EV.G = V.G = shim


_install_robust()  # module level: spawned workers re-import this file and get the same patch
EV.OUT = WORK


def h1_recheck(g_rows: list[dict], workers: int) -> dict:
    """Round-3 response to an H1 failure (§1.4): 30 fresh replicates (seed offset 3,000,000) for the failing cells."""
    out = {}
    failing = [(r["problem"], r["var"]) for r in g_rows if not r["H1"]]
    if not failing:
        return out
    names = [p.name for p in EV.problems("round3")]
    jobs = [(names.index(p), "GUESS", rep, "round3") for p in sorted({p for p, _ in failing}) for rep in range(30)]
    with Pool(workers, initializer=_recheck_init) as pool:
        res = pool.map(EV.run_one, jobs, chunksize=1)
    for p, var in failing:
        j = EV.problems("round3")[names.index(p)].var_names.index(var)
        prob = EV.problems("round3")[names.index(p)]
        ct = float(np.atleast_1d(prob.truth["c"])[j])
        est = np.array([r["vars"][j]["c"][0] for r in res if r["problem"] == p])
        se = est.std(ddof=1) / np.sqrt(len(est))
        out[f"{p} {var}"] = {"n": len(est), "mean": float(est.mean()), "c_true": ct,
                             "H1": bool(est.mean() <= ct + 0.01 + 3 * se)}  # fmt: skip
    return out


def _recheck_init() -> None:
    EV.ROUND["round3"] = {**EV.ROUND["round3"], "seed_offset": 3_000_000}


# ------------------------------------------------------------------ part H
def ht_simulate(n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    th, null = rng.normal(size=n), rng.normal(size=n)
    Y = np.c_[th + 0.5 * rng.standard_t(2, size=n), rng.standard_cauchy(n), rng.standard_cauchy(n)]
    return np.c_[th, null], Y


def ht_truth(seed: int, n: int = 400_000) -> float:
    """c = 1 − E[Var(θ | y₁)] for y₁ = θ + 0.5·t₂, θ ~ N(0, 1), by quadrature on a 6,001-point grid over [−9, 9]."""
    from scipy import stats

    grid = np.linspace(-9, 9, 6001)
    prior = stats.norm.pdf(grid)
    rng = np.random.default_rng(seed)
    y = rng.normal(size=n) + 0.5 * rng.standard_t(2, size=n)
    ev = 0.0
    for k in range(0, n, 4000):
        L = stats.t.pdf((y[k : k + 4000, None] - grid[None]) / 0.5, 2) * prior[None]
        w = L / L.sum(1, keepdims=True)
        m = w @ grid
        ev += (w @ grid**2 - m**2).sum()
    return 1 - ev / n


def ht_one(rep: int) -> dict:
    rng = np.random.default_rng(HT_SEED + rep)
    T, Y = ht_simulate(HT_M_TRAIN + HT_M_TEST, rng)
    tr, te = slice(0, HT_M_TRAIN), slice(HT_M_TRAIN, None)
    out = {"rep": rep}
    for rob in (True, False):
        g = G.GuessTest(np.ones(2), seed=HT_SEED + rep, robust=rob).fit(Y[tr], T[tr]).score(Y[te], T[te], seed=rep)
        out["robust" if rob else "default"] = {"c": [list(c) for c in g.c], "chosen": g.chosen}
    return out


def part_h(res: list[dict]) -> dict:
    out = {}
    for j, (name, ct) in enumerate((("theta", HT_C), ("null", 0.0))):
        for mode in ("robust", "default"):
            est = np.array([r[mode]["c"][j][0] for r in res])
            se = est.std(ddof=1) / np.sqrt(len(est))
            out[f"{name} {mode}"] = {"c_true": ct, "mean": float(est.mean()), "sd": float(est.std(ddof=1)),
                                     "H1": bool(est.mean() <= ct + 0.01 + 3 * se)}  # fmt: skip
    out["G1b"] = out["theta robust"]["H1"] and out["null robust"]["H1"]
    return out


# ------------------------------------------------------------------ part E
def _outside(cond: str, c: dict) -> int:
    """Test rows with any summary outside the full training range (clamp activity, descriptive)."""
    TA._patch(cond, TA.CFG)
    Y = V.data_for(c)[0]
    n = len(Y) - TA.CFG["n_test"]
    lo, hi = Y[:n].min(0), Y[:n].max(0)
    return int(np.any((Y[n:] < lo) | (Y[n:] > hi), axis=1).sum())


def rescore_one(args) -> dict:
    c, cond = args
    rob = TA.run_one((c, "GUESS", cond, TA.CFG))
    shim = V.G
    V.G = G  # the unpatched module: robust=False, for the integrity check against the frozen results
    try:
        dflt = TA.run_one((c, "GUESS", cond, TA.CFG))
    finally:
        V.G = shim
    return {"cond": cond, "robust": rob, "default": dflt, "n_outside": _outside(cond, c)}


def _norm(x):
    """Tuples (fresh results) and lists (JSON) compare equal after a JSON round trip (review 12, finding 1)."""
    return json.loads(json.dumps(x, default=float))


def _cert_lo(gv) -> float | None:
    """Best lower CI among the guess's certifying routes (hybrid IDENT or JOINT; review 12, finding 6), else None."""
    los = []
    if gv["g"][1] >= 0.75:
        los.append(gv["g"][1])
    p = gv.get("pair")
    if p is not None and p["c"][1] >= 0.75:
        loads = np.asarray(p["w"]) >= 0.3
        if loads[0] and loads.sum() >= 2:
            los.append(p["c"][1])
    return max(los) if los else None


def _best_lo(gv) -> float:
    """Best lower CI over the marginal and (JOINT-eligible) pair routes, certifying or not."""
    los = [gv["g"][1]]
    p = gv.get("pair")
    if p is not None and (np.asarray(p["w"])[0] >= 0.3) and (np.asarray(p["w"]) >= 0.3).sum() >= 2:
        los.append(p["c"][1])
    return max(los)


def _sent_err(sv: dict) -> float:
    return max(abs(sv[n] - c) for n, c in SENT_TRUTH.items())


def _verdicts(cond: str, guess: list[dict], frozen: dict) -> dict:
    """E0b-T pipeline verdicts (V.combine_all, incl. the fit-level sentinel demotion) for one condition."""
    res = [x for x in frozen["fits"] if x["cond"] == cond and x["method"] != "GUESS"] + guess
    cells = V.combine_all(TA.configs(), res)
    return {(c["part"], c["shape"], c["row"], c["sensor"], c["var"]): c["verdict"] for c in cells}


def part_e(results: list[dict], subset=None) -> dict:
    frozen = json.loads(FROZEN_TIMING.read_text())
    by = {(x["cond"], x["key"], x["method"]): x["vars"] for x in frozen["fits"]}
    fits, real, mismatch = [], [], []
    for r in results:
        key, cond = r["robust"]["key"], r["cond"]
        if subset is not None and (cond, key) not in subset:
            continue
        old, new = by[(cond, key, "GUESS")], r["robust"]["vars"]
        for n, v in r["default"]["vars"].items():  # integrity: robust=False reproduces the frozen run exactly
            if _norm(v["g"]) != old[n]["g"] or _norm((v["pair"] or {}).get("c")) != (old[n]["pair"] or {}).get("c"):
                mismatch.append(f"{cond} {key} {n}")
        sd = {n: old[n]["g"][0] for n in SENT_TRUTH}
        sr = {n: new[n]["g"][0] for n in SENT_TRUTH}
        okd, okr = G.guess_sentinels_ok(sd, SENT_TRUTH), G.guess_sentinels_ok(sr, SENT_TRUTH)
        fits.append({"cond": cond, "key": key, "n_outside": r["n_outside"], "ok_default": okd, "ok_robust": okr,
                     "err_default": _sent_err(sd), "err_robust": _sent_err(sr),
                     "broken": okd and not okr and _sent_err(sr) > _sent_err(sd) + G3B_ERR_GROWTH,
                     "sent_default": sd, "sent_robust": sr})  # fmt: skip
        for n in new:
            if n in SENT_TRUTH:
                continue
            go, gn = old[n], new[n]
            cd, cr = _cert_lo(go), _cert_lo(gn)
            real.append({"cond": cond, "key": key, "var": n, "default": go["g"], "robust": gn["g"],
                         "d": gn["g"][0] - go["g"][0], "chosen_default": go["chosen"], "chosen_robust": gn["chosen"],
                         "cert_default": cd is not None, "cert_robust": cr is not None,
                         "lost": cd is not None and cr is None and _best_lo(gn) < cd - G4_CERT_DROP,
                         "pair_default": (go.get("pair") or {}).get("c"),
                         "pair_robust": (gn.get("pair") or {}).get("c")})  # fmt: skip
    failing_default = [f for f in fits if not f["ok_default"]]
    repaired = [f for f in failing_default if f["ok_robust"]]
    broken = [f for f in fits if f["broken"]]
    frac_nohurt = sum(x["d"] >= -G4_TOL for x in real) / len(real)
    lost = [x for x in real if x["lost"]]
    return {
        "n_fits": len(fits),
        "integrity_mismatch": mismatch,
        "n_failing_default": len(failing_default),
        "n_repaired": len(repaired),
        "n_broken": len(broken),
        "broken": broken,
        "near_band": [f for f in fits if f["ok_default"] and not f["ok_robust"] and not f["broken"]],
        "G3a": len(repaired) >= len(failing_default) - (17 - G3A_MIN_REPAIRED),  # 15 of 17; 13 of 15 without §1.1
        "G3b": not broken,
        "G4_frac": frac_nohurt,
        "G4_n": len(real),
        "G4_n_cert": sum(x["cert_default"] for x in real),
        "G4_lost": lost,
        "G4": frac_nohurt >= G4_MIN_FRAC and not lost,
        "flips_down": [x for x in real if x["cert_default"] and not x["cert_robust"]],
        "flips_up": [x for x in real if x["cert_robust"] and not x["cert_default"]],
        "worst": sorted(real, key=lambda x: x["d"])[:15],
        "best": sorted(real, key=lambda x: -x["d"])[:15],
        "fits": fits,
        "real": real,
    }


def verdict_changes(results: list[dict]) -> dict:
    """Pipeline verdicts: frozen judges + default guess must equal the frozen cells; then diff robust (§1.3)."""
    frozen = json.loads(FROZEN_TIMING.read_text())
    out = {"pipeline_mismatch": [], "changes": [], "gate_demoted": []}
    for cond in TA.CONDS:
        rs = [r for r in results if r["cond"] == cond]
        fz = {(c["part"], c["shape"], c["row"], c["sensor"], c["var"]): c["verdict"] for c in frozen["cells"][cond]}
        vd = _verdicts(cond, [_norm(r["default"]) for r in rs], frozen)
        vr = _verdicts(cond, [_norm(r["robust"]) for r in rs], frozen)
        out["pipeline_mismatch"] += [f"{cond} {k}" for k in fz if vd.get(k) != fz[k]]
        out["changes"] += [{"cond": cond, "cell": " ".join(k), "default": vd[k], "robust": vr[k]}
                           for k in vd if vd[k] != vr[k]]  # fmt: skip
        gate_fail = {r["robust"]["key"] for r in rs if not G.guess_sentinels_ok(
            {n: r["robust"]["vars"][n]["g"][0] for n in SENT_TRUTH}, SENT_TRUTH)}  # fmt: skip
        out["gate_demoted"] += [f"{cond} {k}" for k in gate_fail]
    return out


def judges_match(res_v: list[dict]) -> dict:
    """Part V judges must reproduce round 3 exactly; the guess's change against round 3 is reported."""
    r3 = json.loads(Path("reports/p0/estimator_validation_round3.json").read_text())["results"]
    ref = {(r["problem"], r["estimator"], r["rep"]): r for r in r3}
    bad, dg = [], []
    for r in res_v:
        o = ref[(r["problem"], r["estimator"], r["rep"])]
        if r["estimator"] == "GUESS":
            dg += [a["c"][0] - b["c"][0] for a, b in zip(r["vars"], o["vars"], strict=True)]
        elif _norm([v["c"] for v in r["vars"]]) != [v["c"] for v in o["vars"]]:
            bad.append(f"{r['problem']} {r['estimator']} {r['rep']}")
    return {"judge_mismatch": bad, "guess_d_min": float(min(dg)), "guess_d_max": float(max(dg)),
            "guess_n_changed": int(sum(abs(x) > 1e-12 for x in dg)), "guess_n": len(dg)}  # fmt: skip


# ------------------------------------------------------------------ freeze
def prereg_text() -> str:
    s = REPORT.read_text()
    m = re.search(r"^### 1\.\d+ Freeze", s, re.M)
    assert m, "Freeze heading not found"
    return s[s.index("## 1. Pre-registration") : m.start()]


FROZEN_FILES = [
    "scripts/p0_guess_robust.py",
    "scripts/p0_e0b0_estimator_validation.py",
    "scripts/p0_e0b_timing_analyse.py",
    "scripts/p0_e0b_v2_analyse.py",
    "scripts/p0_e0b_analyse.py",
    "src/gt/analysis/guess.py",
    "src/gt/analysis/estimators.py",
    "src/gt/analysis/validation_problems.py",
    "scripts/p0_e0b_v2_m12.py",
    "src/gt/analysis/e0b.py",
    "src/gt/analysis/noise.py",
    "tests/analysis/test_guess_robust.py",
    "tests/analysis/_guess_1fbbf4f.py",
    "reports/p0/estimator_validation_round3.json",
    str(FROZEN_TIMING),
] + [f"reports/p0/_work/e0b_timing/{c}/A-K_{s}.npz" for c in ("T0", "T0n", "T1", "T2")
     for s in ("box", "cylinder", "sphere")] + ["reports/p0/_work/e0b_timing/summary.json"]  # fmt: skip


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


# ------------------------------------------------------------------ report
def _g(c) -> str:
    return f"{c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}]"


def outcome(v: dict, h: dict, e: dict, vc: dict) -> tuple[str, list[str], dict]:
    rc = v["recheck"]
    g1a = all(r["H1"] or rc.get(f"{r['problem']} {r['var']}", {}).get("H1", False) for r in v["guess_rows"])
    hs = v["hybrid_summary"]
    crit = {"G1a": g1a, "G1b": h["G1b"], "G2": hs["C1_pass"] and hs["C2_pass"], "G3a": e["G3a"], "G3b": e["G3b"],
            "G4": e["G4"]}  # fmt: skip
    if e["integrity_mismatch"] or v["judges"]["judge_mismatch"] or vc["pipeline_mismatch"]:
        return "INVALID", ["integrity"], crit  # §1.4: the run does not reproduce the frozen inputs
    failed = [k for k, ok in crit.items() if not ok]
    return ("PASS" if not failed else "FAIL"), failed, crit


def _row(x) -> str:
    return (f"| {x['cond']} | {x['key']} | {x['var']} | {_g(x['default'])} | {_g(x['robust'])} | {x['d']:+.3f} | "
            f"{x['chosen_default']} → {x['chosen_robust']} |")  # fmt: skip


def write_md(v: dict, h: dict, e: dict, e_x: dict, vc: dict, meta: dict) -> str:
    out, failed, crit = outcome(v, h, e, vc)
    ok = {k: "PASS" if x else "FAIL" for k, x in crit.items()}
    hs = v["hybrid_summary"]
    rc = "; ".join(f"{k}: mean {x['mean']:.3f} (n {x['n']}) vs c {x['c_true']:.3f}, H1 {x['H1']}"
                   for k, x in v["recheck"].items()) or "none needed"  # fmt: skip
    jm = v["judges"]
    L = ["# E0b-G: robust guessing test, results", "",
         "> **Scope (S4).** These results describe what is identifiable **in principle**, in the simulator, from the "
         "stated summaries and noise model. They are not evidence that any learned model will learn them.", "",
         f"Generated {meta['date']} (wall clock {meta['wall_s'] / 60:.1f} min). Pre-registration: "
         f"`guess_robustness.md` §1 (SHA-256 `{meta['prereg_sha'][:16]}…`).", "",
         f"## Outcome: **{out}**" + (f" (failed: {', '.join(failed)})" if failed else ""), "",
         "| Criterion | Result | Pass |", "|---|---|---|",
         f"| G1a (H1, {len(v['guess_rows'])} round-3 cells) | {sum(r['H1'] for r in v['guess_rows'])}/"
         f"{len(v['guess_rows'])} at R = 10; rechecks: {rc} | {ok['G1a']} |",
         f"| G1b (H1, Part H heavy tails) | θ {h['theta robust']['mean']:.3f} vs c {h['theta robust']['c_true']:.3f}; "
         f"null {h['null robust']['mean']:.3f} | {ok['G1b']} |",
         f"| G2 (C1-H, C2-H) | wrong definite {hs['all']['wrong']}/{hs['all']['n']}; C2 a/b/c "
         f"{hs['C2a']}/{hs['C2b']}/{hs['C2c']}; below floor: {', '.join(hs['below_floor']) or 'none'} | "
         f"{ok['G2']} |",
         f"| G3a (≥ {G3A_MIN_REPAIRED} of the {e['n_failing_default']} default-failing fits repaired) | "
         f"{e['n_repaired']} | {ok['G3a']} |",
         f"| G3b (no default-passing fit fails with worst sentinel error grown > {G3B_ERR_GROWTH}) | "
         f"{e['n_broken']} broken; {len(e['near_band'])} newly outside the band within tolerance | {ok['G3b']} |",
         f"| G4 (Δ ≥ −{G4_TOL} in ≥ {G4_MIN_FRAC:.0%}; no certificate lost) | {e['G4_frac']:.1%} of {e['G4_n']}; "
         f"{len(e['G4_lost'])} lost of {e['G4_n_cert']} guess-side certificates (IDENT or JOINT) | {ok['G4']} |", "",
         f"**Without the two fits inspected before the freeze (§1.1, descriptive):** G3a {e_x['n_repaired']}/"
         f"{e_x['n_failing_default']} repaired ({'PASS' if e_x['G3a'] else 'FAIL'}); G3b {e_x['n_broken']} broken; "
         f"G4 {e_x['G4_frac']:.1%}, {len(e_x['G4_lost'])} lost ({'PASS' if e_x['G4'] else 'FAIL'}).", "",
         "## Integrity", "",
         f"- robust=False re-run vs frozen E0b-T: {len(e['integrity_mismatch'])} mismatching variable-fits "
         f"{e['integrity_mismatch'][:5] or ''}.",
         f"- Part V judges vs round 3: {len(jm['judge_mismatch'])} mismatching fits. Guess vs round 3: "
         f"{jm['guess_n_changed']}/{jm['guess_n']} cell-replicates changed, Δ in [{jm['guess_d_min']:+.4f}, "
         f"{jm['guess_d_max']:+.4f}].",
         f"- Pipeline verdicts (frozen judges + default guess, `combine_all`) vs frozen E0b-T cells: "
         f"{len(vc['pipeline_mismatch'])} mismatching cells {vc['pipeline_mismatch'][:5] or ''}.", "",
         "## Part H: heavy-tailed known answer", "",
         "| Cell | c true | mean ± sd | H1 |", "|---|---|---|---|"]  # fmt: skip
    for k, x in h.items():
        if isinstance(x, dict):
            L.append(f"| {k} | {x['c_true']:.3f} | {x['mean']:.3f} ± {x['sd']:.3f} | {x['H1']} |")
    L += ["", f"Gap to the truth (descriptive): θ robust {h['theta robust']['mean'] - HT_C:+.3f}, default "
          f"{h['theta default']['mean'] - HT_C:+.3f}; θ₀ robust {h['null robust']['mean']:+.3f}, default "
          f"{h['null default']['mean']:+.3f}."]  # fmt: skip
    L += ["", "## Part V: round-3 guess rows", "", "| Problem | Variable | c true | guess mean ± sd | H1 | chosen |",
          "|---|---|---|---|---|---|"]  # fmt: skip
    for r in v["guess_rows"]:
        L.append(f"| {r['problem']} | {r['var']} | {r['c_true']:.3f} | {r['g_mean']:.3f} ± {r['g_sd']:.3f} | "
                 f"{'yes' if r['H1'] else 'NO'} | {', '.join(r['chosen'])} |")  # fmt: skip
    L += ["", "## Part E: E0b-T guess fits re-scored", "", "### Fits failing the guess-sentinel check (either way)", "",
          "| Condition | Fit | test rows outside training range | default s_pos / s_null / s_unull / s_mid | robust | "
          "default ok | robust ok |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for f in e["fits"]:
        if not (f["ok_default"] and f["ok_robust"]):
            sd = " / ".join(f"{f['sent_default'][n]:.2f}" for n in SENT_TRUTH)
            sr = " / ".join(f"{f['sent_robust'][n]:.2f}" for n in SENT_TRUTH)
            L.append(f"| {f['cond']} | {f['key']} | {f['n_outside']} | {sd} | {sr} | {f['ok_default']} | "
                     f"{f['ok_robust']} |")  # fmt: skip
    no = [f["n_outside"] for f in e["fits"]]
    L += ["", f"Clamp activity (approximate: test rows with any summary outside the full training range; the "
          f"predictors clamp to their 90% split, and selection rows and output clipping are not counted), per fit: "
          f"median {int(np.median(no))}, "
          f"max {max(no)}; fits with none: {sum(x == 0 for x in no)}/{len(no)}.", ""]  # fmt: skip
    hdr = ["| Condition | Fit | Variable | default | robust | Δ | chosen |", "|---|---|---|---|---|---|---|"]
    for title, rows in (("Certificates lost (G4)", e["G4_lost"]),
                        ("All certificate flips down (descriptive)", e["flips_down"]),
                        ("Certificate flips up", e["flips_up"]),
                        ("Largest decreases", e["worst"]), ("Largest increases", e["best"])):  # fmt: skip
        L += ["", f"### {title}", "", *hdr] + [_row(x) for x in rows]
    L += ["", "### E0b-T verdicts that would change with the robust guess (pipeline incl. sentinel demotion; "
          "descriptive)", "", "| Condition | Cell | default | robust |", "|---|---|---|---|"]  # fmt: skip
    L += [f"| {x['cond']} | {x['cell']} | {x['default']} | {x['robust']} |" for x in vc["changes"]]
    L += ["", f"Fits that the proposed guess-sentinel gate would also demote under robust: "
          f"{', '.join(vc['gate_demoted']) or 'none'}."]  # fmt: skip
    return "\n".join(L) + "\n"


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 6
    study = "--no-freeze" not in sys.argv
    analyse_only = "--analyse-only" in sys.argv  # re-analyse the saved raw results (review 12, finding 8)
    raw = WORK / "raw.pkl"
    if study:
        check_freeze()
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    label = "round3"
    if not analyse_only:
        jobs_v = [(pi, est, rep, label) for pi in range(len(EV.problems(label)))
                  for est in ("MDN", "ABC-reg", "GUESS") for rep in range(EV.R)]  # fmt: skip
        jobs_e = [(c, cond) for cond in TA.CONDS for c in TA.configs()]
        with Pool(workers) as pool:
            res_v = pool.map(EV.run_one, jobs_v, chunksize=1)
            print(f"part V done, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
            res_h = pool.map(ht_one, range(HT_R), chunksize=1)
            res_e = pool.map(rescore_one, jobs_e, chunksize=1)
        print(f"parts H, E done, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
        raw.write_bytes(pickle.dumps({"V": res_v, "H": res_h, "E": res_e}))
    d = pickle.loads(raw.read_bytes())
    res_v, res_h, res_e = d["V"], d["H"], d["E"]
    g_rows, hybrid = EV.guess_eval(res_v, label)
    v = {"guess_rows": g_rows, "hybrid_summary": EV.combined_summary(hybrid), "recheck": h1_recheck(g_rows, workers),
         "judges": judges_match(res_v)}  # fmt: skip
    h = part_h(res_h)
    e = part_e(res_e)
    allk = {(r["cond"], r["robust"]["key"]) for r in res_e}
    e_x = part_e(res_e, subset=allk - INSPECTED)
    vc = verdict_changes(res_e)
    out, failed, crit = outcome(v, h, e, vc)
    meta = {"date": time.strftime("%Y-%m-%d %H:%M"), "wall_s": time.perf_counter() - t0, "study": study,
            "prereg_sha": hashlib.sha256(prereg_text().encode()).hexdigest(),
            "outcome": out, "failed": failed, "criteria": crit}  # fmt: skip
    if study:
        check_freeze()
    payload = {"meta": meta, "V": v, "H": h, "E": e, "E_without_inspected": e_x, "verdicts": vc}
    (OUT / "guess_robustness_results.json").write_text(json.dumps(payload, indent=1, default=float))
    (OUT / "guess_robustness_results.md").write_text(write_md(v, h, e, e_x, vc, meta))
    print(out, failed)


if __name__ == "__main__":
    main()
