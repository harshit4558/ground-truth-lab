"""E0b-G2: robust guess and a sample-ideal sentinel gate on fresh sentinel draws (D-149 option E).

Pre-registration: reports/p0/guess_robustness_g2.md §1.

Every E0b-T guess fit (4 conditions × 60 configs; same data, splits and guess seeds) is re-run with the four sentinels
**redrawn** from a new seed ("g2|" + fit key), under robust=False and robust=True. Each sentinel guess is compared with
the c the Bayes posterior mean reaches on the same test rows (`gt.analysis.sentinels`).

Run from the repo root:  PYTHONPATH=src:scripts .venv/bin/python scripts/p0_guess_robust_g2.py 7
"""

from __future__ import annotations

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
import p0_e0b_analyse as A
import p0_e0b_timing_analyse as TA
import p0_e0b_v2_analyse as V

from gt.analysis import guess as G
from gt.analysis import sentinels as S

REPORT = Path("reports/p0/guess_robustness_g2.md")
OUT = Path("reports/p0")
WORK = Path("reports/p0/_work/guess_robust_g2")
FREEZE = Path("reports/p0/_work/guess_robustness_g2_freeze.txt")
NAMES = list(V.SENT)  # s_pos, s_null, s_unull, s_mid
CATASTROPHIC = -0.10  # a sentinel guess more than 0.10 below its sample-ideal c (§1.4)
K1_MIN_CONFIGS = 2  # positive control: configurations with a catastrophic default fit (§1.4)
K2_MAX_CONFIGS = 1  # repair: configurations with any robust gate failure (§1.4)
E0BG_RAW = Path("reports/p0/_work/guess_robust/raw.pkl")
FROZEN_TIMING = Path("reports/p0/timing_check_results.json")
G4_TOL, G4_MIN_FRAC, G4_CERT_DROP = 0.02, 0.98, 0.01  # §1.4 (as E0b-G)


# ------------------------------------------------------------------ data with fresh sentinels
def data_g2(c: dict, redraw: bool = True):
    """V.data_for with the four sentinels redrawn from the seed "g2|" + key (real columns untouched).

    redraw=False returns the original E0b-T sentinels (integrity run, §1.3)."""
    Y, T, vars_, fm = V.data_for(c)
    if not redraw:
        return Y, T, vars_, fm
    names = [v.name for v in vars_]
    assert names[-4:] == NAMES
    Y, T = Y.copy(), T.copy()
    rng = np.random.default_rng(zlib.crc32(("g2|" + A.key(c)).encode()))
    n = len(T)
    Snew = np.c_[rng.normal(size=(n, 2)), rng.uniform(-1, 1, size=(n, 2))]
    T[:, -4:] = Snew
    Y[:, -2] = Snew[:, 0] + V.S_SIGMA * rng.normal(size=n)
    Y[:, -1] = Snew[:, 3] + V.S_SIGMA * rng.normal(size=n)
    return Y, T, vars_, fm


def run_one(args) -> dict:
    c, cond, redraw = args
    TA._patch(cond, TA.CFG)
    Y, T, vars_, fm = data_g2(c, redraw)
    Y0, T0 = V.data_for(c)[:2]
    k = Y.shape[1] - 2
    assert np.array_equal(Y[:, :k], Y0[:, :k]) and np.array_equal(T[:, :-4], T0[:, :-4])  # real data untouched
    if redraw:
        assert not np.array_equal(T[:, -4:], T0[:, -4:])
    n = len(T) - TA.CFG["n_test"]
    seed = zlib.crc32(("v2|" + A.key(c) + "GUESS").encode()) % (2**31)  # the E0b-T guess seed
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
            vs[name] = {"g": list(g.c[j]), "chosen": g.chosen[j],
                        "pair": None if p is None else {"c": list(p["c"]), "w": p["w"]}}  # fmt: skip
        out["robust" if rob else "default"] = vs
    return out


# ------------------------------------------------------------------ integrity (§1.4: INVALID on mismatch)
def _norm(x):
    return json.loads(json.dumps(x, default=float))


def integrity(res0: list[dict]) -> dict:
    """With the original sentinels, default must equal the frozen E0b-T guess and robust the E0b-G robust guess."""
    fz = json.loads(FROZEN_TIMING.read_text())
    ref_d = {(x["cond"], x["key"]): x["vars"] for x in fz["fits"] if x["method"] == "GUESS"}
    ref_r = {(r["cond"], r["robust"]["key"]): r["robust"]["vars"] for r in pickle.loads(E0BG_RAW.read_bytes())["E"]}
    bad = []
    assert len(res0) == len(ref_d) == len(ref_r) == 240, (len(res0), len(ref_d), len(ref_r))
    assert {(r["cond"], r["key"]) for r in res0} == set(ref_d) == set(ref_r)
    for r in res0:
        k = (r["cond"], r["key"])
        for m, ref in (("default", ref_d[k]), ("robust", _norm(ref_r[k]))):
            for n, v in r[m].items():
                if (_norm(v["g"]) != ref[n]["g"] or v["chosen"] != ref[n]["chosen"]
                        or _norm((v["pair"] or {}).get("c")) != (ref[n]["pair"] or {}).get("c")):  # fmt: skip
                    bad.append(f"{m} {r['cond']} {r['key']} {n}")
    return {"n_fits": len(res0), "mismatch": bad}


# ------------------------------------------------------------------ analysis
def _cert_lo(gv) -> float | None:
    los = [gv["g"][1]] if gv["g"][1] >= 0.75 else []
    p = gv.get("pair")
    if p is not None and p["c"][1] >= 0.75:
        w = np.asarray(p["w"]) >= 0.3
        if w[0] and w.sum() >= 2:
            los.append(p["c"][1])
    return max(los) if los else None


def _best_lo(gv) -> float:
    los = [gv["g"][1]]
    p = gv.get("pair")
    if p is not None:
        w = np.asarray(p["w"]) >= 0.3
        if w[0] and w.sum() >= 2:
            los.append(p["c"][1])
    return max(los)


def analyse(res: list[dict], integ: dict) -> dict:
    fits, real = [], []
    for r in res:
        row = {"cond": r["cond"], "key": r["key"], "ideal": r["ideal"]}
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
                         "chosen": f"{gd['chosen']} → {gr['chosen']}"})  # fmt: skip
    cat_d = [f for f in fits if f["worst_default"] < CATASTROPHIC]
    cat_r = [f for f in fits if f["worst_robust"] < CATASTROPHIC]
    gate_r = [f for f in fits if not f["ok_robust"]]
    gate_d = [f for f in fits if not f["ok_default"]]
    cfg = lambda fs: sorted({f["key"] for f in fs})  # noqa: E731  (units: 60 configurations, §1.4)
    frac = sum(x["d"] >= -G4_TOL for x in real) / len(real)
    lost = [x for x in real if x["lost"]]
    K1 = len(cfg(cat_d)) >= K1_MIN_CONFIGS
    K2 = not cat_r and len(cfg(gate_r)) <= K2_MAX_CONFIGS
    K3 = frac >= G4_MIN_FRAC and not lost
    if integ["mismatch"]:
        outcome = "INVALID"
    elif not K1:
        outcome = "NOT INFORMATIVE"
    else:
        outcome = "ADOPT" if K2 and K3 else "DO NOT ADOPT"
    # healthy fits per setting, by that setting's own worst gap (as in the development recount)
    return {
        "outcome": outcome, "K1": K1, "K2": K2, "K3": K3, "integrity": integ,
        "configs_catastrophic_default": cfg(cat_d), "configs_catastrophic_robust": cfg(cat_r),
        "configs_gate_fail_default": cfg(gate_d), "configs_gate_fail_robust": cfg(gate_r),
        "n_fits": len(fits), "catastrophic_default": cat_d, "catastrophic_robust": cat_r,
        "gate_fail_default": gate_d, "gate_fail_robust": gate_r,
        "healthy_gap_default": _summ([f["worst_default"] for f in fits if f["worst_default"] >= CATASTROPHIC]),
        "healthy_gap_robust": _summ([f["worst_robust"] for f in fits if f["worst_robust"] >= CATASTROPHIC]),
        "G4_frac": frac, "G4_n": len(real), "G4_n_cert": sum(x["cert_default"] for x in real), "lost": lost,
        "flips": [x for x in real if x["cert_default"] != x["cert_robust"]],
        "worst": sorted(real, key=lambda x: x["d"])[:10], "best": sorted(real, key=lambda x: -x["d"])[:10],
        "fits": fits,
    }  # fmt: skip


def _summ(x) -> dict:
    x = np.asarray(x)
    return {"n": len(x), "mean": float(x.mean()), "sd": float(x.std()), "min": float(x.min()),
            "p01": float(np.quantile(x, 0.01))}  # fmt: skip


# ------------------------------------------------------------------ freeze
def prereg_text() -> str:
    s = REPORT.read_text()
    m = re.search(r"^### 1\.\d+ Freeze", s, re.M)
    assert m, "Freeze heading not found"
    return s[s.index("## 1. Pre-registration") : m.start()]


FROZEN_FILES = [
    "scripts/p0_guess_robust_g2.py",
    "scripts/p0_e0b_timing_analyse.py",
    "scripts/p0_e0b_v2_analyse.py",
    "scripts/p0_e0b_v2_m12.py",
    "scripts/p0_e0b_analyse.py",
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
    "tests/analysis/test_sentinels.py",
    "tests/analysis/test_guess_robust.py",
    "tests/analysis/_guess_1fbbf4f.py",
    "scripts/p0_guess_robust_g2_dev.py",
    "reports/p0/guess_robustness_g2_dev.json",
    "reports/p0/guess_robustness_results.json",
    str(E0BG_RAW),
    str(FROZEN_TIMING),
] + [f"reports/p0/_work/e0b_timing/{c}/A-K_{s}.npz" for c in ("T0", "T0n", "T1", "T2")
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


# ------------------------------------------------------------------ report
def _g(c) -> str:
    return f"{c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}]"


def write_md(a: dict, meta: dict) -> str:
    def fitrow(f):
        gd = " / ".join(f"{f['gap_default'][s]:+.3f}" for s in NAMES)
        gr = " / ".join(f"{f['gap_robust'][s]:+.3f}" for s in NAMES)
        return f"| {f['cond']} | {f['key']} | {gd} | {gr} | {f['ok_default']} | {f['ok_robust']} |"

    hd, hr = a["healthy_gap_default"], a["healthy_gap_robust"]
    if a["outcome"] == "INVALID":  # §1.4: nothing else is read
        return "\n".join(["# E0b-G2 results", "", "## Outcome: **INVALID**", "",
                          f"Integrity mismatches: {a['integrity']['mismatch'][:20]}", ""]) + "\n"  # fmt: skip
    L = ["# E0b-G2: robust guess with a sample-ideal sentinel gate, results", "",
         "> **Scope (S4).** These results describe what is identifiable **in principle**, in the simulator, from the "
         "stated summaries and noise model. They are not evidence that any learned model will learn them.", "",
         f"Generated {meta['date']} (wall clock {meta['wall_s'] / 60:.1f} min). Pre-registration: "
         f"`guess_robustness_g2.md` §1 (SHA-256 `{meta['prereg_sha'][:16]}…`).", "",
         f"## Outcome: **{a['outcome']}**", "",
         "| Criterion | Result | Pass |", "|---|---|---|",
         f"| Integrity: original sentinels reproduce E0b-T (default) and E0b-G (robust) exactly | "
         f"{len(a['integrity']['mismatch'])} mismatches in {a['integrity']['n_fits']} fits | "
         f"{not a['integrity']['mismatch']} |",
         f"| K1 positive control: ≥ {K1_MIN_CONFIGS} configurations with a default sentinel > 0.10 below ideal | "
         f"{len(a['configs_catastrophic_default'])} configurations ({len(a['catastrophic_default'])} fits) | "
         f"{a['K1']} |",
         f"| K2 repair: robust 0 such fits; ≤ {K2_MAX_CONFIGS} configuration with gate failures | "
         f"{len(a['catastrophic_robust'])} catastrophic; {len(a['configs_gate_fail_robust'])} configurations "
         f"({len(a['gate_fail_robust'])} fits) | {a['K2']} |",
         f"| K3 no harm: Δ ≥ −{G4_TOL} in ≥ {G4_MIN_FRAC:.0%}; no certificate lost | {a['G4_frac']:.1%} of "
         f"{a['G4_n']}; {len(a['lost'])} lost of {a['G4_n_cert']} | {a['K3']} |", "",
         f"Default gate failures: {len(a['gate_fail_default'])} of {a['n_fits']} fits, configurations: "
         f"{', '.join(a['configs_gate_fail_default']) or 'none'}. Robust gate-failure configurations: "
         f"{', '.join(a['configs_gate_fail_robust']) or 'none'}.", "",
         f"Healthy fits (own worst gap ≥ −0.10), worst gap over sentinels: default mean {hd['mean']:+.4f} sd "
         f"{hd['sd']:.4f} min {hd['min']:+.3f}; robust mean {hr['mean']:+.4f} sd {hr['sd']:.4f} min {hr['min']:+.3f}.",
         "", "## Fits failing the gate or catastrophic (either setting)", "",
         "| Condition | Fit | default gap s_pos / s_null / s_unull / s_mid | robust gap | default ok | robust ok |",
         "|---|---|---|---|---|---|"]  # fmt: skip
    for f in a["fits"]:
        if not (f["ok_default"] and f["ok_robust"]):
            L.append(fitrow(f))
    hdr = ["| Condition | Fit | Variable | default | robust | Δ | chosen |", "|---|---|---|---|---|---|---|"]
    for title, rows in (("Certificates lost (K3)", a["lost"]), ("Certificate flips (either way)", a["flips"]),
                        ("Largest decreases", a["worst"]), ("Largest increases", a["best"])):  # fmt: skip
        L += ["", f"### {title}", "", *hdr]
        L += [f"| {x['cond']} | {x['key']} | {x['var']} | {_g(x['default'])} | {_g(x['robust'])} | {x['d']:+.3f} | "
              f"{x['chosen']} |" for x in rows]  # fmt: skip
    return "\n".join(L) + "\n"


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 6
    study = "--no-freeze" not in sys.argv
    raw = WORK / ("raw.pkl" if study else "raw_nostudy.pkl")
    out_dir = OUT if study else WORK  # non-study output never lands at the official paths
    pre_sha = hashlib.sha256(prereg_text().encode()).hexdigest()
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if study:
        check_freeze()
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if "--analyse-only" not in sys.argv:
        jobs = [(c, cond, rd) for rd in (False, True) for cond in TA.CONDS for c in TA.configs()]
        with Pool(workers) as pool:
            res = pool.map(run_one, jobs, chunksize=1)
        raw.write_bytes(pickle.dumps({"study": study, "prereg_sha": pre_sha, "script_sha": script_sha, "res": res}))
    d = pickle.loads(raw.read_bytes())
    assert d["study"] == study and d["prereg_sha"] == pre_sha and d["script_sha"] == script_sha, "stale raw results"
    res = d["res"]
    integ = integrity([r for r in res if not r["redraw"]])
    a = analyse([r for r in res if r["redraw"]], integ)
    meta = {"date": time.strftime("%Y-%m-%d %H:%M"), "wall_s": time.perf_counter() - t0, "study": study,
            "prereg_sha": pre_sha, "script_sha": script_sha, "outcome": a["outcome"]}  # fmt: skip
    if study:
        check_freeze()
    (out_dir / "guess_robustness_g2_results.json").write_text(json.dumps({"meta": meta, **a}, indent=1, default=float))
    (out_dir / "guess_robustness_g2_results.md").write_text(write_md(a, meta))
    print(a["outcome"], {k: a[k] for k in ("K1", "K2", "K3")})


if __name__ == "__main__":
    main()
