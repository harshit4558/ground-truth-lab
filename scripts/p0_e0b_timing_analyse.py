"""E0b-T (timing check) analysis: pre-registered in reports/p0/timing_check.md §1.

Re-uses the frozen E0b v2 analysis unchanged (`p0_e0b_v2_analyse`: judges, guessing test, hybrid rule, sentinels,
theory) on the timing-check data (`p0_e0b_timing_simulate.py`): single objects, condition K, all three shapes,
M = 12,000 (10,000 train + 2,000 held out), expected noise, observed under T0, T0n (null replicate), T1 and T2.

Fits: part A (every primitive × sensor, 30 fits) and part P (every primitive pair, wrist force, 30 fits) under each
condition, with MDN, ABC-reg and GUESS. Fit seeds depend on the fit, not on the condition (paired).
Every condition X ∈ {T0n, T1, T2} is compared with T0 by the same event rule (§1.5); T0n gives the background.
Secondary: the guessing test trained under T0 and scored on T1 / T2 held-out data (unmodelled timing).

Run from the repo root:
    PYTHONPATH=src:scripts .venv/bin/python scripts/p0_e0b_timing_analyse.py WORKERS
    (smoke test only:  ... WORKERS --work DIR --n-total N --n-test N --out DIR --no-freeze --fits SUBSTRING)
Writes <out>/timing_check_results.{json,md}.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import itertools
import json
import re
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import p0_e0b_analyse as A
import p0_e0b_v2_analyse as V
import p0_e0b_v2_m12 as M  # (its import patches A to the M = 12,000 atlas data; every job re-patches)

from gt.analysis import e0b
from gt.analysis import estimators as E
from gt.analysis import guess as G
from gt.analysis.noise import TIMING

PREREG = Path("reports/p0/timing_check.md")
FIRST = Path("reports/p0/identifiability_matrix_v2_results.json")
M12 = Path("reports/p0/identifiability_matrix_v2_m12_results.json")
FREEZE = Path("reports/p0/_work/timing_check_freeze.txt")
CONDS = ("T0", "T0n", "T1", "T2")
COMPARE = ("T0n", "T1", "T2")
METHODS = ("MDN", "ABC-reg", "GUESS")
RANK = {E.IDENT: 3, E.JOINT: 2, E.PARTIAL: 1, E.NOT_IDENT: 0}
CERT = {E.IDENT, E.JOINT}
MATERIAL = 0.05  # material change: point estimate moves ≥ 0.05 and the two CIs do not overlap (prereg §1.4)
INCOMPLETE_FRAC = 0.20  # §1.5: gate failures removing ≥ 20 % of the tested cells make the outcome INCOMPLETE

# run settings (main() may override them for the smoke test; workers receive them with every job)
CFG = {"work": "reports/p0/_work/e0b_timing", "n_total": 12000, "n_test": 2000}


def _patch(cond: str, cfg: dict) -> None:
    w = Path(cfg["work"]) / cond
    if A.WORK != w or V.WORK != w:
        A.WORK = V.WORK = w
        A._CACHE.clear()
    A.N_TEST = V.N_TEST = cfg["n_test"]


def configs() -> list[dict]:
    out = [dict(part="A", cond="K", shape=s, row=p, sensor=x, level="expected", summary="primary")
           for s in e0b.SHAPES for p in e0b.PRIMS for x in e0b.SENSORS]  # fmt: skip
    out += [dict(part="P", cond="K", shape=s, row=f"{p1}+{p2}", sensor="F", level="expected", summary="primary")
            for s in e0b.SHAPES for p1, p2 in itertools.combinations(e0b.PRIMS, 2)]  # fmt: skip
    return out


def run_one(args) -> dict:
    c, method, cond, cfg = args
    _patch(cond, cfg)
    r = V.run_one((c, method))
    assert r["n_train"] == cfg["n_total"] - cfg["n_test"], r["n_train"]
    r["cond"] = cond
    return r


def run_mis(args) -> dict:
    """Secondary: the guessing test fitted on T0 training data, scored on T0 (determinism check) and T1 / T2."""
    c, cfg = args
    _patch("T0", cfg)
    Y0, T0, vars_, formulas = V.data_for(c)
    n = cfg["n_total"] - cfg["n_test"]
    seed = zlib.crc32(("v2|" + A.key(c) + "GUESS").encode()) % (2**31)  # the GUESS fit's own seed
    lo, hi = V._bounds(vars_)
    pv = np.array([v.prior_var for v in vars_])
    g = G.GuessTest(pv, lo, hi, formulas=formulas, seed=seed).fit(Y0[:n], T0[:n])
    out = {"key": A.key(c), "T0": g.score(Y0[n:], T0[n:], seed=seed)}
    for cond in ("T1", "T2"):
        _patch(cond, cfg)
        Y1, T1, _, _ = V.data_for(c)
        assert np.array_equal(T0, T1) and Y0.shape == Y1.shape
        out[cond] = g.score(Y1[n:], T1[n:], seed=seed)
    scores = {k: {v.name: list(out[k].c[j]) for j, v in enumerate(vars_)} for k in ("T0", "T1", "T2")}
    return {"key": out["key"], **scores}


# ------------------------------------------------------------------ comparison (prereg §1.4–1.5)
def in_scope_hp(c) -> bool:
    """HP0-2 cells inside this study's scope: part A, condition K, the HP0-2 rows and theory columns."""
    hp_row = (c["row"], c["sensor"]) in A.HP_ROWS
    return c["part"] == "A" and c["cond"] == "K" and hp_row and c["var"] in A.THEORY_K_COLS


def change(v0: str, v1: str) -> str:
    if v0 == v1:
        return "same"
    if v0 == E.INCONCL:
        return "gained"
    if v1 == E.INCONCL:
        return "lost"
    if frozenset({v0, v1}) in M.CONTRA:
        return "contradictory_down" if RANK[v1] < RANK[v0] else "contradictory_up"
    return "downgrade" if RANK[v1] < RANK[v0] else "upgrade"


def material(c0: list, c1: list) -> str:
    """'loss' / 'gain' / '' for one measure: (est, lo, hi) under T0 and under the compared condition."""
    if c1[0] - c0[0] <= -MATERIAL and c1[2] < c0[1]:
        return "loss"
    if c1[0] - c0[0] >= MATERIAL and c1[1] > c0[2]:
        return "gain"
    return ""


def compare(cell0: dict, cell1: dict) -> dict:
    """§1.5 event components for one cell, T0 → X (X's fit-level sentinel gate is handled by the caller)."""
    mats = {"guess": material(cell0["g"], cell1["g"])}
    p0, p1 = cell0.get("g_pair"), cell1.get("g_pair")
    if cell0["verdict"] == E.JOINT and p0 is not None and p1 is not None:
        mats["pair"] = material(p0["c"], p1["c"])
    for m, k, cal in (("MDN", "c_mdn", "cal_mdn"), ("ABC", "c_abc", "cal_abc")):
        if cell0[cal] and cell1[cal]:  # judges calibrated (effective) under both conditions only (review finding 8)
            mats[m] = material(cell0[k], cell1[k])
    ch = change(cell0["verdict"], cell1["verdict"])
    cert_loss = cell0["verdict"] in CERT and cell1["verdict"] not in CERT  # review finding 2
    mat_loss = any(v == "loss" for v in mats.values())
    return {
        "change": ch,
        "material": mats,
        "cert_loss": cert_loss,
        "material_loss": mat_loss,
        "material_gain": any(v == "gain" for v in mats.values()),
        "event": cert_loss or mat_loss or ch in ("downgrade", "contradictory_down"),
        "d_guess": cell1["g"][0] - cell0["g"][0],
    }


def gate_ok(results: list[dict], cfgs: list[dict]) -> dict:
    """Fit-level sentinel gate (frozen `V.fit_sentinel_ok`) per fit key."""
    by = {(r["key"], r["method"]): r for r in results}
    out = {}
    for c in cfgs:
        k = A.key(c)
        bym = {m: by[(k, m)] for m in METHODS}
        out[k] = V.fit_sentinel_ok(bym, lambda n, bym=bym: [bym["MDN"]["vars"][n], dict(bym["ABC-reg"]["vars"][n])])
    return out


def fit_key(c) -> str:
    return A.key({f: c[f] for f in ("part", "cond", "shape", "row", "sensor", "level", "summary")})


def outcome(e_x: int, e_null: int, n_tested: int, n_gate: int, e_t2: int | None = None) -> str:
    """§1.5 decision for one condition against the null replicate."""
    if n_tested == 0 or n_gate >= INCOMPLETE_FRAC * n_tested:
        return "INCOMPLETE"
    if e_x == 0:
        return "ROBUST" if (e_t2 is None or e_t2 > 0) else "ROBUST (not shown sensitive; rule may be insensitive)"
    return "SENSITIVE" if e_x > e_null else "NOT DISTINGUISHABLE FROM NOISE"


def atlas_cells() -> dict:
    """The reported E0b v2 atlas (rule ii, §3.3 of identifiability_matrix_v2.md), keyed by (fit key, var)."""
    first = json.loads(FIRST.read_text())["cells"]
    new = json.loads(M12.read_text())["new_cells"]
    _, _, all_ids = M.select(first)
    merged, _ = M.merge(first, new, all_ids)
    return {M.cell_id(c): c for c in merged}


def data_checks(cfg: dict) -> dict:
    out = {}
    w = Path(cfg["work"])
    for shape in e0b.SHAPES:
        z = {c: np.load(w / c / f"A-K_{shape}.npz") for c in CONDS}
        assert len(z["T0"]["T"]) == cfg["n_total"]
        for c in CONDS[1:]:
            assert np.array_equal(z["T0"]["T"], z[c]["T"]), (shape, c)
            for p in e0b.PRIMS:
                assert np.array_equal(z["T0"][f"{p}/aborted"], z[c][f"{p}/aborted"]), (shape, c, p)
                d = z[c][f"{p}/delay"]
                if c == "T0n":
                    assert np.all(d == 0)
                else:
                    assert d.min() >= 0 and d[:, 1].max() <= TIMING[c]["pose_s"]
                    assert d[:, 0].max() <= TIMING[c]["force_s"] + 1e-9
                    assert np.allclose(d[:, 0] / 0.002, np.round(d[:, 0] / 0.002))  # force delay on the 2 ms grid
                    for s in e0b.SENSORS:  # the delays were applied: features differ from T0n (same noise seed)
                        diff = np.any(z[c][f"{p}/expected/{s}"] != z["T0n"][f"{p}/expected/{s}"], axis=1)
                        assert diff.mean() > 0.5, (shape, c, p, s, diff.mean())
        assert all(np.all(z["T0"][f"{p}/delay"] == 0) for p in e0b.PRIMS)
        out[shape] = {p: float(z["T0"][f"{p}/aborted"].mean()) for p in e0b.PRIMS}
    return out


def prereg_text() -> str:
    """The frozen part of the pre-registration: from "## 1. Pre-registration" up to "### 1.13 Freeze" (§1.13)."""
    t = PREREG.read_text()
    a, b = t.index("## 1. Pre-registration"), t.index("### 1.13 Freeze")
    assert a < b
    return t[a:b]


def check_freeze(data: bool = True) -> None:
    """Every file hashed in the freeze file is unchanged, the required files are all listed, and §1 is unchanged."""
    lines = [ln for ln in FREEZE.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    listed = {}
    prereg_sha = None
    for ln in lines:
        m = re.match(r"^([0-9a-f]{64})\s+(\S.*)$", ln)
        assert m, f"bad freeze line: {ln}"
        sha, path = m.groups()
        if path == "PREREG§1":
            prereg_sha = sha
            continue
        listed[path] = sha
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha, f"freeze mismatch: {path}"
    required = [
        "scripts/p0_e0b_timing_analyse.py",
        "scripts/p0_e0b_timing_simulate.py",
        "scripts/p0_e0b_v2_analyse.py",
        "scripts/p0_e0b_v2_m12.py",
        "scripts/p0_e0b_analyse.py",
        "src/gt/analysis/noise.py",
        "src/gt/analysis/e0b.py",
        "src/gt/analysis/estimators.py",
        "src/gt/analysis/guess.py",
        "tests/analysis/test_timing_sim.py",
        str(FIRST),
        str(M12),
    ]
    if data:
        required += [f"{CFG['work']}/{c}/A-K_{s}.npz" for c in CONDS for s in e0b.SHAPES]
        required += [f"{CFG['work']}/summary.json"]
    missing = [p for p in required if p not in listed]
    assert not missing, f"freeze file lacks {missing}"
    assert prereg_sha == hashlib.sha256(prereg_text().encode()).hexdigest(), "pre-registration §1 changed"


# ------------------------------------------------------------------ report
def _f3(c) -> str:
    return f"{c[0]:.2f} [{c[1]:.2f}, {c[2]:.2f}]"


def write_md(meta, checks, summ, rows, sent, mis, rep, hp) -> str:
    L = [
        "# E0b-T: sensor-timing check, results",
        "",
        "> **Scope (S4).** These results describe what is learnable **in principle** in the simulator under stated "
        "noise models, and validate the environment. They are **not** evidence that the Ground Truth model can learn "
        "these properties.",
        "",
        f"Generated {meta['date']} (wall clock {meta['wall_s'] / 60:.1f} min). Script SHA-256 "
        f"`{meta['script_sha'][:16]}…`. Pre-registration: `timing_check.md` §1 (SHA-256 `{meta['prereg_sha'][:16]}…`). "
        f"n_train = {meta['n_train']}, n_test = {meta['n_test']}.",
        "",
        "## Primary outcome (§1.5)",
        "",
        f"**T1: {summ['T1']['outcome']}** — {summ['T1']['cert_coverage']['testable']} of the "
        f"{summ['T1']['cert_coverage']['atlas']} atlas certificates (identifiable or joint) are T0 certificates and "
        f"so testable for certificate loss. T2 (descriptive): {summ['T2']['outcome']}.",
        "",
        f"T1 event cells: {summ['T1']['event_cells'] or 'none'}. T2: {summ['T2']['event_cells'] or 'none'}. "
        f"T0n: {summ['T0n']['event_cells'] or 'none'}.",
        "",
        "Atlas certificates: " + "; ".join(summ["T1"]["cert_coverage"]["cells"]) + ".",
        "",
        f"Paired T0n → T1 verdict changes, in-scope cells (descriptive): {summ['T1']['paired_T0n_T1']}.",
        "",
        "| Comparison | Tested cells | Gate-removed | Events | Certificate losses | Downgrades / contradictions ↓ | "
        "Material losses | Material gains | Upgrades / contradictions ↑ | Lost / gained (no event) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for x in COMPARE:
        s = summ[x]
        L.append(f"| T0 → {x} | {s['n_tested']} | {s['n_gate']} | **{s['events']}** | {s['cert_loss']} | "
                 f"{s['down']} | {s['mat_loss']} | {s['mat_gain']} | {s['up']} | "
                 f"{s['lost']} / {s['gained']} |")  # fmt: skip
    L += ["", "Tested cells: in-scope HP0-2 cells definite in both the atlas and T0 (§1.4).", "",
          "## Events and changes, per cell (tested cells; all comparisons)", "",
          "| Fit | Variable | Atlas | T0 | T0n | T1 | T2 | Guess T0 | Guess T0n | Guess T1 | Guess T2 | Event in |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        if not r["tested"]:
            continue
        ev = [x for x in COMPARE if r[x]["event"] or r[x]["gate_removed"]]
        changed = ev or any(r[x]["change"] != "same" for x in COMPARE)
        if not changed:
            continue
        evs = ", ".join(x + (" (gate)" if r[x]["gate_removed"] else "") for x in ev) or "—"
        L.append(
            f"| {r['fit']} | {r['var']} | {r['atlas']} | {r['T0']['verdict']} | "
            + " | ".join(r[x + "_verdict"] for x in COMPARE)
            + f" | {_f3(r['T0']['g'])} | "
            + " | ".join(_f3(r[x + "_g"]) for x in COMPARE)
            + f" | {evs} |"
        )
    L += ["", "## Untested in-scope cells (inconclusive in the atlas or under T0)", "",
          "| Fit | Variable | Atlas | T0 |", "|---|---|---|---|"]  # fmt: skip
    for r in rows:
        if r["hp"] and not r["tested"]:
            L.append(f"| {r['fit']} | {r['var']} | {r['atlas']} | {r['T0']['verdict']} |")
    L += ["", "## HP0-2-style recount within scope (descriptive)", "", "| Condition | definite / cells | "
          "variables identifiable or joint (lenient) |", "|---|---|---|"]  # fmt: skip
    for cond, h in hp.items():
        ok = [k for k, b in h["b"].items() if b["lenient"]]
        L.append(f"| {cond} | {h['n_definite']} / {h['n_cells']} | {', '.join(ok)} |")
    L += ["", "## Replication: T0 (fresh seeds) vs the reported E0b v2 atlas (rule ii)", "",
          f"In-scope HP0-2 cells: {rep['hp']}. All compared cells: {rep['all']}.", "",
          "## Secondary (Q3): unmodelled timing (guess trained on T0, scored on T1 / T2)", "",
          "Cells with T0 guess lower CI ≥ 0.75; the T0-trained guess re-scored on T0 equals the T0 GUESS cell "
          "(asserted). "
          "Fragile = lower CI under the delayed data < 0.75.", "",
          "| Fit | Variable | Guess T0 | T0-trained on T1 (Δ) | T0-trained on T2 (Δ) | Fragile T1 | Fragile T2 |",
          "|---|---|---|---|---|---|---|"]  # fmt: skip
    for m in mis:
        d1, d2 = m["T1"][0] - m["g0"][0], m["T2"][0] - m["g0"][0]
        L.append(f"| {m['fit']} | {m['var']} | {_f3(m['g0'])} | {_f3(m['T1'])} ({d1:+.2f}) | "
                 f"{_f3(m['T2'])} ({d2:+.2f}) | {'yes' if m['T1'][1] < 0.75 else ''} | "
                 f"{'yes' if m['T2'][1] < 0.75 else ''} |")  # fmt: skip
    L += ["", "## Sentinels", "", "| Condition | Sentinel | c true | guess mean ± sd | hybrid verdicts | MDN cal | "
          "ABC cal |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for cond, s in sent.items():
        for n, o in s.items():
            L.append(f"| {cond} | {n} | {o['c_true']:.3f} | {o['g_mean']:.3f} ± {o['g_sd']:.3f} | {o['hybrid']} | "
                     f"{o['cal_mdn']}/{o['n']} | {o['cal_abc']}/{o['n']} |")  # fmt: skip
    L += ["", "## Data checks (§1.6)", "", "θ and abort flags equal across conditions; T0/T0n delays 0; T1/T2 delays "
          "within range (asserted). Abort rates:", ""]  # fmt: skip
    for s, d in checks.items():
        L.append(f"- {s}: " + ", ".join(f"{p} {a:.3f}" for p, a in d.items()))
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workers", type=int, nargs="?", default=7)
    ap.add_argument("--work", default=CFG["work"])
    ap.add_argument("--n-total", type=int, default=CFG["n_total"])
    ap.add_argument("--n-test", type=int, default=CFG["n_test"])
    ap.add_argument("--out", default="reports/p0")
    ap.add_argument("--no-freeze", action="store_true", help="smoke test only")
    ap.add_argument("--fits", default="", help="smoke test only: keep fits whose key contains this text")
    a = ap.parse_args()
    study = not (
        a.no_freeze
        or a.fits
        or a.work != CFG["work"]
        or a.n_total != CFG["n_total"]
        or a.n_test != CFG["n_test"]
        or a.out != "reports/p0"
    )
    cfg = {"work": a.work, "n_total": a.n_total, "n_test": a.n_test}
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if study:
        check_freeze()
    checks = data_checks(cfg)
    cfgs = [c for c in configs() if a.fits in A.key(c)]
    jobs = [(c, m, cond, cfg) for cond in CONDS for c in cfgs for m in METHODS]
    jobs.sort(key=lambda j: {"MDN": 0, "GUESS": 1, "ABC-reg": 2}[j[1]])
    t0 = time.perf_counter()
    results = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_one, jobs, chunksize=1)):
            results.append(r)
            if (i + 1) % 30 == 0:
                print(f"{i + 1}/{len(jobs)} fits, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
        mis_res = pool.map(run_mis, [(c, cfg) for c in cfgs if c["part"] == "A"], chunksize=1)
    res_c = {cond: [r for r in results if r["cond"] == cond] for cond in CONDS}
    cells = {cond: V.combine_all(cfgs, res_c[cond]) for cond in CONDS}
    gates = {cond: gate_ok(res_c[cond], cfgs) for cond in CONDS}
    sent = {cond: V.sentinel_report(cfgs, res_c[cond]) for cond in CONDS}
    by = {cond: {M.cell_id(c): c for c in cells[cond]} for cond in CONDS}
    atlas = atlas_cells()
    rows = []
    for i, c0 in by["T0"].items():
        at = atlas.get(i, {}).get("verdict", "n/a")
        hp_ = in_scope_hp(c0)
        r = {"fit": " ".join(str(c0[k]) for k in ("part", "shape", "row", "sensor")), "var": c0["var"], "hp": hp_,
             "atlas": at, "tested": hp_ and at not in (E.INCONCL, "n/a") and c0["verdict"] != E.INCONCL,
             "T0": {"verdict": c0["verdict"], "g": c0["g"]}}  # fmt: skip
        for x in COMPARE:
            c1 = by[x][i]
            r[x] = compare(c0, c1)
            r[x]["gate_removed"] = not gates[x][fit_key(c0)]
            if r[x]["gate_removed"]:
                r[x]["event"] = False  # a gate failure is not a timing event: the cell is untested (§1.5)
            r[x + "_verdict"], r[x + "_g"] = c1["verdict"], c1["g"]
        rows.append(r)
    tested = [r for r in rows if r["tested"]]
    summ = {}
    for x in COMPARE:
        ch = collections.Counter(r[x]["change"] for r in tested if not r[x]["gate_removed"])
        summ[x] = {
            "n_tested": len(tested),
            "n_gate": sum(r[x]["gate_removed"] for r in tested),
            "events": sum(r[x]["event"] for r in tested),
            "event_cells": [
                f"{r['fit']} {r['var']}"
                + (" (noise-prone: also a T0n event)" if x != "T0n" and r["T0n"]["event"] else "")
                for r in tested
                if r[x]["event"]
            ],  # fmt: skip
            "cert_loss": sum(r[x]["cert_loss"] and not r[x]["gate_removed"] for r in tested),
            "down": ch["downgrade"] + ch["contradictory_down"],
            "up": ch["upgrade"] + ch["contradictory_up"],
            "mat_loss": sum(r[x]["material_loss"] and not r[x]["gate_removed"] for r in tested),
            "mat_gain": sum(r[x]["material_gain"] and not r[x]["gate_removed"] for r in tested),
            "lost": ch["lost"],
            "gained": ch["gained"],
            "changes": dict(ch),
        }
    e0 = summ["T0n"]["events"]
    summ["T0n"]["outcome"] = "(null replicate)"
    g0 = summ["T0n"]["n_gate"]
    summ["T2"]["outcome"] = outcome(summ["T2"]["events"], e0, len(tested), max(summ["T2"]["n_gate"], g0))
    summ["T1"]["outcome"] = outcome(
        summ["T1"]["events"], e0, len(tested), max(summ["T1"]["n_gate"], g0), summ["T2"]["events"]
    )
    # §1.5 coverage qualifier: atlas certificates (identifiable / joint) that are also T0 certificates
    cert_atlas = [r for r in rows if r["hp"] and r["atlas"] in CERT]
    cert_cov = {
        "atlas": len(cert_atlas),
        "testable": sum(r["T0"]["verdict"] in CERT for r in cert_atlas),
        "cells": [f"{r['fit']} {r['var']}: atlas {r['atlas']}, T0 {r['T0']['verdict']}" for r in cert_atlas],
    }
    summ["T1"]["cert_coverage"] = cert_cov
    # descriptive paired comparison T0n → T1 (same noise seed; differs by timing only)
    paired = collections.Counter()
    for i, cn in by["T0n"].items():
        c1 = by["T1"][i]
        if in_scope_hp(cn):
            paired[change(cn["verdict"], c1["verdict"])] += 1
    summ["T1"]["paired_T0n_T1"] = dict(paired)
    rep = {"hp": collections.Counter(), "all": collections.Counter()}
    for i, c0 in by["T0"].items():
        if i in atlas:
            ch = change(atlas[i]["verdict"], c0["verdict"])
            rep["all"][ch] += 1
            if in_scope_hp(c0):
                rep["hp"][ch] += 1
    rep = {k: dict(v) for k, v in rep.items()}
    hp = {cond: A.hp02(cells[cond]) for cond in CONDS}
    for h in hp.values():  # out-of-scope groups (g, relations) are not sampled here
        h["b"] = {k: b for k, b in h["b"].items() if b["shapes_sampled"]}
    mis_by = {m["key"]: m for m in mis_res}
    mis = []
    for c0 in by["T0"].values():
        if c0["part"] == "A" and c0["g"][1] >= V.HI:
            m = mis_by[fit_key(c0)]
            assert np.allclose(m["T0"][c0["var"]], c0["g"]), ("determinism", fit_key(c0), c0["var"])
            mis.append({"fit": " ".join(str(c0[f]) for f in ("shape", "row", "sensor")), "var": c0["var"],
                        "g0": c0["g"], "T1": m["T1"][c0["var"]], "T2": m["T2"][c0["var"]]})  # fmt: skip
    meta = {"date": time.strftime("%Y-%m-%d %H:%M"), "wall_s": time.perf_counter() - t0, "study": study,
            "n_train": cfg["n_total"] - cfg["n_test"], "n_test": cfg["n_test"],
            "script_sha": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "prereg_sha": hashlib.sha256(prereg_text().encode()).hexdigest()}  # fmt: skip
    (out_dir / "timing_check_results.json").write_text(
        json.dumps(
            {
                "meta": meta,
                "summary": summ,
                "replication": rep,
                "hp02_scope": hp,
                "data_checks": checks,
                "rows": rows,
                "misspecified": mis,
                "sentinels": sent,
                "gates": gates,
                "cells": cells,
                "fits": results,
                "mis_fits": mis_res,
            },
            default=float,
        )  # fmt: skip
    )
    (out_dir / "timing_check_results.md").write_text(write_md(meta, checks, summ, rows, sent, mis, rep, hp))
    if study:
        check_freeze()
    print(json.dumps({x: {k: v for k, v in s.items() if k != "changes"} for x, s in summ.items()}, indent=1))


if __name__ == "__main__":
    main()
