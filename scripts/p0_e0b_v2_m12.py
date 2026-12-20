"""E0b v2, D-144: the pre-registered single re-run of inconclusive HP0-2 cells with M = 12,000 (10,000 + 2,000).

Pre-registration: `reports/p0/identifiability_matrix_v2.md` §3 (written before any M = 12,000 data was analysed).
Re-uses the frozen v2 analysis unchanged (`p0_e0b_v2_analyse`: estimators, guess, hybrid rule, sentinels, theory);
only the data folder (12,000 objects per stratum) and the held-out size (2,000) differ.

Scope: every fit (part, cond, shape, row, sensor; expected noise; primary summary) that holds at least one HP0-2 cell
that was inconclusive in the first run. All three methods are re-fitted on the full 12,000-object data. The first-run
inconclusive HP0-2 cells take the re-run verdict; every other cell keeps its first-run verdict. HP0-2 (a) and (b) are
then recomputed with the frozen `p0_e0b_analyse.hp02`.

Run from the repo root:  PYTHONPATH=src:scripts .venv/bin/python scripts/p0_e0b_v2_m12.py 7
"""

import collections
import hashlib
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import p0_e0b_analyse as A
import p0_e0b_v2_analyse as V

from gt.analysis import e0b
from gt.analysis import estimators as E

WORK = Path("reports/p0/_work/e0b_v2_m12")
N_TEST = 2000
N_TOTAL = 12000
N_FIRST = 6000
FIRST = Path("reports/p0/identifiability_matrix_v2_results.json")
OUT = Path("reports/p0")
PREREG = Path("reports/p0/identifiability_matrix_v2.md")
CONTRA = {frozenset({E.IDENT, E.NOT_IDENT}), frozenset({E.JOINT, E.NOT_IDENT})}  # contradictory definite pairs


def _patch() -> None:
    """Point the frozen v2 analysis at the 12,000-object data with a 2,000-object held-out set."""
    A.WORK = WORK
    V.WORK = WORK
    A.N_TEST = N_TEST
    V.N_TEST = N_TEST
    A._CACHE.clear()


_patch()  # module level, so spawned workers are patched too


def run_one(args) -> dict:
    if A.WORK != WORK or V.N_TEST != N_TEST:  # defensive; the module-level patch normally covers workers
        _patch()
    r = V.run_one(args)
    assert r["n_train"] == N_TOTAL - N_TEST, r["n_train"]
    return r


def hp_set(cells) -> list[dict]:
    """The 188 HP0-2 cells, exactly as the frozen `A.hp02` selects them."""
    out = []
    for c in cells:
        if c["level"] != "expected" or c["summary"] != "primary":
            continue
        rs = (c["row"], c["sensor"])
        if (
            (c["part"] == "A" and c["cond"] == "K" and rs in A.HP_ROWS and c["var"] in A.THEORY_K_COLS)
            or (c["part"] == "A" and c["cond"] == "G" and rs in A.HP_ROWS and c["var"] == "log_g")
            or (c["part"] == "R" and rs in A.HP_REL.get(c["var"], []))
        ):
            out.append(c)
    return out


def cell_id(c) -> tuple:
    return (A.key(c), c["var"])


def fit_cfg(c) -> dict:
    """The fit config a cell came from: continuous fits cover all variables; relation fits are one variable each."""
    cfg = {k: c[k] for k in ("part", "cond", "shape", "row", "sensor", "level", "summary")}
    if c["part"] == "R":
        cfg["var"] = c["var"]
    return cfg


def select(first_cells) -> tuple[list[dict], set, set]:
    """Fits to re-run; ids of first-run inconclusive HP0-2 cells (rule i); all HP0-2 cell ids in them (rule ii)."""
    hp = hp_set(first_cells)
    assert len(hp) == 188, len(hp)
    inc = [c for c in hp if c["verdict"] == E.INCONCL]
    cfgs = {A.key(fit_cfg(c)): fit_cfg(c) for c in inc}
    all_ids = {cell_id(c) for c in hp if A.key(fit_cfg(c)) in cfgs}
    return [cfgs[k] for k in sorted(cfgs)], {cell_id(c) for c in inc}, all_ids


def merge(first_cells, new_cells, inc_ids, hp_ids=frozenset()) -> tuple[list[dict], dict]:
    """Replace the cells in `inc_ids` by their re-run cells; summarise re-run consistency for the others
    (HP0-2 cells, `hp_ids`, counted separately from supplementary cells)."""
    new = {cell_id(c): c for c in new_cells}
    merged, stats = [], collections.Counter()
    for c in first_cells:
        i = cell_id(c)
        if i in inc_ids:
            n = new[i]
            merged.append(
                {**n, "rerun": True, "verdict_first": c["verdict"], "reason_first": c["reason"], "g_first": c["g"]}
            )
            stats["replaced"] += 1
            stats["now_definite" if n["verdict"] != E.INCONCL else "still_inconclusive"] += 1
        else:
            merged.append(c)
            if i in new:  # a first-run cell in a re-run fit that is not replaced: consistency check only
                n = new[i]
                pre = "hp02_" if i in hp_ids else "supp_"
                if c["verdict"] == n["verdict"]:
                    stats[pre + "same"] += 1
                elif E.INCONCL in (c["verdict"], n["verdict"]):
                    stats[pre + "definite_vs_inconclusive"] += 1
                elif frozenset({c["verdict"], n["verdict"]}) in CONTRA:
                    stats[pre + "contradictory"] += 1
                else:
                    stats[pre + "adjacent_change"] += 1
    assert stats["replaced"] == len(inc_ids)
    return merged, dict(stats)


def final_verdict(hp_i: dict, hp_ii: dict) -> dict:
    """§3.3: a criterion passes only if it passes under both rule (i) and rule (ii); if they differ it is "fragile"."""
    out = {}
    for k in ("a_pass", "b_pass"):
        out[k] = hp_i[k] and hp_ii[k]
        out[k.replace("pass", "fragile")] = hp_i[k] != hp_ii[k]
    out["pass"] = out["a_pass"] and out["b_pass"]
    return out


def data_checks(cfgs) -> dict:
    """§3.2: the first 6,000 rows of every 12,000-object file equal the first-run file; new-row abort rates."""
    out = {}
    for part, shape in sorted({("R" if c["part"] == "R" else "A-" + c["cond"], c["shape"]) for c in cfgs}):
        d = A.load(part, shape)
        assert len(d["T"]) == N_TOTAL, (part, shape, len(d["T"]))
        with np.load(Path("reports/p0/_work/e0b_v2") / f"{part}_{shape}.npz") as z:
            for k in z.files:
                same = np.array_equal(z[k], d[k]) if k == "T_names" else np.array_equal(z[k], d[k][:N_FIRST])
                assert same, (part, shape, k)
        prims = e0b.REL_PRIMS if part == "R" else e0b.PRIMS
        out[f"{part}/{shape}"] = {
            p: [float(d[f"{p}/aborted"][:N_FIRST].mean()), float(d[f"{p}/aborted"][N_FIRST:].mean())] for p in prims
        }
    return out


def write_md(meta, hp, stats, sent, rows, results, hp_ii=None, fin=None, checks=None) -> str:
    L = [
        "# E0b v2: M = 12,000 re-run of inconclusive HP0-2 cells (D-144)",
        "",
        "> **Scope (S4).** These results describe what is learnable **in principle** in the simulator under stated "
        "noise models, and validate the environment. They are **not** evidence that the Ground Truth model can learn "
        "these properties.",
        "",
        f"Generated {meta['date']} (wall clock {meta['wall_s'] / 60:.1f} min). Script SHA-256 "
        f"`{meta['script_sha'][:16]}…`. Pre-registration: `identifiability_matrix_v2.md` §3.",
        "",
        f"Re-run fits: {meta['n_fits']} (× 3 methods), n_train = {N_TOTAL - N_TEST}, n_test = {N_TEST}.",
        "",
        "D-139 secondary figures are **first-run only** (§2.2); they were not re-run.",
        "",
        "## HP0-2 after the re-run (hybrid rule)",
        "",
    ]
    if fin is not None:

        def pf(ok, fragile):
            return "PASS" if ok else ("FAIL (fragile: the two rules disagree)" if fragile else "FAIL")

        L += [
            "**Decisive (§3.3: a criterion passes only under both rules):** "
            f"(a) {pf(fin['a_pass'], fin['a_fragile'])}; (b) {pf(fin['b_pass'], fin['b_fragile'])}; "
            f"**HP0-2 overall: {'PASS' if fin['pass'] else 'FAIL'}**.",
            "",
            f"- Rule (ii), all {stats.get('ii_replaced', 0)} HP0-2 cells in the re-run fits re-scored: (a) "
            f"**{hp_ii['n_definite']} / {hp_ii['n_cells']} = {hp_ii['frac_definite']:.1%}** "
            f"{'PASS' if hp_ii['a_pass'] else 'FAIL'}; (b) {'PASS' if hp_ii['b_pass'] else 'FAIL'}. "
            f"Inconclusive reasons: {hp_ii['inconclusive_reasons']}.",
            "",
            "Rule (i), only the first-run inconclusive cells replaced:",
            "",
        ]
    L += [
        f"- (a) definite: **{hp['n_definite']} / {hp['n_cells']} = {hp['frac_definite']:.1%}** (criterion ≥ 80%): "
        f"**{'PASS' if hp['a_pass'] else 'FAIL'}**. Inconclusive reasons: {hp['inconclusive_reasons']}.",
        f"- (b) every variable identifiable or joint by ≥ 1 set: **{'PASS' if hp['b_pass'] else 'FAIL'}**",
        f"- **HP0-2 overall: {'PASS' if hp['pass'] else 'FAIL'}**",
        "",
        "| Variable | Lenient | Strict | Identified by |",
        "|---|---|---|---|",
    ]
    for v, b in hp["b"].items():
        L.append(f"| {v} | {'yes' if b['lenient'] else 'NO'} | {'yes' if b['strict'] else 'no'} | "
                 f"{'; '.join(b['by'][:6])}{' …' if len(b['by']) > 6 else ''} |")  # fmt: skip
    L += ["", f"Re-run accounting: {stats}", "", "## Re-run cells (first-run inconclusive HP0-2 cells)", "",
          "| Fit | Variable | Theory | First run | Re-run | Guess first | Guess [lo, hi] | MDN [lo, hi] | ABC [lo, hi] "
          "| cal M/A |",
          "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    f3 = "{:.2f} [{:.2f}, {:.2f}]"
    for c in rows:
        L.append(
            f"| {c['part']} {c['cond']} {c['shape']} {c['row']} {c['sensor']} | {c['var']} | {c['theory']} | "
            f"? ({c['reason_first']}) | {c['verdict']}{' (' + c['reason'] + ')' if c['reason'] else ''} | "
            f"{c['g_first'][0]:.2f} | {f3.format(*c['g'][:3])} | {f3.format(*c['c_mdn'][:3])} | "
            f"{f3.format(*c['c_abc'][:3])} | "
            f"{int(bool(c['cal_mdn']))}/{int(bool(c['cal_abc']))} |"
        )
    L += ["", "## Sentinels in the re-run fits (continuous fits)", "",
          "| Sentinel | c true | guess mean ± sd | hybrid verdicts | MDN calibrated | ABC calibrated |",
          "|---|---|---|---|---|---|"]  # fmt: skip
    for n, o in sent.items():
        L.append(f"| {n} | {o['c_true']:.3f} | {o['g_mean']:.3f} ± {o['g_sd']:.3f} | {o['hybrid']} | "
                 f"{o['cal_mdn']}/{o['n']} | {o['cal_abc']}/{o['n']} |")  # fmt: skip
    for m in ("MDN", "ABC-reg"):
        rs = [r for r in results if r["method"] == m and "sentinels_ok" in r and r["key"].split("|")[0] != "R"]
        L.append(f"- {m}: sentinels passed in {sum(bool(r['sentinels_ok']) for r in rs)} / {len(rs)} continuous fits.")
    if checks is not None:
        L += ["", "## Data checks (§3.2)", "",
              "First 6,000 rows of every 12,000-object file equal the first-run file (asserted). "
              "Abort rates, first 6,000 → new 6,000:", ""]  # fmt: skip
        for s, d in checks.items():
            L.append(f"- {s}: " + ", ".join(f"{p} {a:.3f} → {b:.3f}" for p, (a, b) in d.items()))
    return "\n".join(L) + "\n"


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    V.check_sim_freeze()
    first = json.loads(FIRST.read_text())
    cfgs, inc_ids, all_ids = select(first["cells"])
    checks = data_checks(cfgs)
    jobs = [(c, m) for c in cfgs for m in ("MDN", "ABC-reg", "GUESS")]
    jobs.sort(key=lambda j: {"MDN": 0, "GUESS": 1, "ABC-reg": 2}[j[1]])
    t0 = time.perf_counter()
    with Pool(workers) as pool:
        results = []
        for i, r in enumerate(pool.imap_unordered(run_one, jobs, chunksize=1)):
            results.append(r)
            if (i + 1) % 10 == 0:
                print(f"{i + 1}/{len(jobs)} fits, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    new_cells = V.combine_all(cfgs, results)
    merged, stats = merge(first["cells"], new_cells, inc_ids, all_ids)
    hp = A.hp02(merged)
    merged_ii, stats_ii = merge(first["cells"], new_cells, all_ids)
    hp_ii = A.hp02(merged_ii)
    stats["ii_replaced"] = stats_ii["replaced"]
    fin = final_verdict(hp, hp_ii)
    sent = V.sentinel_report(cfgs, results)
    rows = [c for c in merged if c.get("rerun")]
    meta = {"date": time.strftime("%Y-%m-%d %H:%M"), "wall_s": time.perf_counter() - t0, "n_fits": len(cfgs),
            "script_sha": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "first_run_sha": hashlib.sha256(FIRST.read_bytes()).hexdigest()}  # fmt: skip
    (OUT / "identifiability_matrix_v2_m12_results.json").write_text(
        json.dumps(
            {
                "meta": meta,
                "hp02": hp,
                "hp02_rule_ii": hp_ii,
                "final": fin,
                "data_checks": checks,
                "stats": stats,
                "sentinels": sent,
                "rerun_cells": rows,
                "new_cells": new_cells,
                "fits": results,
            },
            default=float,
        )  # fmt: skip
    )
    (OUT / "identifiability_matrix_v2_m12_results.md").write_text(
        write_md(meta, hp, stats, sent, rows, results, hp_ii, fin, checks)
    )
    brief = {"final": fin, "stats": stats}
    brief["rule_i"] = {k: v for k, v in hp.items() if k != "b"}
    brief["rule_ii"] = {k: v for k, v in hp_ii.items() if k != "b"}
    print(json.dumps(brief, indent=1, default=float))


if __name__ == "__main__":
    main()
