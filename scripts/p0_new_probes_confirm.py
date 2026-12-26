"""E0c-N confirmatory test of the new actions. Pre-registration: reports/p0/new_probes.md §1.

export OMP_NUM_THREADS=1 PYTHONPATH=src:scripts
.venv/bin/python scripts/p0_new_probes_confirm.py freeze              (after review, before simulating)
.venv/bin/python scripts/p0_new_probes_simulate.py main 7 N_PER_SHAPE
.venv/bin/python scripts/p0_new_probes_confirm.py run main WORKERS    (checks the freeze; `run dev2` rehearses)
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np
import scipy
from p0_new_probes_analyse import NAMES, OWN, REF, ROCK, SIG, WORK, load, matrix
from p0_new_probes_simulate import SRC, read_chunk, source_stamp

from gt.analysis import e0b, newprobes
from gt.analysis.estimators import bootstrap_ci
from gt.analysis.guess import StackedGuessTest
from gt.analysis.sentinels import ideal_c, sentinels_ok

REPORT = Path("reports/p0/new_probes.md")
FREEZE = WORK / "confirm_freeze.json"
BAR, NEAR = 0.75, 0.77
MU_T_CEILING = 0.097  # exact c of log μ_T when only the product μ_s·μ_T is known, perfectly (review 24)
N_MAIN = 3000  # objects per shape
MAX_ERRORS = 0.01  # share of simulator errors per shape above which the run is void
# set -> (actions, wrist-torque noise lever in m; None: no torque sensor)
SETS = {
    "own": (OWN, None),
    "own+puck": (OWN + REF, None),
    "own+torque": (OWN, newprobes.LEVER_M),
    "full": (OWN + REF, newprobes.LEVER_M),
    "own+rock": (OWN + ROCK, None),
    "full 2.5cm": (OWN + REF, 0.025),
    "full 10cm": (OWN + REF, 0.1),
    "full 20cm": (OWN + REF, 0.2),
}
FORMULAS = {"log_m": "log m", "log_mu_s": "log μs", "log_mu_T": "log μT", "log_g": "log g", "log_mu_r": "log μr"}


def primary(shape):
    """Pre-registered claims: (claim, set, properties)."""
    com = {"box": ("c_x", "c_y", "c_z"), "cylinder": ("c_z",), "sphere": ()}[shape]
    out = [("C1 puck", "own+puck", ("log_mu_T", "log_g", "log_m", "log_mu_s")), ("C2 torque", "own+torque", com)]
    if shape != "box":
        out.append(("C3 rolling", "own", ("log_mu_r",)))
        out.append(("C4 CoM by rolling", "own", ("c_ecc",) if shape == "sphere" else ("c_x", "c_y")))
    return [c for c in out if c[2]]


def one(a):
    """Fit one sensor/action set for one shape; returns per-object squared errors on the test rows."""
    mode, shape, sname = a
    probes, lever = SETS[sname]
    rows, errs = load(mode, shape)
    if lever is not None:
        rows = [{**r, "tq": {p: r["tq_sweep"][p][lever] if r["tq_sweep"].get(p) else v
                             for p, v in r["tq"].items()}} for r in rows]  # fmt: skip
    vs = e0b.variables(shape, "G")
    names = [v.name for v in vs] + NAMES
    n = len(rows)
    rng = np.random.default_rng(777 + e0b.SHAPES.index(shape))
    S = np.c_[rng.normal(size=(n, 2)), rng.uniform(-1, 1, (n, 2))]
    obs = np.c_[S[:, 0] + SIG * rng.normal(size=n), S[:, 3] + SIG * rng.normal(size=n)]
    T = np.c_[np.array([[r["theta"][v.name] for v in vs] for r in rows]), S]
    pv = np.r_[[v.prior_var for v in vs], 1, 1, 1 / 3, 1 / 3]
    lo = np.r_[[v.lo for v in vs], -np.inf, -np.inf, -1, -1]
    hi = np.r_[[v.hi for v in vs], np.inf, np.inf, 1, 1]
    k = int(0.8 * n)
    Y, ix = matrix(rows, shape, probes, lever is not None, k)
    Y = np.c_[Y, obs]
    form = FORMULAS | ({"c_x": "roll cx", "c_y": "roll cy"} if shape == "cylinder" else {"c_ecc": "c ecc"})
    fm = {names.index(v): (lambda A, c=ix[f]: A[:, c]) for v, f in form.items() if f in ix and v in names}
    t0 = time.time()
    g = StackedGuessTest(pv, lo, hi, formulas=fm, seed=0, robust=True).fit(Y[:k], T[:k])
    r = g.score(Y[k:], T[k:], seed=0)
    ideal = ideal_c({s: S[k:, j] for j, s in enumerate(NAMES)}, obs[k:, 0], obs[k:, 1], SIG)  # gate v2 (D-152)
    gate = sentinels_ok({s: r.c[names.index(s)][0] for s in NAMES}, ideal)
    se = (g._pred(Y[k:]) - T[k:]) ** 2 / pv
    miss = {p: float(np.mean([bool(q["abort"].get(p)) for q in rows])) for p in rows[0]["abort"]}
    return {"shape": shape, "set": sname, "n": n, "sim_errors": len(errs), "sec": time.time() - t0, "abort": miss,
            "gate": gate, "ideal": ideal,
            "g": {v: [float(x) for x in r.c[j]] for j, v in enumerate(names)},
            "by": dict(zip(names, r.chosen, strict=True)),
            "se": {v: se[:, j] for j, v in enumerate(names)}}  # fmt: skip


def verdicts(res):
    R = {(r["shape"], r["set"]): r for r in res}
    gate = {f"{a}/{b}": r["gate"] for (a, b), r in R.items()}
    out = {"gate": gate, "claims": {}, "headline": {}, "controls": {}, "rock": {}}
    for sh in e0b.SHAPES:
        for claim, s, props in primary(sh):
            for p in props:
                g, ok = R[sh, s]["g"][p], gate[f"{sh}/{s}"]
                shown = bool(ok and g[1] >= BAR)
                out["claims"][f"{claim} | {sh} | {p}"] = {"g": g, "gate": ok, "shown": shown,
                                                          "near_bar": bool(shown and g[1] < NEAR)}  # fmt: skip
        real = [v.name for v in e0b.variables(sh, "G")]
        low = min((R[sh, "full"]["g"][p][1], p) for p in real)
        out["headline"][sh] = {"min": low, "shown": bool(gate[f"{sh}/full"] and low[0] >= BAR)}
        for s in ("own", "own+torque"):  # μ_T without the puck
            g, ok = R[sh, s]["g"]["log_mu_T"], gate[f"{sh}/{s}"]
            out["controls"][f"{sh}/{s}"] = {
                "g": g,
                "read": ok,
                "leak": g[1] > MU_T_CEILING,
                "ok": bool(ok and g[2] <= 0.25),
            }
        if sh != "box":
            for p in ("log_mu_r", *(("c_ecc",) if sh == "sphere" else ("c_x", "c_y"))):
                d = R[sh, "own"]["se"][p] - R[sh, "own+rock"]["se"][p]
                ci = [float(x) for x in bootstrap_ci(d, np.mean, seed=1)]
                read = gate[f"{sh}/own"] and gate[f"{sh}/own+rock"]
                out["rock"][f"{sh} | {p}"] = {"gain": ci, "read": read} | (
                    {"helps": bool(read and ci[1] > 0)} if p == "log_mu_r" else {"descriptive": True})  # fmt: skip
    need = [f"C1 puck | {sh} | {p}" for sh in e0b.SHAPES for p in ("log_mu_T", "log_g")]
    need += [f"C3 rolling | {sh} | log_mu_r" for sh in ("cylinder", "sphere")]
    gaps = [k for k in need if not out["claims"][k]["shown"]]
    void = any(c["leak"] for c in out["controls"].values())
    out["control_ok"] = all(c["ok"] for c in out["controls"].values())
    out["primary"] = {"outcome": "VOID" if void else "FAIL" if gaps else "PASS", "not_shown": gaps}
    return out


def show(res, v):
    for sh in e0b.SHAPES:
        rs = [r for r in res if r["shape"] == sh]
        print(f"\n{sh}: n {rs[0]['n']}, simulator errors {rs[0]['sim_errors']}, failed actions "
              + ", ".join(f"{p} {x:.3f}" for p, x in rs[0]["abort"].items()))  # fmt: skip
        print(f"{'':10s}" + "".join(f"{r['set']:>14s}" for r in rs))
        for p in rs[0]["g"]:
            print(f"{p:10s}" + "".join(f"{r['g'][p][0]:7.2f}[{r['g'][p][1]:5.2f}]" for r in rs))
    for k in ("claims", "headline", "controls", "rock"):
        print(f"\n{k}")
        for a, b in v[k].items():
            print("  ", a, b)
    print("\nPRIMARY:", v["primary"], "| control ok:", v["control_ok"])
    print("sentinel gate failures:", [k for k, ok in v["gate"].items() if not ok])


def prereg_sha():
    t = REPORT.read_text()
    return hashlib.sha256(t[t.index("## 1. ") : t.index("### 1.9 Freeze")].encode()).hexdigest()


def frozen_files():
    extra = [Path("scripts") / f"p0_new_probes_{n}.py" for n in ("confirm", "analyse", "simulate")]
    extra += [Path("src/gt/analysis") / f"{n}.py" for n in ("guess", "estimators", "sentinels")]
    return sorted({*SRC, *Path("src/gt/lab").glob("*.py"), *extra})


def freeze_record():
    cc = subprocess.run(["cc", "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    return {"prereg": prereg_sha(), "stamp": source_stamp(), "n": N_MAIN,
            "versions": {"python": platform.python_version(), "platform": platform.platform(), "cc": cc,
                         "mujoco": mujoco.__version__, "numpy": np.__version__, "scipy": scipy.__version__},
            "files": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in frozen_files()}}  # fmt: skip


def check_freeze():
    """The freeze record, if nothing it covers has changed since (text, code, versions, sample size)."""
    want, now = json.loads(FREEZE.read_text()), freeze_record()
    diff = [k for k in want if k != "files" and want[k] != now[k]]
    diff += [f for f in want["files"] if want["files"][f] != now["files"].get(f)]
    assert not diff, f"changed since the freeze: {diff}"
    return want


def main():
    if sys.argv[1] == "freeze":
        assert not FREEZE.exists(), "already frozen"
        assert not (WORK / "main").exists(), "confirmatory data already exist"
        FREEZE.write_text(json.dumps(freeze_record(), indent=1))
        return print("frozen", prereg_sha()[:16], source_stamp())
    mode, workers = sys.argv[2], int(sys.argv[3])
    if mode == "main":
        want = check_freeze()
        for sh in e0b.SHAPES:
            chunks = [read_chunk(f) for f in sorted((WORK / "main").glob(f"{sh}_*.pkl"))]
            assert {c["stamp"] for c in chunks} == {want["stamp"]}, f"{sh}: chunks not made by the frozen code"
            rows = [r for c in chunks for r in c["rows"]]
            assert len(rows) == N_MAIN, f"{sh}: simulation incomplete"
            assert sum("error" in r for r in rows) <= MAX_ERRORS * N_MAIN, f"{sh}: too many simulator errors"
    jobs = [(mode, sh, s) for s in SETS for sh in e0b.SHAPES if not (sh == "box" and "rock" in s)]
    with Pool(workers) as p:
        res = p.map(one, jobs, chunksize=1)
    v = verdicts(res)
    show(res, v)
    keep = [{k: x for k, x in r.items() if k != "se"} for r in res]
    path = Path("reports/p0/new_probes_results.json") if mode == "main" else WORK / f"confirm_{mode}.json"
    path.write_text(json.dumps({"mode": mode, "verdicts": v, "fits": keep}, indent=1))


if __name__ == "__main__":
    main()
