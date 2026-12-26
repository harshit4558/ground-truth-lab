"""E0c-N analysis: guessing-test certificates for the new probes, by sensing/reference set.

OMP_NUM_THREADS=1 PYTHONPATH=src:scripts .venv/bin/python scripts/p0_new_probes_analyse.py {pilot3|main} SHAPE
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from p0_new_probes_simulate import read_chunk

from gt.analysis import e0b, fullcond, newprobes
from gt.analysis.guess import GuessTest

WORK = Path("reports/p0/_work/new_probes")
OWN = ("inspect", "drag", "roll", "vib")
ROCK = ("rock", "rollrock")
REF = ("refhold", "refdrag")
# set name -> (probes, wrist torque used)
SETS = {"inspect": (("inspect",), False), "drag": (("drag",), False), "roll": (("roll",), False),
        "vib": (("vib",), False),
        "own": (OWN, False), "own+torque": (OWN, True), "own+ref": (OWN + REF, False),
        "own+torque+ref": (OWN + REF, True), "own+rock": (OWN + ROCK, False),
        "own+rock+torque+ref": (OWN + ROCK + REF, True)}  # fmt: skip
NAMES = ["s_pos", "s_null", "s_unull", "s_mid"]
SIG = 0.3
TILT_RAD = 0.05


def load(mode, shape):
    chunks = [read_chunk(f) for f in sorted((WORK / mode).glob(f"{shape}_*.pkl"))]
    if len({c["stamp"] for c in chunks}) > 1:
        raise RuntimeError("chunks from different source versions")
    rows = [r for c in chunks for r in c["rows"]]
    return [r for r in rows if "error" not in r], [r for r in rows if "error" in r]


def _log(x):
    return np.log(np.clip(x, 0.02, None))


def lever_columns(rows, shape):
    """Wrist torque ÷ weight is a lever arm. In units of the CoM coordinate's own scale (feasible half-extent), the
    level hold gives (c_x, c_y) and the 60° tilt gives grip height minus c_z, up to constant factors."""
    size = np.array([r["ctx"] for r in rows])
    fe = np.array([e0b._feasible(shape, tuple(s)) for s in size]) * e0b.WEIGHT_FRACTION
    q = np.array([r["tq"]["inspect"] for r in rows])
    ins = np.array([r["x"]["inspect"] for r in rows])
    f, H, t = fe[:, 2], size[:, -1] + 0.008, -q[:, 3]  # H: grip point (probe centre) above the shape centre
    lev = ins[:, 5] * q[:, 0] + ins[:, 6] * q[:, 1]  # level-hold lever along the tilt direction (world frame)
    tau = t * np.exp(ins[:, 0])  # torque in the tilted hold: the soft wrist droops in proportion
    c = {"cx": q[:, 0] / fe[:, 0], "cy": q[:, 1] / fe[:, 1]}
    for i, a in enumerate((t / f, H / f, lev / f)):
        c |= {f"z{i}": a, f"z{i}τ": a * tau, f"z{i}ττ": a * tau**2}
    return c | {"τ": tau}


def derived(X, probes):
    """Physics-formula columns computed from the observed features only (missing values stay NaN)."""
    c = {}
    if "inspect" in probes:
        W = np.exp(X["inspect"][:, 0])
        c["log m|g=1"] = X["inspect"][:, 0] - np.log(newprobes.G0)
        if "drag" in probes:
            d = X["drag"]
            a, b = d[:, 1] / np.clip(d[:, 0] + W, 0.1, None), d[:, 4] / np.clip(d[:, 3] + W, 0.1, None)
            # prefer the stroke with less seen tilt (tipping, not sliding); average them when they are similar
            t = d[:, 10] - d[:, 9]
            best = np.where(t > TILT_RAD, a, np.where(t < -TILT_RAD, b, (a + b) / 2))
            c["log μsμT"], c["log μsμT 0"], c["log μsμT 1"] = _log(best), _log(a), _log(b)
    p = "rollrock" if "rollrock" in probes else "roll" if "roll" in probes else None
    if p:
        c["log μr"] = X[p][:, 0]
        e = np.exp(X[p][:, 1]) / e0b.WEIGHT_FRACTION  # CoM offset ÷ radius
        c["c ecc"] = e * math.sqrt(3)  # used for spheres only
        if p == "rollrock" or X[p].shape[1] == newprobes.N_FEAT["roll"][0] + 1:
            phi = X[p][:, 2]  # direction of the offset; older chunks (pilot3, active1) hold something else here
            c["roll cx"], c["roll cy"] = e * math.sqrt(2) * np.cos(phi), -e * math.sqrt(2) * np.sin(phi)  # cylinders
    if "refhold" in probes:
        wr = np.exp(X["refhold"][:, 0])
        c["log g"] = np.log(wr / newprobes.REF_MASS / newprobes.G0)
        d = X["refdrag"]
        r = (d[:, 1] + d[:, 4]) / np.clip(d[:, 0] + d[:, 3] + 2 * wr, 0.1, None)
        c["log μT"] = _log(r / newprobes.REF_MU)
        c["log m"] = c["log m|g=1"] - c["log g"]
        c["log μs"] = c["log μsμT"] - c["log μT"]
    return c


def matrix(rows, shape, probes, torque, k):
    """Observed + formula columns; missing values get the median of the first k (training) rows, plus a flag column."""
    probes = [p for p in probes if p in rows[0]["x"]]
    X = {p: np.array([r["x"][p] for r in rows]) for p in probes}
    d = derived(X, probes)
    cols = [np.array([r["ctx"] for r in rows]), *X.values()]
    if torque:
        cols += [np.array([r["tq"][p] for r in rows]) for p in probes if rows[0]["tq"][p]]
        if "inspect" in probes:
            d |= lever_columns(rows, shape)
    n0 = sum(c.shape[1] for c in cols)
    Y = np.hstack([*cols, *[v[:, None] for v in d.values()]])
    miss = np.isnan(Y)
    Y = np.where(miss, np.nan_to_num(np.nanmedian(Y[:k], 0)), Y)
    flags = np.unique(miss[:, miss[:k].any(0)].astype(float), axis=1)
    return np.c_[Y, flags], {name: n0 + i for i, name in enumerate(d)}


def run(mode, shape, sets=SETS, frac_test=0.2, seed=0, cond=True):
    rows, errs = load(mode, shape)
    vars_ = e0b.variables(shape, "G")
    names = [v.name for v in vars_] + NAMES
    T = np.array([[r["theta"][v.name] for v in vars_] for r in rows])
    n = len(T)
    rng = np.random.default_rng(777 + e0b.SHAPES.index(shape))
    S = np.c_[rng.normal(size=(n, 2)), rng.uniform(-1, 1, (n, 2))]
    obs = np.c_[S[:, 0] + SIG * rng.normal(size=n), S[:, 3] + SIG * rng.normal(size=n)]
    T = np.c_[T, S]
    pv = np.r_[[v.prior_var for v in vars_], 1, 1, 1 / 3, 1 / 3]
    lo = np.r_[[v.lo for v in vars_], -np.inf, -np.inf, -1, -1]
    hi = np.r_[[v.hi for v in vars_], np.inf, np.inf, 1, 1]
    k = int(n * (1 - frac_test))
    out = {"n": n, "errors": len(errs), "sets": {},
           "abort": {p: float(np.mean([bool(r["abort"][p]) for r in rows])) for p in rows[0]["abort"]}}  # fmt: skip
    form = {
        "log_m": "log m",
        "log_mu_s": "log μs",
        "log_mu_T": "log μT",
        "log_g": "log g",
        "log_mu_r": "log μr",
        "c_ecc": "c ecc",
    }
    if shape == "cylinder":
        form |= {"c_x": "roll cx", "c_y": "roll cy"}
    for sname, (probes, tq) in sets.items():
        if shape == "box" and "rock" in probes:
            continue
        if not any(p in rows[0]["x"] for p in probes):
            continue
        Y, ix = matrix(rows, shape, probes, tq, k)
        Y = np.c_[Y, obs]
        fm = {names.index(v): (lambda A, c=ix[f]: A[:, c]) for v, f in form.items()
              if f in ix and v in names}  # fmt: skip
        g = GuessTest(pv, lo, hi, formulas=fm, seed=seed, robust=True).fit(Y[:k], T[:k]).score(Y[k:], T[k:], seed=seed)
        rec = {v: {"g": [float(x) for x in g.c[j]], "by": g.chosen[j]} for j, v in enumerate(names)}
        if cond and sname.startswith("own"):
            real = range(len(vars_))
            for j in real:
                if g.c[j][1] < 0.75:
                    f = fullcond.full_conditional(Y[:k], T[:k], Y[k:], T[k:], j, real, pv, lo, hi, seed=seed,
                                                  formulas=fm)  # fmt: skip
                    rec[names[j]]["full"] = [float(x) for x in f]
        out["sets"][sname] = rec
    (WORK / f"{mode}_{shape}.json").write_text(json.dumps(out, indent=1))
    return out


def table(o):
    print("n", o["n"], "errors", o["errors"], "abort", {k: round(v, 3) for k, v in o["abort"].items()})
    print(f"{'':10s}" + "".join(f"{s:>16s}" for s in o["sets"]))
    for v in next(iter(o["sets"].values())):
        print(f"{v:10s}" + "".join(
            f"{r[v]['g'][0]:7.2f}[{r[v]['g'][1]:.2f}]" + (f"|{r[v]['full'][1]:.2f}" if "full" in r[v] else "   ")
            for r in o["sets"].values()))  # fmt: skip


if __name__ == "__main__":
    table(run(sys.argv[1], sys.argv[2]))
