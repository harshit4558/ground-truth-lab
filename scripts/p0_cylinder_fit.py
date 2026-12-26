"""Cylinder study: fit rolling friction from the tracks of p0_cylinder_roll.py.
  ... p0_cylinder_fit.py {new|old} FIRST LAST WORKERS
Cylinders 0-239 set `rockfit.KAPPA`; judge on later ones. "old" is the no-slip fit of `rollfit` (taps only)."""

from __future__ import annotations

import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
from p0_cylinder_roll import OUT

from gt.analysis import e0b, rockfit, rollfit

SETS = {"taps": ("0", "1"), "rock": ("rock",), "all": ("rock", "0", "1")}


def bouts(r):
    """Tracks of noisy samples: from 0.2 s after the tap probe turns back (or the grip opens), before any wall."""
    m, rad, out = r["marks"], r["ctx"][0], {}
    ang = rockfit.body_angle(r["quat"])
    for k, (a, b) in {"0": ("roll0", "watch0"), "1": ("roll1", "watch1"), "rock": ("rock", "rockwatch")}.items():
        if b not in m:
            continue
        i = (r["ti"] > m[a][0] + (0.2 if k != "rock" else 0.12)) & (r["ti"] <= m[b][1])
        t, x, q = r["ti"][i], r["pos"][i, 1], ang[i]
        hit = np.flatnonzero(np.abs(x) > 0.35 - rad - 0.012)
        n = hit[0] if len(hit) else len(t)
        if n >= 8:
            out[k] = (t[:n] - t[0], x[:n], q[:n])
    return out


def job(a):
    which, r = a
    rad = r["ctx"][0]
    if which == "old":
        w = [rollfit.bout(r, r["marks"], k, 1, rad) for k in (0, 1) if f"watch{k}" in r["marks"]]
        w = [b for b in w if len(b[0]) >= 5]
        return {"old taps": rollfit.fit_roll(w, rad, "cylinder", np.random.default_rng(0)) if w else np.full(5, np.nan)}
    B, res = bouts(r), {}
    for s, ks in SETS.items():
        sel = [B[k] for k in ks if k in B]
        res[s] = rockfit.fit(sel, rad, np.random.default_rng(0))[0] if sel else np.full(8, np.nan)
    return res


def score(name, f, y, keep):
    """1 = known, 0 = prior guess; a straight-line recalibration on the other half, missing → prior mean."""
    ok, c = np.isfinite(f), np.full(len(y), y.mean())
    h = np.arange(len(y)) % 2 == 0
    for a, b in ((h, ~h), (~h, h)):
        w = np.polyfit(f[a & ok], y[a & ok], 1)
        c[b & ok] = np.polyval(w, f[b & ok])
    e = f[ok] - y[ok]
    t = 1 - ((c - y) ** 2) / y.var()
    print(f"{name:10s} score {t.mean():.2f} ± {1.96 * t.std() / len(t) ** 0.5:.2f}  bias {e.mean():+.2f}  "
          f"median error {np.median(abs(e)):.2f}  off by >0.5 {np.mean(abs(e) > 0.5):.2f}  miss {1 - ok.mean():.2f}  "
          + " ".join(f"{n} {t[k].mean():.2f}" for n, k in keep.items()))  # fmt: skip


if __name__ == "__main__":
    which, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    rows, t0 = pickle.loads(OUT.read_bytes())[first:last], time.time()
    rockfit._lib()  # compile before the workers start
    with Pool(int(sys.argv[4])) as p:
        res = p.map(job, [(which, r) for r in rows], chunksize=1)
    OUT.with_name(f"cylinder_fit_{which}_{first}_{last}.pkl").write_bytes(pickle.dumps(res))
    y = np.array([r["theta"]["log_mu_r"] for r in rows])
    mu = np.array([r["theta"]["log_mu_s"] + r["theta"]["log_mu_T"] for r in rows])
    fe = np.array([e0b._feasible("cylinder", tuple(r["ctx"])) for r in rows]) * e0b.WEIGHT_FRACTION
    e = np.hypot(*[fe[:, j] * [r["theta"][c] for r in rows] for j, c in enumerate(("c_x", "c_y"))])
    e = e / np.array([r["ctx"][0] for r in rows])
    keep = {"slippery": mu < np.quantile(mu, 0.25), "lopsided": e > np.quantile(e, 0.75),
            "balanced": e < np.quantile(e, 0.25)}  # fmt: skip
    print(len(rows), f"{time.time() - t0:.0f}s")
    for s in res[0]:
        score(s, np.array([q[s][0] for q in res]), y, keep)
    for s in SETS if which == "new" else ():
        a = np.array([q[s] for q in res])
        c = np.exp(a[:, 1])
        print(f"{s:6s} chi2/sample quantiles", np.nanquantile(a[:, 5], [0.1, 0.5, 0.9]).round(2), "c/r median error",
              np.nanmedian(abs(c - e)).round(3), "log μ error", np.nanmedian(abs(a[:, 3] - mu)).round(2))  # fmt: skip
