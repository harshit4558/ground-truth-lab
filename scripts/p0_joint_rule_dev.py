"""E0b-J development (exploratory, joint_rule.md §1.6): conditional guess c(j | y, true partner) for the joint
candidates (marginal lower CI < 0.75, pair lower CI ≥ 0.75), next to the pair loading. Prints one tuple per candidate.

NOTE (review 17, finding 1): importing p0_e0b_timing_analyse imports p0_e0b_v2_m12, which points the analysis at the
M = 12,000 re-run data (10,000 train / 2,000 test). So this script runs on the **M12 data**, not on E0b v2, as run.

Run:  PYTHONPATH=src:scripts .venv/bin/python scripts/p0_joint_rule_dev.py
"""

import zlib
from multiprocessing import Pool

import numpy as np
import p0_e0b_analyse as A
import p0_e0b_timing_analyse as TA
import p0_e0b_v2_analyse as V

from gt.analysis import guess as G


def one(c):
    Y, T, vars_, fm = V.data_for(c)
    names = [v.name for v in vars_]
    n = len(T) - V.N_TEST
    lo, hi = V._bounds(vars_)
    pv = np.array([v.prior_var for v in vars_])
    seed = zlib.crc32(("v2|" + A.key(c) + "GUESS").encode()) % (2**31)
    g = G.GuessTest(pv, lo, hi, formulas=fm, seed=seed).fit(Y[:n], T[:n]).score(Y[n:], T[n:], seed=seed)
    out = []
    for j, nm in enumerate(names):
        p = g.pairs[j]
        if nm.startswith("s_") or p is None or p["c"][1] < 0.75 or g.c[j][1] >= 0.75:
            continue
        k = p["members"][1]
        Ya = np.c_[Y, T[:, k]]
        gc = (
            G.GuessTest(pv[[j]], lo[[j]], hi[[j]], seed=seed)
            .fit(Ya[:n], T[:n, [j]])
            .score(Ya[n:], T[n:, [j]], seed=seed)
        )
        out.append(
            (
                A.key(c),
                nm,
                names[k],
                round(p["w"][0], 3),
                [round(x, 3) for x in p["c"]],
                [round(x, 3) for x in g.c[j]],
                [round(x, 3) for x in gc.c[0]],
            )
        )
    return out


if __name__ == "__main__":
    import p0_e0b_timing_analyse as TA

    cfgs = TA.configs()
    with Pool(7) as pool:
        res = pool.map(one, cfgs, chunksize=1)
    for r in res:
        for x in r:
            print(x)
