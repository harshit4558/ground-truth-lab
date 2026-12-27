"""The results table: each throw with each pin, solid fingers, round tabletop, random errors not used in tuning.

python trials.py THROW_A.json THROW_B.json N [BOUNCE] [FRICTION]   (mean bounce setting and friction; default 0.1, 0.5)"""

import json
import sys
from multiprocessing import Pool

import numpy as np
import pin
import sim

SEED = 70_000  # tuning uses 10,000 to 10,099


def job(a):
    x, com, belief, table, seed, shift = a
    rng = np.random.default_rng(seed)
    z = rng.normal(size=11)
    z[9] += shift[0] / sim.ERR["bounce"]
    z[10] += shift[1] / sim.ERR["mu"]

    class Fixed:
        def normal(self, size):
            return z

    r = sim.throw(x, com, belief, table, Fixed())
    return r["stands"], r["touch"], r["settled"], *(r["xy"] - sim.TARGET)


if __name__ == "__main__":
    n = int(sys.argv[3])
    shift = [
        float(v) - d for v, d in zip((sys.argv[4:6] + ["0.1", "0.5"][len(sys.argv[4:6]) :]), (0.1, 0.5), strict=True)
    ]
    with Pool(7) as pool:
        for name, f in zip("AB", sys.argv[1:3], strict=True):
            T = json.load(open(f))
            for k, c in pin.COM.items():
                R = np.array(
                    pool.map(job, [(T["x"], c, T["com"], T["table"], SEED + s, shift) for s in range(n)], chunksize=4),
                    float,
                )
                ok = R[:, 0] > 0
                off = 100 * np.hypot(*R[ok, 3:].T).mean() if ok.any() else float("nan")
                print(
                    f"throw for {name}, pin {k}: {int(ok.sum())}/{n} stand ({100 * ok.mean():.0f}%), touched a finger {int(R[:, 1].sum())}, unsettled {int((1 - R[:, 2]).sum())}, {off:.1f} cm from the centre",
                    flush=True,
                )
