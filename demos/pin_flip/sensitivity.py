"""How the two throws depend on finger speed, release time, time step and balance point. python sensitivity.py (about 2 min)"""

import functools
import json
from multiprocessing import Pool

import numpy as np
import pin
import sim

T = {k: json.load(open(f"plans/line_{k.lower()}.json")) for k in "AB"}
W = sim.world


def f(a):
    mode, v, k, s = a
    sim.OPEN_SPEED = 0.3
    sim.world = W
    z = np.random.default_rng(80000 + s).normal(size=11)
    if mode == "finger m/s":
        sim.OPEN_SPEED = v
    if mode == "bounce setting":
        z[9] += (v - 0.1) / sim.ERR["bounce"]
    if mode == "friction":
        z[10] += (v - 0.5) / sim.ERR["mu"]
    if mode == "late ms":
        z[8] += v / 2
    if mode == "step ms":
        sim.world = functools.partial(W, dt=v / 1e3)

    class R:
        def normal(self, size):
            return z

    r = sim.throw(T[k]["x"], pin.COM[k] + (v / 1e3 if mode == "balance off mm" else 0), T[k]["com"], T[k]["table"], R())
    return r["stands"]


C = [("bounce setting", v) for v in (0.0, 0.1, 0.2, 0.3)] + [("friction", v) for v in (0.35, 0.65)]
C += (
    [("finger m/s", v) for v in (0.05, 0.1, 0.2, 0.3)]
    + [("late ms", v) for v in (-5, 5)]
    + [("step ms", 0.125)]
    + [("balance off mm", v) for v in (-3, 3)]
)
if __name__ == "__main__":
    N = 40
    J = [(m, v, k, s) for m, v in C for k in "AB" for s in range(N)]
    with Pool(4) as p:
        r = np.array(p.map(f, J, chunksize=5)).reshape(len(C), 2, N).sum(2)
    for c, q in zip(C, r):
        print(c, "A", q[0], "B", q[1], "of", N)
