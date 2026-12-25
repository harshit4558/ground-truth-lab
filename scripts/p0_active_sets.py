"""E0c-A check: the best fixed SET of actions against the saved active choices, on the same test objects.

Exploratory. Every set of up to 4 actions is tried on training objects, so a gain of active choice over the greedy
fixed order cannot come from that order being weak. The 40 s budget allows more than 4 actions: there the cap favours
active choice. Run p0_active.py active1 SHAPE 1200 300 first.

  OMP_NUM_THREADS=1 PYTHONPATH=src:scripts .venv/bin/python scripts/p0_active_sets.py SHAPE
"""

from __future__ import annotations

import json
import sys

import numpy as np
from p0_active import SEC, WORK, data

from gt.analysis import active as A
from gt.analysis import e0b


def main(shape, which="active1", n_test=1200, cap=4):
    names, T, X, C = data(which, shape)
    lo, hi = np.array([[e0b.VAR_DEFS[n].lo, e0b.VAR_DEFS[n].hi] for n in names]).T
    Z, d, k = A.to_z(T, lo, hi), len(names), int(0.8 * len(T))
    h = k // 2
    C = (C - C[:k].mean(0)) / C[:k].std(0)
    acts = {a: A.Action(a, SEC[a]).fit(x[:h], Z[:h], C[:h], x[h:k], Z[h:k], C[h:k]) for a, x in X.items()}
    S = {a: acts[a].summary(X[a]) for a in acts}
    A.tune_noise(acts, S, Z, C, list(range(h, h + 150)), np.random.default_rng(0))
    saved = json.loads((WORK / f"active_{which}_{shape}.json").read_text())
    train, test, L, score = range(h + 150, h + 350), range(k, k + n_test), list(acts), {}
    start = (np.zeros(d), np.eye(d))

    def step(b, a, i):
        return A.update(*b, acts[a], S[a][i], C[i])

    def grow(j, seq, bel):
        if seq:
            score[seq] = np.mean([np.minimum((b[0] - Z[i]) ** 2, 4).mean() for b, i in zip(bel, train, strict=True)])
        for q in range(j, len(L) if len(seq) < cap else j):
            grow(q + 1, (*seq, L[q]), [step(b, L[q], i) for b, i in zip(bel, train, strict=True)])

    def error(seq, i):
        b = start
        for a in seq:
            b = step(b, a, i)
        return ((b[0] - Z[i]) ** 2).mean()

    def compare(tag, sets, orders):
        best = min(sets, key=score.get)
        f = np.array([error(best, i) for i in test])
        q = f - np.array([error(o, i) for o, i in zip(orders, test, strict=True)])
        print(f"{shape} {tag}: set {'+'.join(best)} {1 - f.mean():.3f} | active {1 - (f - q).mean():.3f} | "
              f"gain {q.mean():+.3f} ± {1.96 * q.std() / len(q) ** 0.5:.3f}", flush=True)  # fmt: skip

    def within(o, budget):
        return o[: int(np.searchsorted(np.cumsum([SEC[a] for a in o]), budget, "right"))]

    grow(0, (), [start] * len(train))
    for s in range(1, cap + 1):
        compare(f"{s} actions", [x for x in score if len(x) == s], [o[:s] for o in saved["active"]["order"]])
    for t in (8, 15, 25, 40):
        sets = [x for x in score if sum(SEC[a] for a in x) <= t]
        compare(f"{t} s", sets, [within(o, t) for o in saved["active/s"]["order"]])


if __name__ == "__main__":
    main(sys.argv[1])
