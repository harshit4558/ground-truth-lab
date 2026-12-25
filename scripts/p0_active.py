"""E0c-A development runs: how fast do different ways of choosing actions pin down the hidden properties?

  OMP_NUM_THREADS=1 PYTHONPATH=src:scripts .venv/bin/python scripts/p0_active.py {orig|pilot3|active1} SHAPE [N_TEST]
  ... p0_active.py rel mixed [N_TEST]
    orig  the five original actions on the frozen E0b data (12,000 objects, condition G)
    rel   attached / pinned relations: five actions on the frozen E0b two-object scenes
    pilot3, active1  original + new actions on that run's paired objects (needs p0_active_simulate.py)

Orders compared: random (mean of 5), a hand checklist, the best single fixed order (learned on training objects),
active choice (most expected information, adapts to each object), and the oracle's greedy order (sees the truth).
Every order uses the same beliefs and updates, so only the order differs.
"""

from __future__ import annotations

import json
import pickle
import sys
import time

import numpy as np
from p0_new_probes_analyse import REF, WORK, load, matrix

from gt.analysis import active as A
from gt.analysis import e0b
from gt.analysis.newprobes import G0, REF_MASS

SEC = {"push": 4, "strike": 4, "lift": 4, "drop": 3, "press": 3, "inspect": 14, "drag": 6, "roll": 25, "vib": 6,
       "refdrag": 6, "refhold": 14}  # fmt: skip  # rough robot seconds, reported only
CHECKLIST = ("lift", "inspect", "push", "drag", "press", "strike", "drop", "refhold", "refdrag", "roll", "vib")
BUDGET = (8, 15, 25, 40, 60)
NEW = ("inspect", "drag", "roll", "vib", "refdrag", "refhold")


def data(which, shape):
    if which == "orig":
        d = np.load(f"reports/p0/_work/e0b_v2_m12/A-G_{shape}.npz")
        names = [str(n) for n in d["T_names"]]
        X = {p: d[f"{p}/expected/F"].astype(float) for p in e0b.PRIMS}
        return names, d["T"], X, X["push"][:, -1 - (3 if shape == "box" else 2 if shape == "cylinder" else 1) : -1]
    names = [v.name for v in e0b.variables(shape, "G")]
    rows, _ = load(which, shape)
    orig = [r for f in sorted((WORK / f"{which}_orig").glob(f"{shape}_*.pkl")) for r in pickle.loads(f.read_bytes())]
    assert len(rows) == len(orig) and all(a["theta"] == b["theta"] for a, b in zip(rows, orig, strict=True))
    X = {p: np.array([r[p] for r in orig], float) for p in e0b.PRIMS}
    k = int(0.8 * len(rows))
    for p in NEW:
        if p in rows[0]["x"]:
            X[p] = _ref(rows, p, k) if p in REF else matrix(rows, shape, (p,), True, k)[0]
    return names, np.array([[r["theta"][n] for n in names] for r in rows]), X, np.array([r["ctx"] for r in rows])


def _ref(rows, p, k):
    """One reference-puck action on its own. The puck's mass and friction are known, but g is not when dragging."""
    a = np.array([r["x"][p] + r["tq"][p] for r in rows])
    if p == "refdrag":
        w = REF_MASS * G0
        a = np.c_[a, *[np.log(np.clip(a[:, 3 * j + 1] / np.clip(a[:, 3 * j] + w, 0.1, None), 0.02, 3)) for j in (0, 1)]]
    a = np.c_[a, np.isnan(a).any(1)]
    return np.where(np.isnan(a), np.nanmedian(a[:k], 0), a)


def fixed_order(acts, S, C, Z, ids, d, per_second=False):
    """Greedy best fixed order: the next action is the one that lowers the training objects' mean error most
    (``per_second``: most per robot second)."""
    bel, left, order = [(np.zeros(d), np.eye(d)) for _ in ids], list(acts), []
    while left:
        best = None
        err = np.mean([np.minimum((m - Z[i]) ** 2, 4).mean() for (m, _), i in zip(bel, ids, strict=True)])
        for a in left:
            nb = [A.update(m, P, acts[a], S[a][i], C[i]) for (m, P), i in zip(bel, ids, strict=True)]
            e = np.mean([np.minimum((m - Z[i]) ** 2, 4).mean() for (m, _), i in zip(nb, ids, strict=True)])
            if per_second:
                e = (e - err) / acts[a].seconds
            if best is None or e < best[0]:
                best = (e, a, nb)
        order.append(best[1])
        left.remove(best[1])
        bel = best[2]
    return order


def main(which, shape, n_test=120, n_order=80, seed=0):
    t0 = time.time()
    names, T, X, C = data(which, shape)
    lo, hi = np.array([[e0b.VAR_DEFS[n].lo, e0b.VAR_DEFS[n].hi] for n in names]).T
    Z, d, n = A.to_z(T, lo, hi), len(names), len(T)
    k = int(0.8 * n)
    h = k // 2
    C = (C - C[:k].mean(0)) / C[:k].std(0)
    acts = {a: A.Action(a, SEC[a]).fit(x[:h], Z[:h], C[:h], x[h:k], Z[h:k], C[h:k]) for a, x in X.items()}
    S = {a: acts[a].summary(X[a]) for a in acts}
    rng = np.random.default_rng(seed)
    draws, tgt = rng.normal(size=(12, d)), list(range(d))
    # the order is learned on training objects from the response-model half
    kappa = A.tune_noise(acts, S, Z, C, list(range(h, min(k, h + 150))), rng)
    fo = fixed_order(acts, S, C, Z, list(range(h, min(k, h + n_order))), d)
    ft = fixed_order(acts, S, C, Z, list(range(h, min(k, h + n_order))), d, per_second=True)
    ck = [a for a in CHECKLIST if a in acts]
    test = list(range(k, min(n, k + n_test)))
    methods = ("random", "checklist", "fixed", "active", "fixed/s", "active/s", "oracle")
    rec = {m: {"sq": [], "sd": [], "order": []} for m in methods}

    def go(kind, i, choose):
        order, B = A.run_object(acts, {a: S[a][i] for a in acts}, C[i], choose, d)
        rec[kind]["sq"].append([(m - Z[i]) ** 2 for m, _ in B])
        rec[kind]["sd"].append([np.sqrt(np.diag(P)) for _, P in B])
        rec[kind]["order"].append(order)

    for i in test:
        for _ in range(5):
            p = [list(acts)[j] for j in rng.permutation(len(acts))]
            go("random", i, lambda m, P, left, p=p: p[len(p) - len(left)])
        go("checklist", i, lambda m, P, left: ck[len(ck) - len(left)])
        go("fixed", i, lambda m, P, left: fo[len(fo) - len(left)])
        go("active", i, lambda m, P, left, i=i: max(left, key=lambda a: A.info(m, P, acts[a], C[i], tgt, draws)))
        go("fixed/s", i, lambda m, P, left: ft[len(ft) - len(left)])
        go("active/s", i, lambda m, P, left, i=i: max(
            left, key=lambda a: A.info(m, P, acts[a], C[i], tgt, draws) / SEC[a]))  # fmt: skip
        go("oracle", i, lambda m, P, left, i=i: min(
            left, key=lambda a: ((A.update(m, P, acts[a], S[a][i], C[i])[0] - Z[i]) ** 2).mean()))  # fmt: skip
    out = {"n_train": k, "n_test": len(test), "names": names, "fixed": fo, "checklist": ck}
    print(f"## {which} {shape}: train {k}, test {len(test)}, {time.time() - t0:.0f}s")
    print("best fixed order: " + " > ".join(fo))
    print("noise factors:", kappa)
    print("mean score over properties (1 = known, 0 = prior) after each action:")
    for m, r in rec.items():
        sq, sd = np.array(r["sq"]), np.array(r["sd"])
        c = 1 - sq.mean(0)
        out[m] = {"c": c.tolist(), "cover90": (np.sqrt(sq) < 1.645 * sd).mean((0, 1)).tolist(), "order": r["order"]}
        print(f"  {m:10s}" + " ".join(f"{v:5.2f}" for v in c.mean(1)[1:]))
    a = rec["active"]
    sq, sd = np.array(a["sq"])[:, -1], np.array(a["sd"])[:, -1]
    print("after all actions: " + "  ".join(f"{q} {v:.2f}" for q, v in zip(names, 1 - sq.mean(0), strict=True)))
    print("90% interval coverage: " + " ".join(f"{v:.2f}" for v in (np.sqrt(sq) < 1.645 * sd).mean(0)))
    e = {m: np.array(r["sq"]).mean(2) for m, r in rec.items()}
    at = {}
    print("mean score within a time budget (robot seconds): " + " ".join(f"{b:5d}" for b in BUDGET))
    for m, r in rec.items():
        done = np.array([np.r_[0, np.cumsum([SEC[a] for a in o])] for o in r["order"]])
        at[m] = np.array([[q[np.searchsorted(t, b, "right") - 1] for b in BUDGET]
                          for q, t in zip(e[m], done, strict=True)])  # fmt: skip
        print(f"  {m:10s}" + " " * 38 + " ".join(f"{1 - v:5.2f}" for v in at[m].mean(0)))
    q = at["fixed/s"] - at["active/s"]
    print("  fixed/s minus active/s error: " + " ".join(
        f"{a:+.3f}±{1.96 * b / len(q) ** 0.5:.3f}" for a, b in zip(q.mean(0), q.std(0), strict=True)))  # fmt: skip
    for s in range(1, min(len(acts), 8)):
        q = e["fixed"][:, s] - e["active"][:, s]
        print(f"  step {s}: fixed minus active error {q.mean():+.3f} ± {1.96 * q.std() / len(q) ** 0.5:.3f}")
    print("distinct active orders (first 3 actions):", len({tuple(o[:3]) for o in a["order"]}))
    (WORK / f"active_{which}_{shape}.json").write_text(json.dumps(out))


def relations(n_test=1000, seed=0):
    d = np.load("reports/p0/_work/e0b_v2_m12/R_mixed.npz")
    K = (d["T"][:, 0] * 2 + d["T"][:, 1]).astype(int)
    X = {p: d[f"{p}/expected/F"].astype(float) for p in e0b.REL_PRIMS}
    k, h = 9600, 4800
    acts = {a: A.Relation().fit(x[:h], K[:h], x[h:k], K[h:k]) for a, x in X.items()}
    LL = {a: acts[a].loglik(acts[a].summary(X[a])) for a in acts}
    rng = np.random.default_rng(seed)
    draws, names = rng.normal(size=(64, 3)), list(acts)

    def post(i, seq):
        q = sum((LL[a][i] for a in seq), np.zeros(4))
        q = np.exp(q - q.max())
        return q / q.sum()

    def loss(ids, seq):
        return -np.mean([np.log(max(post(i, seq)[K[i]], 1e-6)) for i in ids])

    fo, tr = [], range(h, h + 1500)
    while len(fo) < len(names):
        fo.append(min((a for a in names if a not in fo), key=lambda a: loss(tr, [*fo, a])))
    orders = {"random": lambda i: [names[j] for j in rng.permutation(len(names))], "fixed": lambda i: fo}

    def active(i):
        seq = []
        while len(seq) < len(names):
            p = post(i, seq)
            seq.append(max((a for a in names if a not in seq), key=lambda a: acts[a].info(p, draws)))
        return seq

    orders["active"] = active
    print(f"## relations: test {n_test}; best fixed order: {' > '.join(fo)}")
    err, res = {}, {}
    for m, f in orders.items():
        E = []
        for i in range(k, k + n_test):
            seq = f(i)
            ps = [post(i, seq[:s]) for s in range(1, len(names) + 1)]
            E.append([(-np.log(max(p[K[i]], 1e-6)), float(p.argmax() == K[i])) for p in ps])
        err[m] = np.array(E)
        res[m] = err[m].mean(0).tolist()
        print(f"  {m:8s} both relations right: " + " ".join(f"{v:.3f}" for v in err[m][:, :, 1].mean(0))
              + "   log loss: " + " ".join(f"{v:.3f}" for v in err[m][:, :, 0].mean(0)))  # fmt: skip
    for s in range(4):
        q = err["fixed"][:, s, 0] - err["active"][:, s, 0]
        print(f"  step {s + 1}: fixed minus active log loss {q.mean():+.3f} ± {1.96 * q.std() / len(q) ** 0.5:.3f}")
    (WORK / "active_rel.json").write_text(json.dumps({"fixed": fo, **res}))


if __name__ == "__main__":
    if sys.argv[1] == "rel":
        relations(*map(int, sys.argv[3:]))
        sys.exit()
    main(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:]))
