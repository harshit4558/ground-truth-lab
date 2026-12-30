"""P0-CW4: the checks of plan section 5 on one harder-friction set. usage: ... cw0_harder_check.py CONDITION DIR"""

import json
import sys
import warnings
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import RidgeClassifierCV
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "runs/contextworld/repo")]
from contextworld.benchmarks.bundle_development import _paired_prediction_metrics  # noqa: E402
from cw0_harder_friction import World, corner_gap, pose_of, rot, run  # noqa: E402

cond, folder = sys.argv[1], Path(sys.argv[2])
d = np.load(folder / f"{cond}.npz")
n = len(d["cmds"])
e = np.r_[0, np.cumsum(d["jpeg_len"])]
raw = d["jpeg"].tobytes()
im = np.stack([np.asarray(Image.open(BytesIO(raw[e[i] : e[i + 1]]))) for i in range(8 * n)]).reshape(
    n, 2, 4, 224, 224, 3
)
S, C, mus = d["states"], d["cmds"], d["mus"]
res = {"condition": cond, "pairs": n}


# 1. No-learning tricks, scored with the official paired formula.
def lat(k):
    return (im[:, :, k].reshape(n, 2, 112, 2, 112, 2, 3).mean((3, 5), dtype=np.float32) / 255).reshape(n, 2, -1)


L = [lat(k) for k in range(4)]
tricks = {"copy0": L[0], "copy1": L[1], "last": L[2], "linear": 2 * L[2] - L[1], "repeat": L[2] + L[1] - L[0]}
res["tricks"] = {}
for name, p in tricks.items():
    m = _paired_prediction_metrics(
        pair_ids=tuple(map(str, range(n))),
        predicted_first=p[:, 0],
        predicted_second=p[:, 1],
        target_first=L[3][:, 0],
        target_second=L[3][:, 1],
        first_label="low",
        second_label="high",
    )[0]
    nre = m["latent_response"]["normalized_response_error"]
    res["tricks"][name] = [
        round(100 * m["correct_future_rate"], 1),
        round(100 * m["correct_history_rate"], 1),
        round(nre, 3),
    ]
res["current_picture_identical"] = bool((im[:, 0, 2] == im[:, 1, 2]).all())
res["first_picture_identical"] = bool((im[:, 0, 0] == im[:, 1, 0]).all())  # then it cannot give anything away
res["current_state_gap_max"] = float(np.abs(S[:, 0, 10] - S[:, 1, 10]).max())

# 2. Can the friction be guessed without seeing the response? Grouped 5-fold, whole pairs held out.
y, g = np.tile([0, 1], n), np.repeat(np.arange(n), 2)  # exam sets: every pair is another released clip


def rel(k):
    out = []
    for i in range(n):
        for j in range(2):
            x = S[i, j, k]
            m = rot(x[8]).T
            out.append(
                np.r_[
                    m @ (x[:2] - x[4:6]),
                    (m @ C[i].reshape(-1, 2).T).T[[0, 5, 10]].ravel(),
                    x[4:6],
                    np.cos(x[8]),
                    np.sin(x[8]),
                ]
            )
    return np.array(out)


def cv(X):
    quad = make_pipeline(
        StandardScaler(), PolynomialFeatures(2), StandardScaler(), RidgeClassifierCV(np.logspace(-2, 4, 7))
    )
    trees = HistGradientBoostingClassifier(max_iter=100, max_depth=4)
    return [
        round(100 * float((cross_val_predict(m, X, y, groups=g, cv=GroupKFold(5)) == y).mean()), 1)
        for m in (quad, trees)
    ]


cmds = np.repeat(C.reshape(n, -1)[:, [0, 1, 10, 11, 20, 21]], 2, 0)
res["guess_from_commands"] = cv(cmds)
res["guess_from_first_picture_and_commands"] = cv(rel(0))
res["guess_from_current_picture_and_commands"] = cv(rel(10))


# 2b. The set was selected to be fair, so also show the pool before selection, and test what a method trained on the
#     pairs that were NOT chosen can read from the first picture and first commands of the chosen ones. Extra trees
#     and nearest neighbours played no part in the selection.
V, chosen = d["pool_view"], d["chosen"]
rest = np.setdiff1d(np.arange(len(V)), chosen)
res["pool"] = {"pairs": len(V), "tricks_accuracy": np.round(100 * d["pool_tricks"].mean(0), 1).tolist()}
if not res["first_picture_identical"]:
    models = {
        "quadratic": lambda: make_pipeline(
            StandardScaler(), PolynomialFeatures(2), StandardScaler(), RidgeClassifierCV()
        ),
        "trees": lambda: HistGradientBoostingClassifier(max_iter=100, max_depth=4),
        "extra trees": lambda: ExtraTreesClassifier(400, min_samples_leaf=3, random_state=1),
        "neighbours": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(25)),
    }
    half = np.random.default_rng(0).permutation(len(V)) < len(V) // 2
    for name, m in models.items():

        def score(a, b, m=m):
            t = [np.tile([0, 1], len(q)) for q in (a, b)]
            fit = m().fit(V[a].reshape(2 * len(a), -1), t[0])
            return round(100 * float((fit.predict(V[b].reshape(2 * len(b), -1)) == t[1]).mean()), 1)

        whole = score(np.flatnonzero(half), np.flatnonzero(~half))
        res["pool"][name] = {"before_selection": whole, "trained_on_rest_tested_on_set": score(rest, chosen)}


# 3. Are the clue and the answer visible? Share of pixels that differ between the twins by more than 8 levels.
def diff(k):
    v = (np.abs(im[:, 0, k].astype(int) - im[:, 1, k]).max(-1) > 8).mean((1, 2)) * 100
    return np.round(np.quantile(v, [0, 0.5, 1]), 2).tolist()


res["pixels_different_pct_min_median_max"] = {"picture0": diff(0), "picture1": diff(1), "answer": diff(3)}
res["clue_gap_px224"] = np.round(np.quantile(d["clue"], [0, 0.5, 1]) * 224 / 512, 2).tolist()
res["answer_gap_px224"] = np.round(np.quantile(d["answer"], [0, 0.5, 1]) * 224 / 512, 2).tolist()

# 4. A solver given true positions: simulate steps 0-9 with each friction from the seen start, keep the friction whose
#    block poses at steps 5 and 10 (the other two history pictures) fit better. Then the same with measurement noise on
#    every seen block pose (0.5 px and 0.5 degrees at 512 px) and on the pusher's start (0.5 px).
w, rng = World("T"), np.random.default_rng(0)
for label, sd in (("true_positions", 0.0), ("noisy_positions", 1.0)):
    ok = []
    for i in range(n):
        for j in range(2):
            seen = [pose_of(S[i, j, k]) + sd * rng.normal(size=3) * [0.5, 0.5, np.radians(0.5)] for k in (0, 5, 10)]
            pusher = S[i, j, 0, :2] + sd * rng.normal(size=2) * 0.5
            err = []
            for m in mus[i]:
                s = run(w, m, pusher, seen[0], C[i, :10])[0]
                err.append(corner_gap(pose_of(s[5]), seen[1]) ** 2 + corner_gap(pose_of(s[10]), seen[2]) ** 2)
            ok.append(int(np.argmin(err)) == j)
    res[f"solver_{label}"] = round(100 * float(np.mean(ok)), 1)
(folder / f"{cond}_checks.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res), flush=True)
