"""P0-CW4: build the harder friction test, version 2 (docs/planning/20_CONTEXTWORLD_PLAN.md section 5).

usage: cwenv/bin/python scripts/cw0_harder_friction.py CONDITION PAIRS SEED OUT_DIR

Each pair is two clips of 4 pictures (raw steps 0, 5, 10, 15), as in the released friction task: a first touch, a
contact-free wait, the current picture, then a second push that gives the answer. Both clips get the same commands and
show the same current picture. Only the contact friction differs.

Conditions
  exam_direction, exam_strength, exam_contact   released Development clips up to step 7, then a second push that
             differs from theirs in one way
  exam_same  control: the released clips with their own second push, only drawn by us
  history    new first touches (any edge, angle, length), then the released second push
  friction   as history, with friction values between and beyond the released two
  all        new first touch, new second push, new friction values

New first touches: the block's start is shifted in one clip so that both clips end in the same place. Version 1 leaked
the friction through that shift. Here both starts must lie inside the same sampling range, pairs whose first picture
still hints at the friction are dropped, and the rest are balanced so that copying helps no more than it hurts (see
`select`).
"""

from __future__ import annotations

import json
import sys
import time
from io import BytesIO
from pathlib import Path

import lance
import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cw0_pusht import World, jpeg  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R_PUSHER, SCALE = 15.0, 30.0
RELEASED = (0.05, 0.80)
FRICTIONS = [(0.05, 0.3), (0.15, 0.5), (0.3, 0.8), (0.02, 0.8), (0.05, 1.5), (0.15, 1.5)]
MIN_CLUE, MIN_ANSWER = 3.3, 4.35  # 512-px units: the released task's own smallest gaps
SAME = 0.02  # largest allowed difference in the current state, 512-px units (the pictures must be byte-identical)
CORNERS = SCALE * np.array([(-2, 0), (2, 0), (2, 1), (0.5, 1), (0.5, 4), (-0.5, 4), (-0.5, 1), (-2, 1)])
EDGES = [(CORNERS[i], CORNERS[(i + 1) % 8]) for i in range(8)]
LENGTHS = np.array([np.linalg.norm(b - a) for a, b in EDGES])
RANGE = {"u": (0.04, 0.96), "alpha": (10.0, 65.0), "press": (6.0, 30.0), "gap": (2.0, 22.0)}
CONDITIONS = ("exam_direction", "exam_strength", "exam_contact", "history", "friction", "all", "exam_same")


def rot(a: float) -> np.ndarray:
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def corners(pose: np.ndarray) -> np.ndarray:
    return CORNERS @ rot(pose[2]).T + pose[:2]


def corner_gap(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.linalg.norm(corners(p) - corners(q), axis=1).max())


def pose_of(s: np.ndarray) -> np.ndarray:
    return np.array([s[4], s[5], s[8]])


def run(w: World, mu: float, agent, pose, cmds) -> tuple[np.ndarray, np.ndarray]:
    w.set_friction(mu)
    w.install(agent, pose[:2], pose[2])
    s, c = [w.state()], []
    for a in cmds:
        c.append(w.step(a))
        s.append(w.state())
    return np.array(s), np.array(c)


def _block_map() -> tuple[np.ndarray, np.ndarray]:
    """One raw step (10 small steps) of the pusher: [x, v] -> A [x, v] + B * goal, the same for both axes."""
    small, push = np.array([[1 - 1.0 * 0.01, 0.01 * (1 - 0.2)], [-1.0, 1 - 0.2]]), np.array([0.01, 1.0])
    a, b = np.eye(2), np.zeros(2)
    for _ in range(10):
        a, b = small @ a, small @ b + push
    return a, b


STEP_A, STEP_B = _block_map()


def pusher_only(x, v, cmds) -> tuple[np.ndarray, np.ndarray]:
    """The pusher ignores the block (it is kinematic), so its path is linear in the commands."""
    z = np.array([x, v], float)
    for a in cmds:
        z = STEP_A @ z + np.outer(STEP_B, z[0] + np.asarray(a) * 100)
    return z[0], z[1]


def command_to(x, v, target, n_push: int, n_rest: int) -> np.ndarray:
    """One command, repeated n_push times, that brings the pusher to `target` after n_rest more idle steps."""

    def end(a):
        return pusher_only(x, v, [a] * n_push + [np.zeros(2)] * n_rest)[0]

    zero = end(np.zeros(2))
    gain = end(np.array([1.0, 0.0]))[0] - zero[0]
    return (np.asarray(target) - zero) / gain


def edge_frame(edge: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a, b = EDGES[edge]
    t = (b - a) / np.linalg.norm(b - a)
    return a, t, np.array([t[1], -t[0]])  # start corner, along, outward


def sample_push(rng: np.random.Generator) -> dict:
    edge = int(rng.choice(8, p=LENGTHS / LENGTHS.sum()))
    p = {k: float(rng.uniform(*RANGE[k])) for k in RANGE}
    return {"edge": edge, **p, "alpha": float(rng.choice([-1, 1]) * p["alpha"])}


def place(p: dict, pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pusher start and travel vector in the world. gap = free travel before the touch, press = travel after it."""
    a, t, normal = edge_frame(p["edge"])
    d = rot(np.radians(p["alpha"])) @ -normal
    start = a + p["u"] * LENGTHS[p["edge"]] * t + normal * R_PUSHER - d * p["gap"]
    m = rot(pose[2])
    return m @ start + pose[:2], m @ d * (p["gap"] + p["press"])


def in_range(edge: int, agent, travel, pose) -> bool:
    """Would this start, seen from the block, also have been a possible sample for this edge?"""
    a, t, normal = edge_frame(edge)
    m = rot(pose[2]).T
    x, d = m @ (agent - pose[:2]), m @ travel
    length = np.linalg.norm(d)
    d = d / length
    if -d @ normal < 0.2:
        return False
    alpha = np.degrees(np.arctan2(-normal[0] * d[1] + normal[1] * d[0], -d @ normal))
    gap = ((x - a) @ normal - R_PUSHER) / (-d @ normal)
    u = (x + d * gap - a) @ t / LENGTHS[edge]
    ok = {"u": u, "alpha": abs(alpha), "gap": gap, "press": length - gap}
    return all(RANGE[k][0] <= v <= RANGE[k][1] for k, v in ok.items())


def released_clips() -> list[dict]:
    """Starts and commands of the released Development pairs, exactly as stored (their push is too finely tuned to
    survive rounding). Clip 0 is the lower friction."""
    d = lance.dataset(str(ROOT / "runs/contextworld/data/components/pusht-contact-friction/development"))
    cols = ["episode_idx", "step_idx", "physics_state", "action", "goal_state", "pair_id", "hidden_mode"]
    t = d.to_table(columns=cols).to_pydict()
    rows = np.lexsort((np.array(t["step_idx"]), np.array(t["episode_idx"]))).reshape(-1, 20)
    state, action = np.array(t["physics_state"], float), np.array(t["action"], float)
    clips = {(t["pair_id"][o[0]], t["hidden_mode"][o[0]]): o for o in rows}
    out = []
    for pid in sorted({k[0] for k in clips}):
        lo, hi = clips[pid, "low_friction"], clips[pid, "high_friction"]
        poses = [state[o[0]][[6, 7, 10]] for o in (lo, hi)]
        goals = [np.array(t["goal_state"][o[0]][2:5], float) for o in (lo, hi)]
        assert (goals[0] == goals[1]).all()
        out.append({"agent": state[lo[0]][:2], "poses": poses, "cmds": action[lo][:15], "goal": goals[0]})
    return out


CLIPS = released_clips()


def released_exam() -> tuple[np.ndarray, np.ndarray]:
    """Pusher position at the current picture and its travel in the exam, in the block's frame."""
    c = CLIPS[0]
    s, _ = run(World("T"), 0.05, c["agent"], c["poses"][0], c["cmds"])
    m = rot(s[10][8]).T
    return m @ (s[10][:2] - s[10][4:6]), m @ (s[15][:2] - s[10][:2])


EXAM_START, EXAM_TRAVEL = released_exam()
EXAM_FREE = 0.66  # share of the released exam push that happens before it touches the block


def exam_push(rng, cond: str, pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = rot(pose[2])
    if cond == "all":
        return place(sample_push(rng), pose)
    start, travel = EXAM_START.copy(), EXAM_TRAVEL.copy()
    if cond == "exam_direction":
        turn = rot(np.radians(rng.choice([-1, 1]) * rng.uniform(8, 45)))
        touch = start + travel * EXAM_FREE
        start, travel = touch - turn @ (travel * EXAM_FREE), turn @ travel
    elif cond == "exam_strength":
        travel = travel * (1 + (1 - EXAM_FREE) * rng.uniform(0.3, 3.5))  # longer or faster after the touch
    elif cond == "exam_contact":
        p = sample_push(rng)
        p["gap"], p["press"] = float(rng.uniform(4, 15)), float(rng.uniform(15, 30))
        return place(p, pose)
    return m @ start + pose[:2], m @ travel


def first_touch(rng, w: World, cond: str, mus, anchor: int, clip: int) -> tuple[dict | None, str]:
    """Start and commands for steps 0-9, rolled out in the anchor twin."""
    cmds = np.zeros((10, 2))
    if cond.startswith("exam"):
        c = CLIPS[clip]
        cmds[:8] = c["cmds"][:8]
        # Kept exactly where they are: the twins' starts differ by 0.13 px of 512, which the pictures do not show there.
        agent, poses = c["agent"], list(c["poses"])
        s, _ = run(w, mus[anchor], agent, poses[anchor], cmds)
        return {"agent": agent, "poses": poses, "cmds": cmds, "free": 8, "s": s}, "ok"
    pose = np.array([*rng.uniform(120, 392, 2), rng.uniform(0, 2 * np.pi)])
    p = sample_push(rng)
    agent, travel = place(p, pose)
    cmds[:2] = command_to(agent, (0, 0), agent + travel, 2, 3)
    s, c = run(w, mus[anchor], agent, pose, cmds[:5])
    if not c.any() or corner_gap(pose_of(s[5]), pose) < MIN_CLUE:
        return None, "first push missed"
    # back straight off the edge, so that leaving does not drag the block
    out = rot(s[5][8]) @ edge_frame(p["edge"])[2]
    cmds[5] = command_to(s[5][:2], s[5][2:4], s[5][:2] + out * rng.uniform(10, 25), 1, 2)
    s, c = run(w, mus[anchor], agent, pose, cmds)
    if c[7:].any():
        return None, "touching before the exam"
    return {"agent": agent, "poses": [pose, pose], "cmds": cmds, "free": 6, "s": s, "push": (p["edge"], travel)}, "ok"


def other_start(w: World, mu: float, h: dict) -> tuple[np.ndarray | None, str]:
    """Where the block must start in the other twin so that both end in the same place at step 10."""
    edge, travel = h["push"]
    target, other = pose_of(h["s"][10]), h["poses"][0].copy()
    for _ in range(25):
        z, _c = run(w, mu, h["agent"], other, h["cmds"])
        end = pose_of(z[10])
        err = corner_gap(end, target)
        if err < SAME / 4:
            ok = in_range(edge, h["agent"], travel, other)
            return (other, "ok") if ok else (None, "other start out of range")
        if err > 60:
            break
        d = rot(target[2] - end[2])
        other = np.array([*(d @ (other[:2] - end[:2]) + target[:2]), other[2] + target[2] - end[2]])
    return None, "no matching start"


def routes(rng, h: dict, q, move) -> list[np.ndarray]:
    """Up to six ways for the pusher to reach the exam start in time, straight first, then round the side."""
    free, s, out = h["free"], h["s"], []
    n_move = 9 - free if free == 6 else 2  # leave step 9 idle when there is time
    for attempt in range(6):
        cmds = np.zeros((15, 2))
        cmds[:free] = h["cmds"][:free]
        x, v = s[free][:2], s[free][2:4]
        if attempt:
            side = rot(np.pi / 2) @ (q - x) / (np.linalg.norm(q - x) + 1e-9)
            cmds[free] = command_to(x, v, (x + q) / 2 + side * rng.uniform(-90, 90), 1, 1)
            x, v = pusher_only(x, v, cmds[free : free + 1])
            cmds[free + 1 : free + n_move] = command_to(x, v, q, n_move - 1, 10 - free - n_move)
        else:
            cmds[free : free + n_move] = command_to(x, v, q, n_move, 10 - free - n_move)
        x, v = pusher_only(s[free][:2], s[free][2:4], cmds[free:10])
        cmds[10:12] = command_to(x, v, q + move, 2, 3)
        if np.abs(cmds).max() <= 1:
            out.append(cmds.astype(np.float32).astype(float))
    return out


def make_pair(rng, w: World, cond: str, clip: int = 0) -> tuple[dict | None, str]:
    mus = FRICTIONS[rng.integers(len(FRICTIONS))] if cond in ("friction", "all") else RELEASED
    anchor = int(rng.integers(2))  # everything is aimed from a random twin, so neither friction is special
    h, why = first_touch(rng, w, cond, mus, anchor, clip)
    if h is None:
        return None, why
    q, move = exam_push(rng, cond, pose_of(h["s"][10]))
    ways = routes(rng, h, q, move)
    if not ways:
        return None, "command too large"
    if "push" in h:
        other, why = other_start(w, mus[1 - anchor], h)
        if other is None:
            return None, why
        h["poses"][1 - anchor] = other
    for cmds in ways:
        r = [run(w, mus[j], h["agent"], h["poses"][j], cmds) for j in range(2)]
        if not any(k[7:10].any() for _, k in r):
            break
    else:
        return None, "touching before the exam"
    (a, ka), (b, kb) = r
    if not ka[10:].any() or not kb[10:].any():
        return None, "exam push missed"
    if corner_gap(pose_of(a[10]), pose_of(b[10])) > SAME or np.abs(a[10][:4] - b[10][:4]).max() > SAME:
        return None, "current state differs"
    clue = max(corner_gap(pose_of(a[k]), pose_of(b[k])) for k in (0, 5))
    answer = corner_gap(pose_of(a[15]), pose_of(b[15]))
    if clue < MIN_CLUE:
        return None, "clue too small"
    if answer < MIN_ANSWER:
        return None, "answer gap too small"
    for z in (a, b):
        c = np.array([corners(pose_of(x)) for x in z])
        if z[:, :2].min() < 25 or z[:, :2].max() > 487 or c.min() < 10 or c.max() > 502:
            return None, "left the table"
    exam = cond.startswith("exam")
    return {
        "states": np.array([a, b]),
        "cmds": cmds,
        "mus": np.array(mus),
        "goal": CLIPS[clip if exam else rng.integers(len(CLIPS))]["goal"],  # the green marker, as in the released clips
        "clue": clue,
        "answer": answer,
        "clip": clip if exam else -1,
    }, "ok"


def start_view(p: dict, j: int) -> np.ndarray:
    """What the first picture and the first commands show, seen from the block."""
    x = p["states"][j, 0]
    m = rot(x[8]).T
    return np.r_[m @ (x[:2] - x[4:6]), m @ p["cmds"][0], m @ p["cmds"][5]]


def picture_tricks(pics: list[bytes]) -> list[float]:
    """Score of each no-learning trick on this pair, from 0 to 1 (0.5 = no help)."""
    x = [np.asarray(Image.open(BytesIO(b)), np.float32).reshape(112, 2, 112, 2, 3).mean((1, 3)) for b in pics]
    out = []
    for f in (lambda h: h[0], lambda h: h[1], lambda h: 2 * h[2] - h[1], lambda h: h[2] + h[1] - h[0]):
        p = (f(x[:4]), f(x[4:]))
        d = [((q - x[3]) ** 2).sum() - ((q - x[7]) ** 2).sum() for q in p]
        out.append((int(d[0] < 0) + int(d[1] > 0)) / 2)
    return out


def lean_of(pairs: list[dict]) -> np.ndarray:
    """How far the first picture and commands point to the right friction (> 0) or the wrong one (< 0)."""
    X = np.array([start_view(p, j) for p in pairs for j in range(2)])
    y, g = np.tile([0, 1], len(pairs)), np.repeat(np.arange(len(pairs)), 2)
    prob = np.zeros(len(y))
    for r in range(2):
        m = HistGradientBoostingClassifier(max_iter=100, max_depth=5, learning_rate=0.05, random_state=r)
        prob += cross_val_predict(m, X, y, groups=g, cv=GroupKFold(8), method="predict_proba")[:, 1] / 2
    return (prob[1::2] - prob[::2]) / 2


def select(pairs: list[dict], n: int, rng, exam: bool) -> list[int]:
    """Choose n pairs so that no trick helps on average.

    exam sets: one pair per released clip, from up to three candidates each. Their first pictures are identical.
    other sets: first drop the pairs whose first picture hints at the friction, a quarter at a time, refitting
    """
    tricks = np.array([p["tricks"] for p in pairs]) - 0.5
    if exam:
        clip = np.array([p["clip"] for p in pairs])
        slots = [np.flatnonzero(clip == c) for c in np.unique(clip)]
        chosen = np.array([rng.choice(c) for c in slots])
        v = tricks
    else:
        keep = np.arange(len(pairs))
        while True:
            lean = lean_of([pairs[i] for i in keep])
            size = max(int(1.5 * n), int(0.75 * len(keep)))
            if size >= len(keep):
                break
            keep = keep[np.sort(np.argsort(np.abs(lean))[:size])]
        v = np.zeros((len(pairs), 1 + tricks.shape[1]))
        v[keep] = np.c_[np.sign(lean) / 2, tricks[keep]]
        chosen = rng.permutation(keep)[:n]
    total = v[chosen].sum(0)
    for _ in range(20000):
        i = rng.integers(len(chosen))
        new = rng.choice(slots[i] if exam else keep)
        if new in chosen:
            continue
        t = total - v[chosen[i]] + v[new]
        if (t**2).sum() < (total**2).sum():
            chosen[i], total = new, t
    return [int(i) for i in chosen]


def main() -> None:
    cond, n, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
    rng = np.random.default_rng([seed, CONDITIONS.index(cond)])
    w = World("T", with_target=True)
    exam = cond.startswith("exam")
    if exam and n != len(CLIPS):
        raise SystemExit(f"exam sets use each of the {len(CLIPS)} released clips once")
    pool = n if cond == "exam_same" else 3 * n if exam else 5 * n
    out.mkdir(parents=True, exist_ok=True)
    pairs, why, t = [], {}, time.time()
    while len(pairs) < pool:
        p, reason = make_pair(rng, w, cond, len(pairs) % n)
        if p is not None:
            pics = []
            for i in range(2):
                for k in (0, 5, 10, 15):
                    x = p["states"][i, k]
                    pics.append(jpeg(w.draw(x[:2], x[4:6], x[8], p["goal"])))
            if exam and pics[0] != pics[4]:
                reason = "first pictures not identical"
            elif pics[2] == pics[6]:
                pairs.append({**p, "pics": pics, "tricks": picture_tricks(pics)})
            else:
                reason = "current pictures not identical"
        why[reason] = why.get(reason, 0) + 1
    chosen = select(pairs, n, rng, exam)
    # The pool before selection is kept without pictures, so that the checks can show what the selection removed.
    before = {
        "pool_view": np.array([[start_view(p, j) for j in range(2)] for p in pairs]),
        "pool_tricks": np.array([p["tricks"] for p in pairs]),
        "chosen": np.array(chosen),
    }
    pairs = [pairs[i] for i in chosen]
    blobs = [b for p in pairs for b in p.pop("pics")]
    np.savez_compressed(
        out / f"{cond}.npz",
        jpeg=np.frombuffer(b"".join(blobs), np.uint8),
        jpeg_len=np.array([len(b) for b in blobs]),
        **{k: np.array([p[k] for p in pairs]) for k in pairs[0]},
        **before,
    )
    info = {
        "condition": cond,
        "pairs": len(pairs),
        "pool": pool,
        "seed": seed,
        "seconds": round(time.time() - t),
        "tries": why,
    }
    (out / f"{cond}.json").write_text(json.dumps(info))
    print(info, flush=True)


if __name__ == "__main__":
    main()
