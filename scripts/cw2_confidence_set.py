"""The confidence set of reports/cw/prereg_cw1_cw2.md section 2: does our model know how sure it is about friction?

usage: cwenv/bin/python scripts/cw2_confidence_set.py OUT_DIR        (about a minute; needs the local CW0 files)

1,000 pairs of history clips (pictures at raw steps 0, 5 and 10). Both clips of a pair start in the same place and get
the same commands; only the contact friction differs (0.05 or 0.8). So nothing but the response can show the friction.
100 pairs show no clue: all their pictures are byte-identical. The other 900 have clues spread evenly from 0 to 10 px
of 224. The clue is the largest distance between the same block corner in the two clips, at step 5 or 10.
Half A fits the readout, half B tests it. Never used for training.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cw0_harder_friction import (  # noqa: E402
    CLIPS,
    RELEASED,
    World,
    command_to,
    corner_gap,
    corners,
    jpeg,
    place,
    pose_of,
    rot,
    run,
    sample_push,
)

SEED, NONE, BINS, PER_BIN = 20261231, 100, 10, 90
PX = 224 / 512


def candidate(rng: np.random.Generator, w: World) -> dict | None:
    pose = np.array([*rng.uniform(120, 392, 2), rng.uniform(0, 2 * np.pi)])
    push = sample_push(rng)
    push["press"] = float(rng.uniform(-10, 45))  # below zero the pusher stops short of the block
    agent, travel = place(push, pose)
    cmds = np.zeros((10, 2))
    cmds[:2] = command_to(agent, (0, 0), agent + travel, 2, 3)
    s, _ = run(w, RELEASED[0], agent, pose, cmds[:5])
    away = rot(rng.uniform(-0.5, 0.5)) @ -travel / np.linalg.norm(travel)
    cmds[5:7] = command_to(s[5][:2], s[5][2:4], s[5][:2] + away * rng.uniform(10, 40), 2, 3)
    cmds = cmds.astype(np.float32).astype(float)
    if np.abs(cmds).max() > 1:
        return None
    clips = [run(w, mu, agent, pose, cmds) for mu in RELEASED]
    states, contacts = np.array([c[0] for c in clips]), np.array([c[1] for c in clips])
    for z in states:
        c = np.array([corners(pose_of(x)) for x in z])
        if z[:, :2].min() < 25 or z[:, :2].max() > 487 or c.min() < 10 or c.max() > 502:
            return None
    clue = PX * max(corner_gap(pose_of(states[0, k]), pose_of(states[1, k])) for k in (5, 10))
    return {"states": states, "cmds": cmds, "clue": clue, "touched": bool(contacts.any()),
            "goal": CLIPS[rng.integers(len(CLIPS))]["goal"]}  # fmt: skip


def draw(w: World, p: dict) -> list[bytes]:
    return [jpeg(w.draw(x[:2], x[4:6], x[8], p["goal"])) for s in p["states"] for x in s[[0, 5, 10]]]


def solver(rng: np.random.Generator, w: World, p: dict, noise: float = 0.5) -> list[float]:
    """Simulate the seen history with each friction and pick the better fit, from positions with 0.5 px (of 512) of
    noise. A tie counts as half right."""
    out = []
    for j in range(2):
        s = p["states"][j]
        seen = [pose_of(s[k]) + rng.normal(size=3) * [noise, noise, np.radians(noise)] for k in (5, 10)]
        cost = [sum(corner_gap(pose_of(q[k]), x) ** 2 for k, x in zip((5, 10), seen, strict=True)) for q in p["states"]]
        out.append(0.5 * (1 + np.sign(cost[1 - j] - cost[j])))
    return out


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    if (out / "confidence.npz").exists():
        raise SystemExit("the confidence set exists already")
    rng, w, t = np.random.default_rng(SEED), World("T", with_target=True), time.time()
    want = np.r_[NONE, np.full(BINS, PER_BIN)]
    have, pairs, tries = np.zeros(BINS + 1, int), [], 0
    while (have < want).any():
        tries += 1
        p = candidate(rng, w)
        if p is None or p["clue"] >= BINS:
            continue
        group = 1 + int(p["clue"])
        if (have >= want)[[0, group]].all() or (group > 1 and have[group] >= want[group]):
            continue
        pics = draw(w, p)
        if pics[:3] == pics[3:]:
            group = 0
        if have[group] >= want[group]:
            continue
        have[group] += 1
        pairs.append({**p, "pics": pics, "group": group})
    pairs = [pairs[i] for i in rng.permutation(len(pairs))]
    group = np.array([p["group"] for p in pairs])
    half = np.zeros(len(pairs), int)  # 0 = A, 1 = B: each clue size is shared out evenly
    for g in range(BINS + 1):
        half[np.flatnonzero(group == g)[1::2]] = 1

    right = np.mean([[solver(rng, w, p) for p in pairs] for _ in range(30)], (0, 2))  # one draw is too noisy
    blobs = [b for p in pairs for b in p["pics"]]
    first_same = all(p["pics"][0] == p["pics"][3] for p in pairs)
    np.savez_compressed(
        out / "confidence.npz",
        jpeg=np.frombuffer(b"".join(blobs), np.uint8),
        jpeg_len=np.array([len(b) for b in blobs]),
        half=half,
        group=group,
        friction=np.array(RELEASED),
        **{k: np.array([p[k] for p in pairs]) for k in ("states", "cmds", "clue", "touched", "goal")},
    )
    info = {
        "seed": SEED, "pairs": len(pairs), "tries": tries, "seconds": round(time.time() - t),
        "pairs_per_group": np.bincount(group).tolist(), "half_A": int((half == 0).sum()),
        "half_B_no_clue": int(((half == 1) & (group == 0)).sum()), "first_pictures_identical": first_same,
        "no_clue_pairs_that_touched": int(sum(p["touched"] for p in pairs if p["group"] == 0)),
        "largest_true_gap_without_clue_px": float(max(p["clue"] for p in pairs if p["group"] == 0)),
        "noisy_solver_percent_by_group": [round(100 * right[group == g].mean(), 1) for g in range(BINS + 1)],
        "sha256_of_pictures": hashlib.sha256(b"".join(blobs)).hexdigest(),
    }  # fmt: skip
    (out / "confidence.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
