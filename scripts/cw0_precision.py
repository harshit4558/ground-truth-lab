"""P0-CW2: how exact must a prediction be? (reports/cw/cw0_report.md section 6)

usage: cwenv/bin/python scripts/cw0_precision.py TASK OUT.json ERROR [ERROR ...]      TASK: friction or damping

Takes the true answers of the Development pairs, moves the block by a random error of the given size (px of 224, with a
matching turn), draws the picture again and scores it with the official paired formula. No model is involved.
Friction shows a T of size 30. Damping shows a square of size 40 (measured from the pictures).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import lance
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "runs/contextworld/repo")]
from contextworld.benchmarks.bundle_development import _paired_prediction_metrics  # noqa: E402
from cw0_harder_friction import CORNERS  # noqa: E402
from cw0_pusht import World  # noqa: E402

SHAPES = {"friction": ("T", 30.0), "damping": ("square", 40.0)}
FOLDERS = {"friction": "pusht-contact-friction", "damping": "pusht-motion-damping"}
SQUARE = 40.0 * np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], float)
PX, DRAWS, LEVER = 224 / 512, 5, 70.0  # LEVER: table units that turn a shift into the matching rotation
GOAL = np.array([256.0, 256.0, np.pi / 4])


def answers(task: str) -> np.ndarray:
    """True states at raw step 15: [pairs, 2 worlds, 12]."""
    d = lance.dataset(str(ROOT / f"runs/contextworld/data/components/{FOLDERS[task]}/development"))
    t = d.to_table(columns=["step_idx", "pair_id", "hidden_mode", "physics_state"], filter="step_idx = 15").to_pydict()
    order = np.lexsort((np.array(t["hidden_mode"]), np.array(t["pair_id"])))
    return np.array(t["physics_state"], float)[order].reshape(-1, 2, 12)


def main() -> None:
    task, out, errors = sys.argv[1], Path(sys.argv[2]), [float(x) for x in sys.argv[3:]]
    shape, size = SHAPES[task]
    w = World(shape, with_target=True)
    scale = w.env.variation_space["block"]["scale"]
    scale.set_value(np.asarray(size, dtype=scale.dtype))
    w.env._setup()
    outline = CORNERS if shape == "T" else SQUARE
    true = answers(task)
    n = len(true)

    def views(shift: np.ndarray, turn: np.ndarray) -> dict[str, np.ndarray]:
        s = true.reshape(-1, 12)
        pics = np.stack([w.draw(z[:2], z[6:8] + d, z[10] + a, GOAL) for z, d, a in zip(s, shift, turn, strict=True)])
        x = pics.astype(np.float32) / 255
        a = s[:, 10] + turn
        m = np.stack([np.stack([np.cos(a), -np.sin(a)], -1), np.stack([np.sin(a), np.cos(a)], -1)], -2)
        place = (np.einsum("nij,kj->nki", m, outline) + (s[:, 6:8] + shift)[:, None]).reshape(2 * n, -1) / 512
        out = {f"mean{k}": x.reshape(2 * n, 224 // k, k, 224 // k, k, 3).mean((2, 4)) for k in (2, 16)}
        return {k: v.reshape(n, 2, -1) for k, v in (out | {"position": place}).items()}

    right = views(np.zeros((2 * n, 2)), np.zeros(2 * n))
    result = {}
    for error in errors:
        rng, runs, size_of = np.random.default_rng([int(1000 * error), 1]), [], []
        for _ in range(DRAWS):
            shift, turn = rng.normal(size=(2 * n, 2)) * error / PX, rng.normal(size=2 * n) * error / PX / LEVER
            size_of.append(np.c_[np.hypot(*shift.T) * PX, np.abs(np.degrees(turn))])
            row = []
            for name, p in views(shift, turn).items():
                m = _paired_prediction_metrics(
                    pair_ids=tuple(map(str, range(n))), predicted_first=p[:, 0], predicted_second=p[:, 1],
                    target_first=right[name][:, 0], target_second=right[name][:, 1], first_label="a", second_label="b",
                )[0]  # fmt: skip
                nre = m["latent_response"]["normalized_response_error"]
                row.append([100 * m["correct_future_rate"], 100 * m["correct_history_rate"], nre])
            runs.append(row)
        centre, degrees = np.median(np.concatenate(size_of), 0)
        mean = dict(zip(right, np.mean(runs, 0).round(3).tolist(), strict=True))
        result[error] = {"centre_px": round(centre, 3), "turn_deg": round(degrees, 3), **mean}
        print(task, error, result[error], flush=True)
        out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
