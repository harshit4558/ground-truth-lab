"""Run no-learning tricks through the official ContextWorld Development scorer (P0-CW1, P0-CW3).

usage: cwenv/bin/python scripts/cw0_tricks.py TASK POLICY [POLICY ...]   (needs CONTEXTWORLD_BENCHMARK_ROOT)

Only the Development split is ever requested. Speed and action delay decode to 7 to 15 GB of pictures, too much for
an 8 GB laptop, so for those two each picture is averaged over 4 x 4 pixels as it is decoded. Scoring is untouched.
"""

import argparse
import dataclasses
import json
import os
import sys
import time
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CW = ROOT / "runs/contextworld"
sys.path[:0] = [str(CW / "repo"), str(ROOT / "scripts")]

import contextworld.benchmarks.bundle_development as bd  # noqa: E402
from contextworld.benchmarks import external_model_cli as cli  # noqa: E402


def small_decode(value: bytes) -> np.ndarray:
    im = np.asarray(Image.open(BytesIO(value)).convert("RGB"), np.float32)
    return np.rint(im.reshape(56, 4, 56, 4, 3).mean((1, 3))).astype(np.uint8)


def headline(task: str, res: dict) -> dict:
    m = res["metrics"]
    if task == "door":
        g = m["gate_completion_inputs"]["metrics"]
        return {
            "accuracy": m["same_history_two_target_accuracy"],
            "history": g["correct_history_rate"],
            "nre": g["latent_response"]["normalized_response_error"],
        }
    if task == "action_delay":
        g = m["gate_completion_inputs"]["metrics"]
        nre = g["latent_response"]["normalized_response_error"]
        return {"accuracy": m["physical_group_macro_accuracy"], "history": g["correct_history_rate"], "nre": nre}
    if task == "speed":
        out = {}
        for name, tr in m["tracks"].items():
            g = tr["gate_completion_inputs"]["metrics"]
            out[name] = {
                "accuracy": tr["horizons"]["1"]["reference_speed_balanced_strict_query_win_rate_vs_every_other"],
                "history": g["correct_history_rate"],
                "nre": g["latent_response"]["normalized_response_error"],
            }
        return out
    lat = m["latent_response"]["normalized_response_error"]
    return {"accuracy": m["correct_future_rate"], "history": m["correct_history_rate"], "nre": lat}


def main() -> None:
    task, policies = sys.argv[1], sys.argv[2:]
    big = task in ("speed", "action_delay")
    if big:
        bd._decode_rgb = small_decode
    track = os.environ.get("CW0_TRACK", "")  # speed only: score one track at a time to save memory
    if track:
        full = bd.resolve_development_payload

        def one_track(*a, **k):
            p = full(*a, **k)
            return dataclasses.replace(p, members=tuple(x for x in p.members if f"twmsdev-{track}-" in x.name))

        bd.resolve_development_payload = one_track
    out = CW / "cw0/out"
    for folder in (out, CW / "cw0/specs"):
        folder.mkdir(parents=True, exist_ok=True)
    for policy in policies:
        spec = CW / f"cw0/specs/{policy}_{'1' if big else '2'}.json"
        spec.write_text(json.dumps({"policy": policy, "pool": 1 if big else 2}))
        args = argparse.Namespace(
            task=task,
            adapter="cw0_tricks_adapter:TrickAdapter",
            checkpoint=spec,
            model_name=f"trick-{policy}",
            training_recipe="none",
            training_seed=None,
            device="cpu",
            batch_size=32,
            evaluation_split="development",
        )
        t = time.time()
        payload = cli.run(args)
        (out / f"{task}{track and '-' + track}__{policy}.json").write_text(json.dumps(payload))
        print(task, policy, headline(task, payload["result"]), f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
