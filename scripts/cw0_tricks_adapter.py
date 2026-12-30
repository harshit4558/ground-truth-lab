"""No-learning tricks as an official ContextWorld adapter (P0-CW1, P0-CW3).

The "checkpoint" is a small JSON file, {"policy": "copy1", "pool": 2}. Nothing here is trained.

Policies (H = number of history pictures; the last one is the current picture):
  copyK    predict that the future looks like history picture K (0 = oldest)
  last     predict that nothing moves
  linear   last + (last - previous)
  repeat   last + (picture 1 - picture 0): replay the first change seen
A "latent" is the picture itself, averaged over pool x pool pixels.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from contextworld.benchmarks.adapters import AdapterProtocol, LatentWorldModelAdapter


class TrickAdapter(LatentWorldModelAdapter):
    def __init__(self, task: str, spec: dict) -> None:
        self.policy, self.pool, self.task = str(spec["policy"]), int(spec["pool"]), task
        self._protocol = AdapterProtocol(
            history_tokens=7 if task == "action_delay" else 3,
            action_block_raw_steps=5,
            action_dim=5 if task == "cube_gripper_carry" else 2,
            future_action_blocks=5,
        )

    @classmethod
    def from_contextworld_request(cls, request) -> TrickAdapter:
        return cls(request.task, json.loads(Path(request.checkpoint).read_text()))

    @property
    def protocol(self) -> AdapterProtocol:
        return self._protocol

    @property
    def metadata(self) -> dict:
        return {"adapter_id": f"trick:{self.policy}", "trained_model": False, "pool": self.pool}

    def frozen_state_hash(self) -> str:
        return hashlib.sha256(f"{self.policy}|{self.pool}|{self.task}".encode()).hexdigest()

    def encode_pixels(self, pixels: np.ndarray, *, batch_size: int) -> np.ndarray:
        n, h, w, c = pixels.shape
        p = self.pool
        out = np.empty((n, (h // p) * (w // p) * c), np.float32)
        for s in range(0, n, batch_size):
            b = np.asarray(pixels[s : s + batch_size])
            m = b.reshape(len(b), h // p, p, w // p, p, c).mean((2, 4), dtype=np.float32) / 255
            out[s : s + len(b)] = m.reshape(len(b), -1)
        return out

    def rollout_latents(self, input_pixels: np.ndarray, raw_action_blocks: np.ndarray, *, batch_size: int):
        future = raw_action_blocks.shape[1] - (self.protocol.history_tokens - 1)

        def e(k: int) -> np.ndarray:
            return self.encode_pixels(input_pixels[:, k], batch_size=batch_size)

        if self.policy == "last":
            pred = e(-1)
        elif self.policy == "linear":
            pred = 2 * e(-1) - e(-2)
        elif self.policy == "repeat":
            pred = e(-1) + e(1) - e(0)
        elif self.policy.startswith("copy"):
            pred = e(int(self.policy[4:]))
        else:
            raise ValueError(self.policy)
        return np.repeat(pred[:, None], future, axis=1)
