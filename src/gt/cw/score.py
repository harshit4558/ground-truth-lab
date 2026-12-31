"""Scoring: the adapter for the official ContextWorld scorer, our own count per pair, and the decision rules.

The headline numbers come from the official scorer. Our count gives the same numbers per pair, which the intervals
need; `scripts/cw1.py score` stops if the two disagree. Rules: reports/cw/prereg_cw1_cw2.md sections 4 and 5.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import avg_pool2d

from gt.cw.train import load_predictor

DRAWS = 10_000


class Scorable:
    """A trained predictor with its eye: pictures and raw commands in, flat grids out."""

    def __init__(self, checkpoint: Path, device: str = "cpu") -> None:
        self.device = torch.device(device)
        self.eye, self.model, self.mean, self.std = load_predictor(Path(checkpoint), self.device)

    def _in(self, pictures: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.array(pictures, np.uint8)).to(self.device).permute(0, 3, 1, 2)

    @torch.no_grad()
    def encode(self, pictures: np.ndarray, batch: int = 64) -> np.ndarray:
        """uint8 [n, 224, 224, 3] -> [n, 12544]."""
        parts = [self.eye.encode(self._in(pictures[s : s + batch])) for s in range(0, len(pictures), batch)]
        return torch.cat(parts).flatten(1).float().cpu().numpy()

    def _clips(self, pictures: np.ndarray, commands: np.ndarray, batch: int):
        h = self.model.cfg.history
        for s in range(0, len(pictures), batch):
            x = self._in(pictures[s : s + batch].reshape(-1, *pictures.shape[2:]))
            grids = self.eye.encode(x)
            pushes = torch.from_numpy(np.array(commands[s : s + batch], np.float32)).to(self.device)
            yield grids.reshape(-1, h, *grids.shape[1:]), (pushes - self.mean) / self.std

    @torch.no_grad()
    def rollout(self, pictures: np.ndarray, commands: np.ndarray, batch: int = 64) -> np.ndarray:
        """pictures [n, history, 224, 224, 3], raw commands [n, history - 1 + future, 5, dim] -> [n, future, 12544]."""
        out = [self.model.rollout(g, a).flatten(2) for g, a in self._clips(pictures, commands, batch)]
        return torch.cat(out).float().cpu().numpy()

    @torch.no_grad()
    def blank(self, pictures: np.ndarray, commands: np.ndarray, batch: int = 64) -> np.ndarray:
        """Next step with the history hidden (two-part versions only)."""
        out = [self.model(g, a, blank=True).flatten(1) for g, a in self._clips(pictures, commands, batch)]
        return torch.cat(out).float().cpu().numpy()

    @torch.no_grad()
    def code(self, pictures: np.ndarray, commands: np.ndarray, batch: int = 64) -> tuple[np.ndarray, np.ndarray]:
        """What the history reader wrote: the code [n, 32], or the belief's 16 means and 16 widths."""
        first, second = [], []
        for g, a in self._clips(pictures, commands, batch):
            code, belief = self.model.read(g, a)
            first.append(belief.get("mean", code))
            second.append(belief.get("width", torch.zeros_like(code)))
        return torch.cat(first).cpu().numpy(), torch.cat(second).cpu().numpy()

    @torch.no_grad()
    def drawn(self, grids: np.ndarray, batch: int = 64) -> np.ndarray:
        """Predictions decoded into pictures, averaged over 2 x 2 px: the plain space for NRE."""
        g = torch.from_numpy(grids).reshape(-1, 16, 28, 28)
        out = [avg_pool2d(self.eye.decode(g[s : s + batch].to(self.device)), 2) for s in range(0, len(g), batch)]
        return torch.cat(out).flatten(1).cpu().numpy()

    def state_hash(self) -> str:
        h = hashlib.sha256()
        for m in (self.eye, self.model):
            for name, v in sorted(m.state_dict().items()):
                h.update(name.encode() + v.cpu().numpy().tobytes())
        return h.hexdigest()


def official_adapter():
    """The adapter class for `contextworld.benchmarks.external_model_cli`. Built here because it needs their package."""
    from contextworld.benchmarks.adapters import AdapterProtocol, LatentWorldModelAdapter

    class OwnModelAdapter(LatentWorldModelAdapter):
        def __init__(self, checkpoint: Path, device: str) -> None:
            self.own = Scorable(checkpoint, device)

        @classmethod
        def from_contextworld_request(cls, request):
            return cls(Path(request.checkpoint), str(request.device))

        @property
        def protocol(self):
            c = self.own.model.cfg
            return AdapterProtocol(
                history_tokens=c.history,
                action_block_raw_steps=c.block_steps,
                action_dim=c.action_dim,
                future_action_blocks=5 if c.history == 3 else 3,
            )

        @property
        def metadata(self) -> dict:
            return {"adapter_id": "ground-truth-own-model", "config": self.own.model.cfg.as_dict()}

        def frozen_state_hash(self) -> str:
            return self.own.state_hash()

        def encode_pixels(self, pixels, *, batch_size: int):
            return self.own.encode(pixels, min(batch_size, 64))

        def rollout_latents(self, input_pixels, raw_action_blocks, *, batch_size: int):
            return self.own.rollout(input_pixels, raw_action_blocks, min(batch_size, 64))

    return OwnModelAdapter


def pair_scores(predicted: np.ndarray, answers: np.ndarray) -> dict[str, np.ndarray]:
    """Per pair, for flat arrays [pairs, 2 worlds, d]: accuracy and history (0, 0.5 or 1), the two halves of NRE,
    and the margin: how clear the closest decision is, as a share of the gap between the two answers."""
    p, t = np.asarray(predicted, np.float64), np.asarray(answers, np.float64)

    def gap(i: int, j: int) -> np.ndarray:
        return np.square(p[:, i] - t[:, j]).mean(1)

    own, wrong = np.stack([gap(0, 0), gap(1, 1)]), np.stack([gap(0, 1), gap(1, 0)])
    swapped = np.stack([gap(1, 0), gap(0, 1)])  # the other history's prediction against the same answer
    want = t[:, 1] - t[:, 0]
    wanted = np.square(want).mean(1)
    return {
        "accuracy": (own < wrong).mean(0),
        "history": (own < swapped).mean(0),
        "missed": np.square(p[:, 1] - p[:, 0] - want).mean(1),
        "wanted": wanted,
        "margin": np.minimum(np.abs(own - wrong), np.abs(own - swapped)).min(0) / wanted,
    }


def nre(table: dict[str, np.ndarray]) -> float:
    """The official NRE: missed response over wanted response, summed over all pairs before dividing."""
    return float(table["missed"].sum() / table["wanted"].sum())


# ---- decision rules. An accuracy table is [seeds, pairs]; a failed seed is a row of 0.5. ----


def by_scene(table: np.ndarray, scenes: np.ndarray) -> np.ndarray:
    """[seeds, pairs] -> [seeds, scenes]. Linked pairs count as one unit in every interval."""
    names, place = np.unique(scenes, return_inverse=True)
    return np.stack([np.bincount(place, row) / np.bincount(place) for row in np.atleast_2d(table)])


def _resample(n: int, rng: np.random.Generator, draws: int = DRAWS) -> np.ndarray:
    return rng.integers(n, size=(draws, n))


def interval(table: np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    """Mean and two-sided 95 % interval over whole units (pairs, or scenes of linked pairs). In points out of 100."""
    v = 100 * np.asarray(table, float).mean(0)
    b = v[_resample(len(v), np.random.default_rng(seed))].mean(1)
    return float(v.mean()), *(float(x) for x in np.quantile(b, [0.025, 0.975]))


def beats_guessing(tables: dict[str, np.ndarray]) -> dict:
    """CW1: friction accuracy of A or B, lower 95 % limit above 60 %."""
    out = {name: interval(t) for name, t in tables.items()}
    return {"intervals": out, "pass": any(low > 60 for _, low, _ in out.values())}


def cw1_decision(tables: dict[str, np.ndarray], runs: dict[str, list[dict]], halved: bool = False) -> dict:
    """Both CW1 rules for the predictors: every run is stable, and A or B beats guessing. runs: status per seed.

    After the one repeat at half the learning rate, an unstable A is left out and B is judged alone.
    """
    stable = {v: all(r["status"] == "finished" and r["held_out_error"] < 1 for r in seeds) for v, seeds in runs.items()}
    left = [v for v in tables if stable[v] or not (halved and v == "A")]
    guess = beats_guessing({v: tables[v] for v in left})
    return {"stable": stable, "judged": left, "beats_guessing": guess,
            "pass": all(stable[v] for v in left) and guess["pass"]}  # fmt: skip


def push_checks(development: np.ndarray, harder: dict[str, np.ndarray], seed: int = 0) -> dict:
    """Does our drawing style matter, and does the model do more than remember the released push?"""
    same = interval(harder["exam_same"] - development, seed)  # the same 256 released starts, but other pair numbers
    low = interval(harder["history"], seed)[1]
    return {
        "exam_same_minus_development": same,
        "drawing_style_matters": same[2] < 0,
        "history_set_lower_limit": low,
        "may_say": "works out friction" if low > 65 else "solves the released push",
    }


def compare(new: dict[str, np.ndarray], old: dict[str, np.ndarray], seed: int = 0, failed: bool = False) -> dict:
    """CW2: accuracy tables per task, version `new` against `old`. The four conditions for "shown to help".

    failed: a run failed that makes this comparison "not shown" whatever the numbers say (section 5). Otherwise a
    failed seed of the older version, which counts as 50 %, would look like a gain of the newer one.
    """
    if set(new) != set(old) or not new:
        raise ValueError("both versions need the same tasks")
    means = {t: (100 * float(np.mean(new[t])), 100 * float(np.mean(old[t]))) for t in new}
    silent = [t for t, (a, b) in means.items() if abs(a - 50) <= 3 and abs(b - 50) <= 3]
    used = [t for t in sorted(new) if t not in silent]
    out = {"means": means, "no_information": silent, "used": used}
    if not used:
        return out | {"failed_run": failed, "helps": False, "reason": "both versions are at chance on every task"}
    diff = {t: 100 * (np.asarray(new[t], float) - np.asarray(old[t], float)) for t in used}
    rng = np.random.default_rng(seed)
    draws = np.mean([d.mean(0)[_resample(d.shape[1], rng)].mean(1) for d in diff.values()], 0)
    rise = float(np.mean([d.mean() for d in diff.values()]))
    low, high = (float(x) for x in np.quantile(draws, [0.025, 0.975]))
    seeds = np.mean([d.mean(1) for d in diff.values()], 0)
    needed = 4.0 if silent else 2.0
    helps = {
        f"rise of at least {needed:g} points": rise >= needed,
        "interval above zero": low > 0,
        "positive in every seed": bool((seeds > 0).all()),
        "no task falls by more than 3 points": all(float(d.mean()) >= -3 for d in diff.values()),
    }
    return out | {"rise": rise, "interval": (low, high), "per_seed": seeds.tolist(), "conditions": helps,
                  "failed_run": failed, "helps": all(helps.values()) and not failed}  # fmt: skip


def keep_belief(new: dict[str, np.ndarray], old: dict[str, np.ndarray], seed: int = 0, failed: bool = False) -> bool:
    """D stays if the lower 95 % limit of its change against the base is above -5 points."""
    r = compare(new, old, seed, failed)
    return not failed and "interval" in r and r["interval"][0] > -5


def pairs_needed(published: float, pairs: int = 256, level: float = 0.05) -> int:
    """Smallest number of correct pairs that beats a published score (exact one-sided binomial test)."""
    p, tail = published / 100, 0.0
    for k in range(pairs, -1, -1):
        tail += math.comb(pairs, k) * p**k * (1 - p) ** (pairs - k)
        if tail > level:
            return k + 1
    return 0
