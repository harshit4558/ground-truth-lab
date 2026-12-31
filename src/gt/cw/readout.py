"""Readouts: small extra models that only measure what our model's numbers contain. They never train the model.

Eye tests (pre-registration section 5): can friction, damping and the block's place be read from the eye's grids? The
same readout is first run on the raw pictures, to show that it is strong enough.
Confidence test: does the model know how sure it is about friction?
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn

from gt.cw.eye import GRID, PICTURE

TABLE = 512  # PushT coordinates run from 0 to 512
QUARTERS = {"friction": 1, "damping": 4}  # damping shows a square, which looks the same after every quarter turn
LIMITS = {"clue": 0.95, "place_median": 0.25, "place_90": 0.5, "turn_median": 0.5}


def raw_cells(pictures: Tensor) -> Tensor:
    """Raw pictures in the eye's layout: every 8 x 8 px cell becomes 192 numbers. Nothing is lost."""
    return nn.functional.pixel_unshuffle(pictures.float() / 127.5 - 1, PICTURE // GRID)


def _convs(channels: int, width: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for k in range(4):
        layers += [nn.Conv2d(channels if k == 0 else width, width, 3, padding=1), nn.GroupNorm(8, width), nn.GELU()]
    return nn.Sequential(*layers)


class ClueReadout(nn.Module):
    """History grids, side by side -> which of the two worlds."""

    def __init__(self, channels: int, width: int = 128) -> None:
        super().__init__()
        self.convs = _convs(channels, width)
        self.out = nn.Sequential(nn.AvgPool2d(4), nn.Flatten(), nn.Linear(width * (GRID // 4) ** 2, 1))

    def forward(self, x: Tensor) -> Tensor:
        return self.out(self.convs(x))[:, 0]


class PlaceReadout(nn.Module):
    """One grid -> block centre in px of 224 and its direction. Every cell votes, and the votes are weighed."""

    def __init__(self, channels: int, width: int = 128) -> None:
        super().__init__()
        self.convs, self.votes = _convs(channels, width), nn.Conv2d(width, 5, 1)
        line = (torch.arange(GRID) + 0.5) * (PICTURE / GRID)
        self.register_buffer("cells", torch.stack(torch.meshgrid(line, line, indexing="xy")))

    def forward(self, x: Tensor) -> Tensor:
        weight, move, turn = self.votes(self.convs(x)).float().split([1, 2, 2], 1)
        weight = weight.flatten(2).softmax(-1)
        places = (self.cells + 8 * move).flatten(2)
        return torch.cat([(weight * places).sum(-1), (weight * turn.flatten(2)).sum(-1)], 1)


def pose_targets(pose: np.ndarray, quarters: int = 1) -> np.ndarray:
    """(x, y, angle) in table units -> centre in px and direction as cosine and sine. A block that looks the same after
    each of `quarters` turns gets one direction for all of them."""
    a = quarters * pose[:, 2]
    return np.c_[pose[:, :2] * PICTURE / TABLE, np.cos(a), np.sin(a)].astype(np.float32)


def place_errors(out: np.ndarray, target: np.ndarray, quarters: int = 1) -> dict[str, float]:
    centre = np.hypot(*(out[:, :2] - target[:, :2]).T)
    a = np.arctan2(out[:, 3], out[:, 2]) - np.arctan2(target[:, 3], target[:, 2])
    turn = np.degrees(np.abs((a + np.pi) % (2 * np.pi) - np.pi)) / quarters
    return {
        "place_median": float(np.median(centre)),
        "place_90": float(np.quantile(centre, 0.9)),
        "turn_median": float(np.median(turn)),
    }


def fit(model: nn.Module, take, n: int, loss, device, steps: int, seed: int, batch: int = 128, lr: float = 1e-3):
    """take(numbers) -> (input, target) on the device. AdamW with a cosine, always the last step."""
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    rng = np.random.default_rng([seed, 4])
    for _ in range(steps):
        x, y = take(rng.integers(n, size=batch))
        opt.zero_grad(set_to_none=True)
        loss(model(x), y).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        plan.step()
    return model.eval()


def place_loss(out: Tensor, target: Tensor) -> Tensor:
    return (out[:, :2] - target[:, :2]).abs().mean() + 10 * (out[:, 2:] - target[:, 2:]).abs().mean()


def split_scenes(scenes: np.ndarray, seed: int = 0, share: float = 0.8) -> np.ndarray:
    """True for the fitting part: 80 % of the scenes, so that whole pairs stay together."""
    names = np.unique(scenes)
    chosen = np.random.default_rng([seed, 5]).permutation(names)[: round(share * len(names))]
    return np.isin(scenes, chosen)


def verdict(clue: dict[str, float], place: dict[str, dict[str, float]]) -> bool:
    """Every task must meet every limit on its own."""
    return all(v >= LIMITS["clue"] for v in clue.values()) and all(
        p[k] <= LIMITS[k] for p in place.values() for k in ("place_median", "place_90", "turn_median")
    )


# ---- confidence test ----


def _log_odds(p: np.ndarray) -> np.ndarray:
    return np.log(p) - np.log1p(-p)


def _bounded(p: np.ndarray) -> np.ndarray:
    return np.clip(p, 0.001, 0.999)


def _probability(z: np.ndarray, spread: np.ndarray | None, temperature: float, draws: int = 1000) -> np.ndarray:
    """Probability of high friction from the readout's score. With a spread, averaged over draws from the belief."""
    from scipy.special import expit

    if spread is not None:
        z = z[:, None] + spread[:, None] * np.random.default_rng(6).normal(size=(len(z), draws))
    p = expit(z / temperature)
    return _bounded(p if spread is None else p.mean(1))


class FrictionReadout:
    """Logistic readout of friction, fitted on half A only. x: the belief's 16 means, or the plain code's 32 numbers.

    With widths (the belief), every probability is averaged over draws from the bell curves, also while the
    temperature is fitted. The temperature uses the held-out folds, so it is not fitted on points the readout has seen.
    """

    def __init__(self, x: np.ndarray, y: np.ndarray, pairs: np.ndarray, width: np.ndarray | None = None) -> None:
        from scipy.optimize import minimize_scalar
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import GroupKFold

        # The spread of what the belief says, its own width included. Otherwise a curve that says nothing (mean near 0,
        # width near 1) would be blown up and drown the useful ones.
        inside = 0.0 if width is None else (width**2).mean(0)
        self.shift, self.scale = x.mean(0), np.sqrt(x.var(0) + inside) + 1e-6
        z, best = (x - self.shift) / self.scale, None
        folds = list(GroupKFold(5).split(z, y, pairs))
        for c in np.logspace(-3, 3, 13):
            score, spread = np.zeros(len(y)), None if width is None else np.zeros(len(y))
            for a, b in folds:
                m = LogisticRegression(C=c, max_iter=5000).fit(z[a], y[a])
                score[b] = m.decision_function(z[b])
                if width is not None:
                    spread[b] = self._spread(m.coef_[0] / self.scale, width[b])
            cost = np.logaddexp(0, np.where(y == 1, -score, score)).mean()
            if best is None or cost < best[0]:
                best = (cost, float(c), score, spread)
        _, self.c, score, spread = best
        self.model = LogisticRegression(C=self.c, max_iter=5000).fit(z, y)
        fitted = minimize_scalar(
            lambda u: log_loss(_probability(score, spread, np.exp(u)), y).mean(), bounds=(-4, 4), method="bounded"
        )
        self.temperature = float(np.exp(fitted.x))

    @staticmethod
    def _spread(weights: np.ndarray, width: np.ndarray) -> np.ndarray:
        return np.sqrt((width**2) @ weights**2)  # a weighted sum of bell curves is a bell curve

    def __call__(self, x: np.ndarray, width: np.ndarray | None = None) -> np.ndarray:
        score = self.model.decision_function((x - self.shift) / self.scale)
        spread = None if width is None else self._spread(self.model.coef_[0] / self.scale, width)
        return _probability(score, spread, self.temperature)


def log_loss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def calibration_slope(p: np.ndarray, y: np.ndarray) -> float:
    """1 = the stated confidence is right; below 1 = too sure; above 1 = too careful."""
    from sklearn.linear_model import LogisticRegression

    return float(LogisticRegression(C=np.inf, max_iter=5000).fit(_log_odds(p)[:, None], y).coef_[0, 0])


def confidence_test(
    belief: list[np.ndarray | None], base: list[np.ndarray], y: np.ndarray, pairs: np.ndarray, no_clue: np.ndarray
) -> dict:
    """Probabilities on half B, one array per seed, for the belief and for the base. Pass needs all three conditions.

    A failed seed of the belief is None: it counts as "always 50 %" in the log-loss and as not met in the other two.
    """
    names, place = np.unique(pairs, return_inverse=True)
    whole = [np.full(len(y), 0.5) if p is None else p for p in belief]
    gain = np.mean([log_loss(p, y) - log_loss(q, y) for p, q in zip(whole, base, strict=True)], 0)
    per_pair = np.bincount(place, gain) / np.bincount(place)
    pick = np.random.default_rng(7).integers(len(names), size=(10_000, len(names)))
    low, high = np.quantile(per_pair[pick].mean(1), [0.025, 0.975])
    slopes = [None if p is None else calibration_slope(p, y) for p in belief]
    unsure = [None if p is None else float(np.median(np.abs(100 * p[no_clue] - 50))) for p in belief]
    passed = {
        "lower log-loss than the base": bool(high < 0),
        "slope between 0.7 and 1.4 in 2 of 3 seeds": sum(s is not None and 0.7 <= s <= 1.4 for s in slopes) >= 2,
        "unsure when there is no clue in 2 of 3 seeds": sum(u is not None and u <= 15 for u in unsure) >= 2,
    }
    return {
        "log_loss_change": (float(per_pair.mean()), float(low), float(high)),
        "slopes": slopes,
        "distance_from_50_without_clue": unsure,
        "conditions": passed,
        "pass": all(passed.values()),
    }
