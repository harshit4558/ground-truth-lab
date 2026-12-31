"""Training loops for the eye and the predictor. The recipe is fixed in reports/cw/prereg_cw1_cw2.md section 3.

Both loops can continue after a machine fault: the clips of a step depend only on the seed and the step number.
A run fails if it gives invalid numbers, or if a predictor ends no better than "nothing moves" on held-out pairs.
A failed run is never repeated (pre-registration section 3).
"""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from gt.cw.data import GridClips, Store, draw_clips, prefetch, training_only
from gt.cw.eye import Eye, eye_loss, set_scale
from gt.cw.model import HEAD_START, Config, Predictor, losses

WEIGHT_DECAY, CLIP, WARM_UP = 0.001, 1.0, 0.05
EYE = {"steps": 30_000, "batch": 64, "lr": 3e-4}
SHORT = {"steps": 8_192, "batch": 128}
SAVE_EVERY, LOG_EVERY = 1_000, 50
SAMPLE = 2_048  # clips per source that set the scale of the grids and of the change


def rate(step: int, steps: int, begin: int = 0) -> float:
    """Share of the full learning rate: 5 % warm-up from `begin`, then a cosine over the whole run down to zero."""
    warm = max(1, round(WARM_UP * steps))
    up = min(1.0, (step - begin + 1) / warm)
    down = 0.5 * (1 + math.cos(math.pi * max(0, step - warm) / max(1, steps - warm)))
    return max(0.0, up) * down


def autocast(device: torch.device):
    return torch.autocast("cuda", torch.bfloat16) if device.type == "cuda" else nullcontext()


def optimiser(groups: list[list[torch.nn.Parameter]], lr: float) -> torch.optim.AdamW:
    return torch.optim.AdamW([{"params": g} for g in groups], lr=lr, weight_decay=WEIGHT_DECAY)


def update(opt: torch.optim.AdamW, loss: torch.Tensor, rates: list[float]) -> float:
    """One step. Each group has its own learning rate and its own gradient limit. Returns the largest gradient norm.

    Invalid gradients are returned as they are, and the weights are left alone.
    """
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norms = []
    for group, lr in zip(opt.param_groups, rates, strict=True):
        group["lr"] = lr
        if any(p.grad is not None for p in group["params"]):
            norms.append(float(torch.nn.utils.clip_grad_norm_(group["params"], CLIP)))
    if not all(map(math.isfinite, norms)):
        return math.nan
    opt.step()
    return max(norms)


class Run:
    """Folder of one run: settings, log, a checkpoint to continue from, and the final result."""

    def __init__(self, folder: Path, settings: dict) -> None:
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        file = self.folder / "settings.json"
        settings = json.loads(json.dumps(settings))
        if file.exists() and json.loads(file.read_text()) != settings:
            raise ValueError(f"{folder} belongs to a run with other settings")
        file.write_text(json.dumps(settings, indent=1))
        if (self.folder / "status.json").exists():
            raise ValueError(f"{folder} is already finished: {(self.folder / 'status.json').read_text()}")
        self.start = time.time()

    def log(self, **row) -> None:
        with (self.folder / "log.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")

    def save(self, step: int, model: torch.nn.Module, opt: torch.optim.Optimizer) -> None:
        temporary = self.folder / "continue.part"
        torch.save({"step": step, "model": model.state_dict(), "opt": opt.state_dict()}, temporary)
        temporary.rename(self.folder / "continue.pt")

    def resume(self, model: torch.nn.Module, opt: torch.optim.Optimizer, device: torch.device) -> int:
        file = self.folder / "continue.pt"
        if not file.exists():
            return 0
        c = torch.load(file, map_location=device, weights_only=True)
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        self.log(step=c["step"], note="continued after a stop")
        return c["step"]

    def finish(self, status: str, **numbers) -> dict:
        out = {"status": status, "seconds_since_start": round(time.time() - self.start, 1), **numbers}
        (self.folder / "status.json").write_text(json.dumps(out, indent=1))
        (self.folder / "continue.pt").unlink(missing_ok=True)
        return out


def train_eye(
    stores: list[Store], folder: Path, seed: int, device: torch.device, shape: dict | None = None, **recipe
) -> dict:
    """Autoencoder on training pictures only, half from each source."""
    recipe = EYE | recipe
    steps, batch = recipe["steps"], recipe["batch"]
    stores = [training_only(s) for s in stores]
    run = Run(folder, {"what": "eye", "seed": seed, **recipe, "stores": [str(s.folder) for s in stores]})
    torch.manual_seed(seed)
    eye = Eye(**(shape or {})).to(device)
    opt = optimiser([list(eye.parameters())], recipe["lr"])
    begin = run.resume(eye, opt, device)

    with ThreadPoolExecutor(8) as pool:

        def make(step: int) -> tuple[torch.Tensor, torch.Tensor]:
            rng = np.random.default_rng([seed, step, 1])
            one, two = [], []
            for store, clips in zip(stores, draw_clips(stores, batch, seed, step), strict=True):
                k = rng.integers(4, size=len(clips))
                one.append(store.pictures(store.windows[clips, k], pool))
                two.append(store.pictures(store.windows[clips, np.where(k == 0, 1, k - 1)], pool))
            return torch.cat(one), torch.cat(two)

        for step, (x, y) in enumerate(prefetch(make, range(begin, steps)), begin):
            with autocast(device):
                loss = eye_loss(eye, x.to(device), y.to(device))
            norm = update(opt, loss, [recipe["lr"] * rate(step, steps)])
            if not (math.isfinite(norm) and math.isfinite(loss.item())):
                return run.finish("failed", step=step)
            if step % LOG_EVERY == 0 or step == steps - 1:
                run.log(step=step, loss=loss.item(), grad=norm, seconds=round(time.time() - run.start, 1))
            if (step + 1) % SAVE_EVERY == 0:
                run.save(step + 1, eye, opt)

        eye.eval()
        rng = np.random.default_rng([seed, 2])
        sample = [s.windows[rng.choice(s.clips(held=False), SAMPLE)].ravel() for s in stores]
        set_scale(eye, (s.pictures(n, pool).to(device) for s, q in zip(stores, sample, strict=True)
                        for n in np.array_split(q, max(1, len(q) // 128))))  # fmt: skip
    torch.save({"shape": eye.shape, "state": eye.state_dict(), "seed": seed}, run.folder / "eye.pt")
    return run.finish("finished", steps=steps, loss=loss.item())


def load_eye(file: Path, device: torch.device) -> Eye:
    c = torch.load(file, map_location=device, weights_only=True)
    eye = Eye(**c["shape"]).to(device)
    eye.load_state_dict(c["state"])
    return eye.eval().requires_grad_(False)


def typical_change(clips: GridClips, seed: int = 0) -> float:
    """Mean squared change from the current picture to the answer, over training clips of one source."""
    choice = np.random.default_rng([seed, 3]).choice(clips.store.clips(held=False), SAMPLE)
    total = 0.0
    for part in np.array_split(choice, max(1, SAMPLE // 128)):
        g = clips.take(part)[0].float()
        total += float((g[:, -1] - g[:, -2]).square().mean((1, 2, 3)).sum())
    return total / SAMPLE


@torch.no_grad()
def held_out_error(model: Predictor, clips: GridClips, push_mean, push_std, device, batch: int = 256) -> dict:
    """Squared error on the held-out training pairs, as a share of the error of "nothing moves" (1 = no better)."""
    held = clips.store.clips(held=True)
    error = first = still = 0.0
    for part in np.array_split(held, max(1, len(held) // batch)):
        g, a = clips.take(part)
        g, a = g.to(device).float(), (a.to(device) - push_mean) / push_std
        change = g[:, -1] - g[:, -2]
        error += float((model(g[:, :-1], a) - g[:, -1]).square().mean((1, 2, 3)).sum())
        still += float(change.square().mean((1, 2, 3)).sum())
        if not model.cfg.plain:
            first += float((model.first(g[:, -2], a[:, -1]) - change).square().mean((1, 2, 3)).sum())
    out = {"held_out_error": error / still, "held_out_clips": len(held)}
    return out if model.cfg.plain else out | {"held_out_error_first_guess": first / still}


def train_predictor(
    cfg: Config, sources: list[GridClips], eye_file: Path, folder: Path, seed: int, lr: float,
    push_scale: tuple[np.ndarray, np.ndarray], device: torch.device, **recipe,
) -> dict:  # fmt: skip
    """sources: the ContextWorld task first, then the original data. Clips are drawn half and half."""
    recipe = SHORT | recipe
    steps, batch = recipe["steps"], recipe["batch"]
    stores = [training_only(s.store) for s in sources]
    changes = [typical_change(s) for s in sources]
    settings = {"what": "predictor", "config": cfg.as_dict(), "seed": seed, "lr": lr, **recipe, "eye": str(eye_file)}
    run = Run(folder, settings | {"stores": [str(s.folder) for s in stores], "typical_change": changes})
    torch.manual_seed(seed)
    model = Predictor(cfg).to(device)
    opt = optimiser(model.parts(), lr)
    begin = run.resume(model, opt, device)
    mean, std = (torch.from_numpy(v).to(device) for v in push_scale)
    weight = torch.cat([torch.full((batch // len(stores),), 1 / c) for c in changes]).to(device)
    head = round(HEAD_START * steps) if cfg.split else 0
    draw = torch.Generator(device)

    def make(step: int) -> tuple[torch.Tensor, torch.Tensor]:
        parts = [s.take(c) for s, c in zip(sources, draw_clips(stores, batch, seed, step), strict=True)]
        g, a = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
        return (g.pin_memory(), a.pin_memory()) if device.type == "cuda" else (g, a)

    for step, (g, a) in enumerate(prefetch(make, range(begin, steps)), begin):
        g, a = g.to(device, non_blocking=True).float(), (a.to(device, non_blocking=True) - mean) / std
        draw.manual_seed(seed * 1_000_003 + step)
        with autocast(device):
            loss, parts = losses(model, g, a, weight, step >= head, draw)
        rates = [lr * rate(step, steps)]
        if cfg.split:  # the correction starts later and gets its own warm-up
            rates.append(lr * rate(step, steps, head) if step >= head else 0.0)
        norm = update(opt, loss, rates)
        if not (math.isfinite(norm) and math.isfinite(loss.item())):
            return run.finish("failed", step=step)
        if step % LOG_EVERY == 0 or step == steps - 1:
            row = {k: float(v) for k, v in parts.items()}
            run.log(step=step, **row, grad=norm, seconds=round(time.time() - run.start, 1))
        if (step + 1) % SAVE_EVERY == 0:
            run.save(step + 1, model, opt)
    model.eval()
    held = held_out_error(model, sources[0], mean, std, device)
    # One file with everything a scorer needs: the frozen eye, the predictor and the scale of the commands.
    eye = torch.load(eye_file, map_location="cpu", weights_only=True)
    torch.save(
        {"eye": eye, "config": cfg.as_dict(), "state": model.state_dict(), "push_mean": mean.cpu(),
         "push_std": std.cpu(), "seed": seed, "lr": lr},
        run.folder / "model.pt",
    )  # fmt: skip
    worked = math.isfinite(held["held_out_error"]) and held["held_out_error"] < 1
    return run.finish("finished" if worked else "failed", steps=steps, **held)


def load_predictor(file: Path, device: torch.device) -> tuple[Eye, Predictor, torch.Tensor, torch.Tensor]:
    c = torch.load(file, map_location=device, weights_only=True)
    eye = Eye(**c["eye"]["shape"]).to(device)
    eye.load_state_dict(c["eye"]["state"])
    model = Predictor(Config(**c["config"])).to(device)
    model.load_state_dict(c["state"])
    for m in (eye, model):
        m.eval().requires_grad_(False)
    return eye, model, c["push_mean"], c["push_std"]
