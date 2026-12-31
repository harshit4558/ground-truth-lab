"""Our predictor (docs/planning/21_OWN_MODEL_DESIGN.md): the plain version A and the two-part versions B0, B, C, D.

Names: "A" plain, "B0" two parts with one ordinary loss, "B" two parts with the split rule. "+match" adds the match
table (O1) and "+belief" replaces the plain code by the belief (O2). C is the chosen base "+match", D is "+belief".
Everything works on the eye's scaled grids. No label, hidden value or pair number ever enters this file.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from gt.cw.eye import CHANNELS, GRID

PATCH = 2
TOKENS = (GRID // PATCH) ** 2
CELL = CHANNELS * PATCH**2
CODE, FIXED, MOVING = 32, 12, 4  # the belief has 12 curves for fixed properties and 4 for what does not stay fixed
REACH = 3  # the match table looks up to 3 cells away
BELIEF_WEIGHT = 0.001
HEAD_START = 0.25


@dataclass(frozen=True)
class Config:
    name: str
    history: int = 3  # pictures, the current one included
    action_dim: int = 2
    block_steps: int = 5  # raw steps between two pictures
    width: int = 256
    plain_layers: int = 12
    first_layers: int = 6
    correction_layers: int = 4

    def __post_init__(self) -> None:
        base, *parts = self.name.split("+")
        if base not in ("A", "B0", "B") or not set(parts) <= {"match", "belief"} or len(parts) != len(set(parts)):
            raise ValueError(f"unknown version {self.name!r}")
        if base == "A" and "belief" in parts:
            raise ValueError("version A has no code that a belief could replace")

    @property
    def plain(self) -> bool:
        return self.name.split("+")[0] == "A"

    @property
    def split(self) -> bool:
        return self.name.split("+")[0] == "B"

    @property
    def match(self) -> bool:
        return "+match" in self.name

    @property
    def belief(self) -> bool:
        return "+belief" in self.name

    def as_dict(self) -> dict:
        return asdict(self)


class Block(nn.Module):
    """Standard pre-norm transformer layer. With a code, the code shifts and scales what the layer reads."""

    def __init__(self, width: int, code: int = 0, heads: int = 8) -> None:
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        self.film = nn.Linear(code, 4 * width) if code else None
        if self.film is not None:
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)

    def forward(self, x: Tensor, code: Tensor | None = None) -> Tensor:
        a = b = c = d = 0.0
        if self.film is not None:
            a, b, c, d = self.film(code)[:, None].chunk(4, -1)
        y = self.norm1(x) * (1 + a) + b
        n, t, w = y.shape
        q, k, v = self.qkv(y).reshape(n, t, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, t, w))
        return x + self.mlp(self.norm2(x) * (1 + c) + d)


class GridNet(nn.Module):
    """A transformer that reads grids and pushes (and maybe a code) and returns a change of the current grid."""

    def __init__(self, layers: int, width: int, channels: int, steps: int, action_dim: int, code: int = 0) -> None:
        super().__init__()
        self.cells = nn.Linear(channels * PATCH**2, width)
        self.place = nn.Parameter(0.02 * torch.randn(1, TOKENS, width))
        self.push = nn.Linear(action_dim, width)
        self.when = nn.Parameter(0.02 * torch.randn(1, steps, width))
        self.code = nn.Linear(code, width) if code else None
        self.blocks = nn.ModuleList(Block(width, code) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(width), nn.Linear(width, CELL)
        nn.init.zeros_(self.head.weight)  # the first prediction of every part is "no change"
        nn.init.zeros_(self.head.bias)

    def forward(self, grid: Tensor, pushes: Tensor, code: Tensor | None = None) -> Tensor:
        """grid [n, channels, 28, 28], pushes [n, steps, action_dim], code [n, 32] -> change [n, 16, 28, 28]."""
        x = self.cells(F.pixel_unshuffle(grid, PATCH).flatten(2).transpose(1, 2)) + self.place
        x = torch.cat([x, self.push(pushes) + self.when], 1)
        if self.code is not None:
            x = torch.cat([x, self.code(code)[:, None]], 1)
        for block in self.blocks:
            x = block(x, code)
        y = self.head(self.norm(x[:, :TOKENS])).transpose(1, 2)
        return F.pixel_shuffle(y.reshape(len(y), CELL, GRID // PATCH, GRID // PATCH), PATCH)


class MatchTable(nn.Module):
    """O1: how well each cell matches its neighbours, up to 3 cells away, in the next grid. 49 numbers per cell."""

    channels = (2 * REACH + 1) ** 2

    def __init__(self, features: int = 32) -> None:
        super().__init__()
        self.look = nn.Conv2d(CHANNELS, features, 3, padding=1)

    def forward(self, before: Tensor, after: Tensor) -> Tensor:
        a, b = (F.normalize(self.look(z).float(), dim=1) for z in (before, after))
        n, f, h, w = b.shape
        near = F.unfold(b, 2 * REACH + 1, padding=REACH).reshape(n, f, self.channels, h, w)
        return (a[:, :, None] * near).sum(1)


class Residual(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.GroupNorm(8, width),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GroupNorm(8, width),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.body(x)


class Reader(nn.Module):
    """Looks at each history step (grid before, grid after, pushes up to then) and writes a code of 32 numbers."""

    def __init__(self, cfg: Config, features: int = 256) -> None:
        super().__init__()
        self.cfg = cfg
        self.match = MatchTable() if cfg.match else None
        pushes = (cfg.history - 1) * cfg.block_steps * cfg.action_dim
        channels = 2 * CHANNELS + pushes + (MatchTable.channels if cfg.match else 0)
        self.look = nn.Sequential(
            nn.Conv2d(channels, 64, 3, padding=1),
            Residual(64),
            nn.Conv2d(64, 96, 3, stride=2, padding=1),
            Residual(96),
            nn.Conv2d(96, 128, 3, stride=2, padding=1),
            Residual(128),
            nn.Conv2d(128, 32, 1),
            nn.Flatten(),
            nn.Linear(32 * (GRID // 4) ** 2, features),
            nn.LayerNorm(features),
            nn.GELU(),
        )
        per_step, last = (2 * FIXED, 2 * MOVING) if cfg.belief else (CODE - 8, 8)
        self.per_step, self.last = nn.Linear(features, per_step), nn.Linear(features, last)

    def forward(self, grids: Tensor, pushes: Tensor, draw: torch.Generator | None = None) -> tuple[Tensor, dict]:
        """grids [n, history, 16, 28, 28] and the pushes between them [n, history - 1, steps, dim] -> code, belief."""
        n, steps = len(grids), self.cfg.history - 1
        seen = []
        for t in range(steps):  # the newest push is always in the last place, later pushes are never shown
            past = pushes[:, : t + 1].flatten(1)
            seen.append(F.pad(past, (pushes[0].numel() - past.shape[1], 0)))
        before, after = grids[:, :-1].flatten(0, 1), grids[:, 1:].flatten(0, 1)
        x = [before, after, torch.stack(seen, 1).flatten(0, 1)[..., None, None].expand(-1, -1, GRID, GRID)]
        if self.match is not None:
            x.append(self.match(before, after))
        h = self.look(torch.cat(x, 1)).reshape(n, steps, -1)
        a, b = self.per_step(h).float(), self.last(h[:, -1]).float()
        if not self.cfg.belief:
            return torch.cat([a.mean(1), b], 1), {}
        # O2: every step gives bell curves. Multiplying them with the starting curve N(0, 1) adds up their evidence.
        (m1, e1), (m2, e2) = a.chunk(2, -1), b.chunk(2, -1)
        e1, e2 = F.softplus(e1), F.softplus(e2)
        precision = 1 + torch.cat([e1.sum(1), e2], 1)
        mean = torch.cat([(e1 * m1).sum(1), e2 * m2], 1) / precision
        width = precision.rsqrt()
        value = mean
        if draw is not None:
            value = mean + width * torch.randn(mean.shape, generator=draw, device=mean.device)
        pull = 0.5 * (mean.square() + width.square() - 1 - 2 * width.log()).sum(1)
        return torch.cat([value, width.log()], 1), {"mean": mean, "width": width, "pull": pull}


class Predictor(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        w, steps, dim = cfg.width, cfg.block_steps, cfg.action_dim
        if cfg.plain:
            self.match = MatchTable() if cfg.match else None
            channels = cfg.history * CHANNELS + ((cfg.history - 1) * MatchTable.channels if cfg.match else 0)
            self.whole = GridNet(cfg.plain_layers, w, channels, cfg.history * steps, dim)
        else:
            self.first = GridNet(cfg.first_layers, w, CHANNELS, steps, dim)
            self.reader = Reader(cfg)
            self.correction = GridNet(cfg.correction_layers, w, CHANNELS, steps, dim, CODE)

    def parts(self) -> list[list[nn.Parameter]]:
        """Parameters grouped by the loss that trains them. Gradients are clipped inside each group."""
        if not self.cfg.split:
            return [list(self.parameters())]
        return [list(self.first.parameters()), [*self.reader.parameters(), *self.correction.parameters()]]

    def read(self, grids: Tensor, pushes: Tensor, draw: torch.Generator | None = None) -> tuple[Tensor, dict]:
        return self.reader(grids, pushes[:, :-1], draw)

    def change(self, grids: Tensor, pushes: Tensor) -> Tensor:
        """Version A: the whole change at once, from all grids (the current one last) and all pushes."""
        x = [grids.flatten(1, 2)]
        if self.match is not None:
            x += [self.match(grids[:, t], grids[:, t + 1]) for t in range(self.cfg.history - 1)]
        return self.whole(torch.cat(x, 1), pushes.flatten(1, 2))

    def forward(self, grids: Tensor, pushes: Tensor, blank: bool = False) -> Tensor:
        """The predicted next grid. blank=True hides the history (two-part versions only), as a wiring check."""
        if self.cfg.plain:
            if blank:
                raise ValueError("a blank history is only defined for the two-part versions")
            return grids[:, -1] + self.change(grids, pushes)
        code = self.read(grids, pushes)[0]
        return self.step(grids[:, -1], pushes[:, -1], torch.zeros_like(code) if blank else code)

    def step(self, now: Tensor, push: Tensor, code: Tensor) -> Tensor:
        return now + self.first(now, push) + self.correction(now, push, code)

    def rollout(self, grids: Tensor, pushes: Tensor) -> Tensor:
        """Several steps ahead: pushes [n, history - 1 + future, steps, dim]. Predictions are fed back in; the two-part
        versions keep the code, the plain version moves its window along."""
        h, out = self.cfg.history, []
        future = pushes.shape[1] - (h - 1)
        code = None if self.cfg.plain else self.read(grids, pushes[:, :h])[0]
        for k in range(future):
            if code is None:
                nxt = self(grids, pushes[:, k : k + h])
                grids = torch.cat([grids[:, 1:], nxt[:, None]], 1)
            else:
                nxt = self.step(grids[:, -1] if k == 0 else out[-1], pushes[:, h - 1 + k], code)
            out.append(nxt)
        return torch.stack(out, 1)


def losses(
    model: Predictor, grids: Tensor, pushes: Tensor, weight: Tensor, started: bool, draw: torch.Generator | None
) -> tuple[Tensor, dict]:
    """Training loss on clips [n, history + 1, ...]; the last grid is the answer.

    weight: one over the typical squared change of the clip's source, so "nothing moves" scores 1 in both sources.
    started: False during the head start of the split rule, when only the first guess trains.
    """
    past, change = grids[:, :-1], grids[:, -1] - grids[:, -2]

    def error(p: Tensor, target: Tensor) -> Tensor:
        return (weight * (p.float() - target).square().mean((1, 2, 3))).mean()

    if model.cfg.plain:
        e = error(model.change(past, pushes), change)
        return e, {"error": e.detach()}
    now, push = past[:, -1], pushes[:, -1]
    first = model.first(now, push).float()
    if model.cfg.split and not started:
        e = error(first, change)
        return e, {"first": e.detach()}
    code, belief = model.read(past, pushes, draw if model.cfg.belief else None)
    correction = model.correction(now, push, code).float()
    # The split rule S: the correction's target is what the first guess got wrong, and no signal flows back into it.
    e = error((first.detach() if model.cfg.split else first) + correction, change)
    log = {"error": e.detach(), "first": error(first.detach(), change).detach()}
    loss = e + error(first, change) if model.cfg.split else e
    if belief:
        log["pull"] = belief["pull"].detach().mean()
        loss = loss + BELIEF_WEIGHT * belief["pull"].mean()
    return loss, log


def count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
