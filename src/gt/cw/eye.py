"""The eye: a small convolutional autoencoder, 224 x 224 picture <-> 28 x 28 grid of 16 numbers (21_... section 3.1)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

GRID, CHANNELS, PICTURE = 28, 16, 224
CHANGED_LEVELS, CHANGED_WEIGHT = 8, 10.0


class Norm(nn.LayerNorm):
    """Normalises the channels of each place on its own, so a change in one corner never moves the numbers elsewhere."""

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ConvBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(width, width, 7, padding=3, groups=width),
            Norm(width),
            nn.Conv2d(width, 4 * width, 1),
            nn.GELU(),
            nn.Conv2d(4 * width, width, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.body(x)


def _blocks(width: int, n: int) -> list[nn.Module]:
    return [ConvBlock(width) for _ in range(n)]


def _up(width_in: int, width_out: int) -> list[nn.Module]:
    return [Norm(width_in), nn.Conv2d(width_in, 4 * width_out, 1), nn.PixelShuffle(2)]


class Eye(nn.Module):
    def __init__(self, widths: tuple[int, int, int] = (48, 96, 192), depth: tuple[int, int, int] = (1, 2, 5)) -> None:
        super().__init__()
        self.shape = {"widths": tuple(widths), "depth": tuple(depth)}
        (a, b, c), (i, j, k) = widths, depth
        self.encoder = nn.Sequential(
            nn.Conv2d(3, a, 6, stride=2, padding=2),
            *_blocks(a, i),
            Norm(a),
            nn.Conv2d(a, b, 2, stride=2),
            *_blocks(b, j),
            Norm(b),
            nn.Conv2d(b, c, 2, stride=2),
            *_blocks(c, k),
            Norm(c),
            nn.Conv2d(c, CHANNELS, 1),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(CHANNELS, c, 1),
            *_blocks(c, k),
            *_up(c, b),
            *_blocks(b, j),
            *_up(b, a),
            *_blocks(a, i),
            *_up(a, 3),
        )
        # Set once after training: every channel gets mean 0 and variance 1 on training pictures.
        self.register_buffer("mean", torch.zeros(CHANNELS, 1, 1))
        self.register_buffer("std", torch.ones(CHANNELS, 1, 1))

    def encode(self, pictures: Tensor) -> Tensor:
        """uint8 pictures [n, 3, 224, 224] -> scaled grids [n, 16, 28, 28], which are predicted and scored."""
        return (self.encoder(to_unit(pictures)) - self.mean) / self.std

    def decode(self, grids: Tensor) -> Tensor:
        return self.decoder(grids * self.std + self.mean) + 0.5

    def forward(self, unit: Tensor) -> Tensor:
        return self.decoder(self.encoder(unit)) + 0.5


def to_unit(pictures: Tensor) -> Tensor:
    return pictures.float() / 255 - 0.5


def eye_loss(eye: Eye, pictures: Tensor, neighbours: Tensor) -> Tensor:
    """Absolute pixel error. Pixels that differ from the neighbouring picture by more than 8 levels count 10 times."""
    moved = (pictures.int() - neighbours.int()).abs().amax(1, keepdim=True) > CHANGED_LEVELS
    weight = 1 + (CHANGED_WEIGHT - 1) * moved.float()
    unit = to_unit(pictures)
    error = (eye(unit).float() - (unit + 0.5)).abs().mean(1, keepdim=True)
    return (weight * error).sum() / weight.sum()


@torch.no_grad()
def set_scale(eye: Eye, batches) -> None:
    """Measure the mean and spread of each channel over training pictures and store them in the eye.

    A channel that hardly varies counts with at least 1 % of the widest spread, so that its noise is not blown up.
    """
    n, s, q = 0, torch.zeros(CHANNELS, dtype=torch.float64), torch.zeros(CHANNELS, dtype=torch.float64)
    for pictures in batches:
        z = eye.encoder(to_unit(pictures)).float().cpu().double().transpose(0, 1).reshape(CHANNELS, -1)
        n, s, q = n + z.shape[1], s + z.sum(1), q + z.square().sum(1)
    mean = s / n
    eye.mean.copy_(mean.reshape(-1, 1, 1))
    std = (q / n - mean**2).clamp_min(0).sqrt()
    eye.std.copy_(std.clamp_min(0.01 * float(std.max())).reshape(-1, 1, 1))


def pooled(pictures: Tensor, k: int = 2) -> Tensor:
    """Pictures averaged over k x k pixels: the plain space in which NRE is also reported."""
    return F.avg_pool2d(pictures.float(), k)
