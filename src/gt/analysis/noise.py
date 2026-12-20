"""Sensor-noise and initial-condition model for Phase 0 studies (docs/planning/18 §3.1).

MuJoCo is deterministic, so without injected noise every property looks
identifiable. This module defines the *stated* noise model under which all
identifiability results are reported. Values are PROPOSED design choices
(see ``reports/p0/noise_model.md``), not taken from a specific sensor datasheet;
they must be checked against real data (Track R1/R2) before being treated as
realistic.

Observation channels and rates
------------------------------
* **Object pose** at ``POSE_HZ`` (10 Hz): position with i.i.d. Gaussian noise
  (σ_pos per axis), orientation perturbed by a random rotation whose rotation
  vector has i.i.d. Gaussian components (σ_rot per axis).
* **Wrist force** at ``FORCE_HZ`` (100 Hz): i.i.d. Gaussian white noise (σ_F per
  axis) plus an episode-constant bias (σ_bias per axis) plus a linear drift whose
  rate is drawn once per episode (σ_drift per axis, N/s).
* **Initial conditions** (level-independent): each object (or rigidly/hinge-linked
  group, moved together so constraints stay consistent) is shifted by
  U(±1 mm) in x and y and rotated by U(±1°) about z.

Noise is applied to recorded observations only; the simulation itself stays
noise-free (and exactly replayable), so the same rollout can be observed at all
three levels.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np

from gt.lab.spec import WorldSpec

POSE_HZ = 10.0
FORCE_HZ = 100.0
JITTER_POS_M = 0.001
JITTER_YAW_RAD = math.radians(1.0)


@dataclass(frozen=True)
class NoiseLevel:
    name: str
    pos_m: float
    rot_rad: float
    force_n: float
    force_bias_n: float
    force_drift_nps: float


LEVELS: dict[str, NoiseLevel] = {
    "optimistic": NoiseLevel("optimistic", 0.001, math.radians(1.0), 0.05, 0.02, 0.005),
    "expected": NoiseLevel("expected", 0.003, math.radians(3.0), 0.2, 0.1, 0.02),
    "pessimistic": NoiseLevel("pessimistic", 0.010, math.radians(10.0), 1.0, 0.5, 0.1),
}


def _quat_mul(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Hamilton product, (w, x, y, z) convention, broadcasting over leading axes."""
    w1, x1, y1, z1 = np.moveaxis(q, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(r, -1, 0)
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def rotvec_to_quat(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    ang = np.linalg.norm(v, axis=-1, keepdims=True)
    half = 0.5 * ang
    # sin(a/2)/a with a safe small-angle limit (1/2)
    k = np.where(ang > 1e-12, np.sin(half) / np.where(ang > 1e-12, ang, 1.0), 0.5)
    return np.concatenate([np.cos(half), k * v], axis=-1)


class EpisodeNoise:
    """Noise realisation for one episode: bias and drift are drawn once."""

    def __init__(self, level: NoiseLevel, rng: np.random.Generator):
        self.level = level
        self.rng = rng
        self.force_bias = rng.normal(0.0, level.force_bias_n, 3)
        self.force_drift = rng.normal(0.0, level.force_drift_nps, 3)

    def pose(self, pos: np.ndarray, quat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Noisy position(s) and orientation(s); inputs (..., 3) and (..., 4)."""
        pos = np.asarray(pos, dtype=float)
        quat = np.asarray(quat, dtype=float)
        npos = pos + self.rng.normal(0.0, self.level.pos_m, pos.shape)
        dq = rotvec_to_quat(self.rng.normal(0.0, self.level.rot_rad, quat.shape[:-1] + (3,)))
        nq = _quat_mul(quat, dq)  # perturbation in the body frame
        nq /= np.linalg.norm(nq, axis=-1, keepdims=True)
        nq *= np.where(nq[..., :1] < 0, -1.0, 1.0)  # canonical sign (w >= 0)
        return npos, nq

    def force(self, t_s: np.ndarray, f: np.ndarray) -> np.ndarray:
        """Noisy force trace; ``t_s`` (N,) seconds since episode start, ``f`` (N, 3)."""
        t_s = np.asarray(t_s, dtype=float)[:, None]
        f = np.asarray(f, dtype=float)
        return f + self.force_bias + self.force_drift * t_s + self.rng.normal(0.0, self.level.force_n, f.shape)


class NoiseModel:
    def __init__(self, level: str | NoiseLevel, seed: int):
        self.level = LEVELS[level] if isinstance(level, str) else level
        self.rng = np.random.default_rng(seed)

    def episode(self) -> EpisodeNoise:
        return EpisodeNoise(self.level, self.rng)


def resample(t_s: np.ndarray, x: np.ndarray, hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Sample a (time, value) trace at a fixed rate by taking the latest sample at or before each tick."""
    t_s = np.asarray(t_s, dtype=float)
    ticks = np.arange(t_s[0], t_s[-1] + 1e-9, 1.0 / hz)
    idx = np.clip(np.searchsorted(t_s, ticks + 1e-9, side="right") - 1, 0, len(t_s) - 1)
    return ticks, np.asarray(x)[idx]


# ------------------------------------------------------------------ timing offsets (E0b-T, PROPOSED, not default)
# Episode-constant delays of a sensor stream relative to the agent's own command clock, drawn U(0, max) once per
# episode and unknown to the agent. Ranges are PROPOSED design values (ESTIMATE), not datasheet figures. They are
# used only by the timing-sensitivity check (reports/p0/timing_check.md); the default noise model has no delays.
TIMING: dict[str, dict[str, float]] = {
    "T1": {"force_s": 0.010, "pose_s": 0.100},  # "expected" timing: wrist force ≤ 10 ms, vision ≤ 100 ms
    "T2": {"force_s": 0.030, "pose_s": 0.250},  # stress: wrist force ≤ 30 ms, vision ≤ 250 ms
}


def delay_series(t_s: np.ndarray, x: np.ndarray, delay_s: float) -> np.ndarray:
    """A stream delayed by ``delay_s``: the value reported at time t is the true value at t − delay_s.

    Linear interpolation between samples; before the first sample the first value is held (the scene is at rest
    before every interaction). ``x`` is (N, ...) sampled at times ``t_s`` (N,).
    """
    t_s = np.asarray(t_s, dtype=float)
    x = np.asarray(x, dtype=float)
    if delay_s == 0.0:
        return x.copy()
    flat = x.reshape(len(t_s), -1)
    tq = t_s - delay_s
    out = np.stack([np.interp(tq, t_s, flat[:, k]) for k in range(flat.shape[1])], axis=1)
    return out.reshape(x.shape)


def delay_quat(t_s: np.ndarray, q: np.ndarray, delay_s: float) -> np.ndarray:
    """Delayed unit quaternions (w, x, y, z), shape (N, ..., 4): sign-continuous linear blend, renormalised."""
    q = np.asarray(q, dtype=float).copy()
    if delay_s == 0.0:
        return q
    for k in range(1, len(q)):  # make each sample's sign continuous with the previous one (q and −q are equal)
        flip = np.sum(q[k] * q[k - 1], axis=-1, keepdims=True) < 0
        q[k] = np.where(flip, -q[k], q[k])
    out = delay_series(t_s, q, delay_s)
    out /= np.linalg.norm(out, axis=-1, keepdims=True)
    return out * np.where(out[..., :1] < 0, -1.0, 1.0)


def _linked_groups(world: WorldSpec) -> list[list[str]]:
    parent = {o.name: o.name for o in world.objects}

    def find(n: str) -> str:
        while parent[n] != n:
            n = parent[n]
        return n

    for r in world.relations:
        if r.b is not None:
            parent[find(r.a)] = find(r.b)
    groups: dict[str, list[str]] = {}
    for o in world.objects:
        groups.setdefault(find(o.name), []).append(o.name)
    return list(groups.values())


def jitter_world(world: WorldSpec, rng: np.random.Generator) -> WorldSpec:
    """Initial-condition jitter: ±1 mm in x/y and ±1° yaw per object or linked group.

    Linked objects (attached / hinged) are shifted together and rotated about the
    group centroid, so relation constraints stay satisfied at t = 0.
    """
    by_name = {o.name: o for o in world.objects}
    new = {}
    for group in _linked_groups(world):
        dx, dy = rng.uniform(-JITTER_POS_M, JITTER_POS_M, 2)
        dyaw = rng.uniform(-JITTER_YAW_RAD, JITTER_YAW_RAD)
        cx = float(np.mean([by_name[n].pos_m[0] for n in group]))
        cy = float(np.mean([by_name[n].pos_m[1] for n in group]))
        c, s = math.cos(dyaw), math.sin(dyaw)
        for n in group:
            o = by_name[n]
            rx, ry = o.pos_m[0] - cx, o.pos_m[1] - cy
            pos = (cx + c * rx - s * ry + dx, cy + s * rx + c * ry + dy, o.pos_m[2])
            new[n] = dataclasses.replace(o, pos_m=pos, yaw_rad=o.yaw_rad + dyaw)
    return dataclasses.replace(world, objects=tuple(new[o.name] for o in world.objects))
