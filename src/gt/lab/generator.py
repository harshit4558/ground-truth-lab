"""Procedural world generation (deterministic from a seed).

Ranges follow docs/planning/04 §3 (PROP). Contact-parameter ranges are
*provisional* until study E0a calibrates their mapping to effective
restitution and compliance.

Implemented shapes in this version: box, cylinder, sphere. Planned shapes not
yet implemented (multi-geom composites and prisms: triangular prism, L/T
composites; held-out hexagonal prism, wedge, torus-like composite) are listed
in ``PLANNED_SHAPES`` and reported as outstanding in the Phase 0 report.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from gt.lab.builder import FIXTURES, TABLE_HALF_M, WEIGHT_FRACTION
from gt.lab.spec import ContactParams, EnvSpec, ObjectSpec, RelationSpec, WorldSpec

PLANNED_SHAPES = ["triangular_prism", "L_composite", "T_composite", "hex_prism", "wedge", "torus_composite"]

APPEARANCES: dict[str, tuple[float, float, float]] = {
    "wood": (0.70, 0.50, 0.30),
    "metal": (0.62, 0.64, 0.68),
    "rubber": (0.18, 0.18, 0.20),
    "plastic": (0.20, 0.50, 0.85),
    "stone": (0.55, 0.52, 0.47),
    "foam": (0.95, 0.80, 0.35),
}


@dataclass(frozen=True)
class Ranges:
    n_objects: tuple[int, int] = (1, 4)
    size_m: tuple[float, float] = (0.015, 0.04)  # half characteristic length (3-8 cm objects)
    mass_kg: tuple[float, float] = (0.05, 1.5)  # log-uniform
    mu_slide: tuple[float, float] = (0.1, 0.8)
    com_frac: tuple[float, float] = (0.0, 0.4)  # of the feasible half-extent
    # log-uniform; PROVISIONAL: >= 5 x timestep (2 ms). The stability sweep (scripts/p0_stability_sweep.py)
    # found resting contact unstable below 0.01 s at dt = 2 ms for low damping. Final choice: D-133 after E0a.
    timeconst_s: tuple[float, float] = (0.01, 0.05)
    # PROVISIONAL (D-133 pending owner review): damping ratio < 0.5 makes resting objects creep
    # (up to ~6 cm in 3 s) and distorts sliding deceleration (~17% at 0.3) with implicitfast; RK4 and
    # solreffriction only partly help (see reports/p0/findings_log.md F-03..F-05). Consequence:
    # effective restitution is limited to ~0-0.25 instead of the planned 0.05-0.7.
    dampratio: tuple[float, float] = (0.5, 1.0)
    mu_roll_m: tuple[float, float] = (2e-4, 2e-3)  # rolling resistance of round objects, log-uniform; provisional
    table_mu_scale: tuple[float, float] = (0.8, 1.2)
    gravity_scale: tuple[float, float] = (1.0, 1.0)
    p_relation: float = 0.2
    p_stack: float = 0.15
    p_misleading_rule: float = 0.25


TRAIN = Ranges()
OOD = Ranges(
    n_objects=(5, 6),
    mass_kg=(1.5, 3.0),
    mu_slide=(0.8, 1.1),
    com_frac=(0.4, 0.6),
    table_mu_scale=(0.6, 1.4),
    gravity_scale=(0.8, 1.2),
)


def _loguniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def _sample_shape(rng: np.random.Generator, r: Ranges) -> tuple[str, tuple[float, ...], float]:
    """Return (shape, size, half-height)."""
    shape = rng.choice(["box", "cylinder", "sphere"], p=[0.5, 0.3, 0.2])
    s = rng.uniform(*r.size_m)
    if shape == "box":
        size = (s * rng.uniform(0.7, 1.3), s * rng.uniform(0.7, 1.3), s * rng.uniform(0.6, 1.2))
        return "box", tuple(float(x) for x in size), float(size[2])
    if shape == "cylinder":
        size = (s * rng.uniform(0.7, 1.1), s * rng.uniform(0.6, 1.2))
        return "cylinder", tuple(float(x) for x in size), float(size[1])
    return "sphere", (float(s),), float(s)


def _feasible_half_extent(shape: str, size: tuple[float, ...]) -> np.ndarray:
    if shape == "box":
        return np.array(size)
    if shape == "sphere":
        return np.full(3, size[0] / math.sqrt(3))
    return np.array([size[0] / math.sqrt(2), size[0] / math.sqrt(2), size[1]])


def _footprint_radius(shape: str, size: tuple[float, ...]) -> float:
    return float(math.hypot(size[0], size[1])) if shape == "box" else float(size[0])


def _world_rule(rng: np.random.Generator, misleading: bool) -> dict[str, tuple[float, float]]:
    """Appearance class -> (mass multiplier, friction centre). Misleading rules shuffle classes."""
    base = {
        "wood": (0.6, 0.45),
        "metal": (2.2, 0.25),
        "rubber": (1.0, 0.75),
        "plastic": (0.5, 0.35),
        "stone": (2.0, 0.55),
        "foam": (0.2, 0.6),
    }
    if not misleading:
        return base
    keys = list(base)
    perm = rng.permutation(len(keys))
    return {k: base[keys[int(p)]] for k, p in zip(keys, perm, strict=True)}


def sample_world(seed: int, ranges: Ranges = TRAIN, n_objects: int | None = None) -> WorldSpec:
    """Sample a world. Deterministic given ``seed`` and ``ranges``."""
    rng = np.random.default_rng(seed)
    n = n_objects if n_objects is not None else int(rng.integers(ranges.n_objects[0], ranges.n_objects[1] + 1))
    misleading = bool(rng.random() < ranges.p_misleading_rule)
    rule = _world_rule(rng, misleading)
    stack = n >= 2 and bool(rng.random() < ranges.p_stack)

    placed: list[tuple[np.ndarray, float]] = []  # (xy, footprint radius)
    lim = TABLE_HALF_M - 0.06
    fixture_discs = [(np.array(p[:2]), math.hypot(s[0], s[1])) for p, s, _ in FIXTURES.values()]
    objects: list[ObjectSpec] = []
    for i in range(n):
        name = f"obj{i}"
        shape, size, half_h = _sample_shape(rng, ranges)
        fr = _footprint_radius(shape, size)
        appearance = str(rng.choice(list(APPEARANCES)))
        mass_mult, mu_centre = rule[appearance]
        mass = float(np.clip(_loguniform(rng, *ranges.mass_kg) * mass_mult, *ranges.mass_kg))
        mu = float(np.clip(rng.normal(mu_centre, 0.12), *ranges.mu_slide))
        feas = _feasible_half_extent(shape, size) * WEIGHT_FRACTION
        frac = rng.uniform(*ranges.com_frac)
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        if shape == "sphere":
            # A ball's resting pose puts its CoM directly below the centre; any other start
            # rolls (physically correct, but then the world does not start at rest). For a
            # sphere only the eccentricity |c| is a pose-independent property.
            com = np.array([0.0, 0.0, -frac * feas[2] * 0.999])
        else:
            # point on the feasible box boundary along `direction`, scaled by frac in [0, 1)
            boundary = direction / float(np.max(np.abs(direction) / feas))
            com = frac * boundary * 0.999
        contact = ContactParams(
            timeconst_s=_loguniform(rng, *ranges.timeconst_s), dampratio=float(rng.uniform(*ranges.dampratio))
        )
        yaw = float(rng.uniform(-math.pi, math.pi)) if shape != "sphere" else 0.0

        if stack and i == 1 and objects[0].shape in ("box", "cylinder") and shape != "sphere":
            base = objects[0]
            base_top = base.pos_m[2] + (base.size_m[2] if base.shape == "box" else base.size_m[1])
            pos = (base.pos_m[0], base.pos_m[1], base_top + half_h + 1e-4)
        else:
            for _ in range(500):
                xy = rng.uniform(-lim, lim, size=2)
                ok = all(np.linalg.norm(xy - p) > fr + r + 0.01 for p, r in placed)
                ok = ok and all(np.linalg.norm(xy - c) > fr + r + 0.005 for c, r in fixture_discs)
                if ok:
                    break
            else:
                raise RuntimeError(f"seed {seed}: could not place {name}")
            pos = (float(xy[0]), float(xy[1]), half_h + 1e-4)
            placed.append((xy, fr))
        rgb = np.clip(np.array(APPEARANCES[appearance]) + rng.normal(0, 0.03, 3), 0, 1)
        objects.append(
            ObjectSpec(
                name=name,
                shape=shape,  # type: ignore[arg-type]
                size_m=size,
                pos_m=pos,
                yaw_rad=yaw,
                rgba=(float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0),
                appearance=appearance,
                mass_kg=mass,
                com_offset_m=tuple(float(x) for x in com),  # type: ignore[arg-type]
                mu_slide=mu,
                mu_roll=_loguniform(rng, *ranges.mu_roll_m) if shape != "box" else 1e-4,
                contact=contact,
            )
        )

    relations: list[RelationSpec] = []
    if n >= 1 and rng.random() < ranges.p_relation:
        kind = "pinned" if (n == 1 or rng.random() < 0.5) else "attached"
        if kind == "pinned":
            o = objects[int(rng.integers(n))]
            feas = _feasible_half_extent(o.shape, o.size_m)
            half_h = o.size_m[2] if o.shape == "box" else (o.size_m[1] if o.shape == "cylinder" else o.size_m[0])
            anchor = (float(rng.uniform(-1, 1) * feas[0]), float(rng.uniform(-1, 1) * feas[1]), -float(half_h))
            relations.append(RelationSpec("pinned", o.name, anchor_m=anchor))
        elif not stack:
            # attach obj1 to obj0: move obj1 to touch obj0's side (keeps the attachment physical);
            # skip the relation if the new position would overlap anything.
            o0, o1 = objects[0], objects[1]
            r0 = _footprint_radius(o0.shape, o0.size_m)
            r1 = _footprint_radius(o1.shape, o1.size_m)
            ang = rng.uniform(-math.pi, math.pi)
            xy = np.array(o0.pos_m[:2]) + (r0 + r1 + 0.002) * np.array([math.cos(ang), math.sin(ang)])
            others = [(np.array(o.pos_m[:2]), _footprint_radius(o.shape, o.size_m)) for o in objects[2:]]
            free = all(np.linalg.norm(xy - c) > r1 + r + 0.01 for c, r in others + fixture_discs)
            if np.all(np.abs(xy) < lim) and free:
                objects[1] = _replace_pos(o1, (float(xy[0]), float(xy[1]), o1.pos_m[2]))
                relations.append(RelationSpec("attached", o0.name, o1.name))

    env = EnvSpec(
        table_mu_scale=float(rng.uniform(*ranges.table_mu_scale)),
        gravity_scale=float(rng.uniform(*ranges.gravity_scale)),
    )
    arrangement = "stack" if stack else "free"
    if misleading:
        arrangement += "+misleading_rule"
    return WorldSpec(seed=seed, objects=tuple(objects), relations=tuple(relations), env=env, arrangement=arrangement)


def _replace_pos(o: ObjectSpec, pos: tuple[float, float, float]) -> ObjectSpec:
    from dataclasses import replace

    return replace(o, pos_m=pos)
