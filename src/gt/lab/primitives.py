"""Experiment primitives for the floating probe, with a safety envelope.

Each primitive is a generator that, once per physics step, sets the probe's
mocap target and may switch equality constraints (grip on/off). It may read the
simulation (closed loop, e.g. "descend until contact"), so primitives are
executed by :class:`gt.lab.runner.Runner`, which records every applied control
(mocap target per step + equality events) so the run can be replayed exactly
without re-running the primitive logic (R-CONT, docs/planning/19 §2.1).

Agent-facing parameters only: a primitive may use *observable* geometry (object
poses and visible size), never hidden properties.
"""

from __future__ import annotations

import math
from collections.abc import Generator
from dataclasses import dataclass, field

import numpy as np

from gt.lab.builder import PROBE_RADIUS_M, TABLE_HALF_M
from gt.lab.sim import LabSim

# ----------------------------------------------------------- safety envelope
WORKSPACE_MARGIN_M = 0.02
Z_MIN_M, Z_MAX_M = 0.0, 0.30
SAFE_Z_M = 0.16
MAX_SPEED_MPS = 1.2
MAX_FORCE_N = 40.0
MAX_DROP_HEIGHT_M = 0.15
MAX_PRESS_FORCE_N = 25.0
TRAVEL_SPEED_MPS = 0.4


class SafetyViolation(ValueError):
    pass


@dataclass
class Event:
    """A discrete control event (equality constraint switch) at a physics step."""

    step: int
    eq_name: str
    active: bool


@dataclass
class PrimitiveResult:
    name: str
    params: dict
    start_step: int
    end_step: int
    aborted: bool = False
    abort_reason: str = ""
    notes: dict = field(default_factory=dict)


Ctrl = Generator[None, None, None]


def _check_point(p: np.ndarray) -> None:
    lim = TABLE_HALF_M - WORKSPACE_MARGIN_M
    if abs(p[0]) > lim or abs(p[1]) > lim or not (Z_MIN_M <= p[2] <= Z_MAX_M):
        raise SafetyViolation(f"probe target {np.round(p, 3)} outside workspace")


def _check_speed(v: float) -> None:
    if not (0 < v <= MAX_SPEED_MPS):
        raise SafetyViolation(f"speed {v} m/s outside (0, {MAX_SPEED_MPS}]")


def move_to(sim: LabSim, target: np.ndarray, speed: float) -> Ctrl:
    """Move the mocap target in a straight line at constant speed."""
    _check_point(target)
    _check_speed(speed)
    start = sim.probe_target()
    dist = float(np.linalg.norm(target - start))
    n = max(1, int(math.ceil(dist / (speed * sim.dt))))
    for k in range(1, n + 1):
        sim.set_probe_target(start + (target - start) * (k / n))
        yield


def wait(sim: LabSim, seconds: float) -> Ctrl:
    for _ in range(max(1, int(round(seconds / sim.dt)))):
        yield


def _obj_xy_extent(sim: LabSim, name: str) -> float:
    """Observable planar radius: the object's footprint circle on the table.

    Uses the geom's world-frame axis-aligned half-extents in x and y (from
    observable geometry and pose), not the 3-D bounding sphere.
    """
    g = sim.obj_geom[name]
    mat = sim.data.geom_xmat[g].reshape(3, 3)
    size = sim.model.geom_size[g]
    gtype = sim.model.geom_type[g]
    if gtype == 6:  # box: exact footprint corner radius
        local = np.array([size[0], size[1], size[2]])
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * local
        world = corners @ mat.T
        return float(np.max(np.hypot(world[:, 0], world[:, 1])))
    if gtype == 2:  # sphere
        return float(size[0])
    # cylinder / capsule: radius plus the horizontal projection of the axis
    axis = mat[:, 2]
    half_len = size[1] + (size[0] if gtype == 3 else 0.0)
    return float(size[0] + half_len * np.hypot(axis[0], axis[1]))


def _obj_top_z(sim: LabSim, name: str) -> float:
    g = sim.obj_geom[name]
    pos = sim.data.geom_xpos[g]
    # top of the axis-aligned bounding box of the geom in world frame
    mat = sim.data.geom_xmat[g].reshape(3, 3)
    size = sim.model.geom_size[g]
    gtype = sim.model.geom_type[g]
    if gtype == 6:  # box
        half = np.abs(mat) @ size
        return float(pos[2] + half[2])
    if gtype == 2:  # sphere
        return float(pos[2] + size[0])
    # cylinder/capsule: axis is local z
    axis_z = abs(mat[2, 2])
    extra = size[0] if gtype == 3 else 0.0  # capsule cap
    return float(pos[2] + axis_z * (size[1] + extra) + math.sqrt(max(0.0, 1 - axis_z**2)) * size[0])


def _approach(sim: LabSim, xy: np.ndarray, z: float) -> Ctrl:
    """Travel at safe height, then descend; the descent is *guarded*.

    If the probe touches any object while descending (e.g. something stacked on
    the target), the primitive fails with a clear reason instead of pressing on.
    """
    p = sim.probe_target()
    yield from move_to(sim, np.array([p[0], p[1], SAFE_Z_M]), TRAVEL_SPEED_MPS)
    yield from move_to(sim, np.array([xy[0], xy[1], SAFE_Z_M]), TRAVEL_SPEED_MPS)
    for _ in move_to(sim, np.array([xy[0], xy[1], z]), TRAVEL_SPEED_MPS / 2):
        touching = sim.probe_touching()
        if touching:
            raise SafetyViolation(f"approach obstructed: touching {', '.join(sorted(touching))}")
        yield


def _retract(sim: LabSim) -> Ctrl:
    p = sim.probe_target()
    yield from move_to(sim, np.array([p[0], p[1], SAFE_Z_M]), TRAVEL_SPEED_MPS)


# ---------------------------------------------------------------- primitives
def push(
    sim: LabSim,
    obj: str,
    direction_rad: float,
    offset_m: float = 0.0,
    distance_m: float = 0.05,
    speed_mps: float = 0.05,
    height_m: float | None = None,
) -> Ctrl:
    """Push ``obj`` along world direction ``direction_rad``.

    The probe starts outside the object on the line through its centre shifted
    laterally by ``offset_m`` and travels until it has moved ``distance_m``
    beyond first possible contact.
    """
    if not (0.0 < distance_m <= 0.15):
        raise SafetyViolation("push distance must be in (0, 0.15] m")
    pos, _ = sim.object_pose(obj)
    u = np.array([math.cos(direction_rad), math.sin(direction_rad), 0.0])
    perp = np.array([-u[1], u[0], 0.0])
    r = _obj_xy_extent(sim, obj) + PROBE_RADIUS_M + 0.01
    z = height_m if height_m is not None else max(PROBE_RADIUS_M + 0.002, 0.5 * _obj_top_z(sim, obj))
    start = pos + perp * offset_m - u * r
    start[2] = z
    yield from _approach(sim, start[:2], z)
    # travel to the bounding circle (first *possible* contact), then distance_m further
    end = start + u * (r - _obj_xy_extent(sim, obj) - PROBE_RADIUS_M + distance_m)
    end[2] = z
    yield from move_to(sim, end, speed_mps)
    yield from move_to(sim, end - u * 0.015, TRAVEL_SPEED_MPS / 2)
    yield from _retract(sim)


def strike(
    sim: LabSim,
    obj: str,
    direction_rad: float,
    speed_mps: float = 0.5,
    stroke_m: float = 0.02,
    coast_s: float = 1.5,
) -> Ctrl:
    """Hit ``obj`` with a short fast stroke, withdraw, and watch it coast."""
    pos, _ = sim.object_pose(obj)
    u = np.array([math.cos(direction_rad), math.sin(direction_rad), 0.0])
    ext = _obj_xy_extent(sim, obj)
    r = ext + PROBE_RADIUS_M + 0.04  # run-up distance so the probe reaches speed
    z = max(PROBE_RADIUS_M + 0.002, 0.5 * _obj_top_z(sim, obj))
    start = pos - u * r
    start[2] = z
    yield from _approach(sim, start[:2], z)
    end = start + u * (r - ext - PROBE_RADIUS_M + stroke_m)
    yield from move_to(sim, end, speed_mps)
    yield from move_to(sim, end - u * 0.03, speed_mps)
    yield from wait(sim, coast_s)
    yield from _retract(sim)


def _descend_until_contact(sim: LabSim, obj: str, primitive: str) -> Ctrl:
    """Lower the probe slowly until it touches something; fail clearly if it isn't ``obj``.

    Stops at the first contact with *any* object or a rising wrist force, so a
    probe aimed at an object that has something stacked on it doesn't press on
    the obstruction until the force limit trips.
    """
    p = sim.probe_target()
    for _ in range(int(0.06 / (0.03 * sim.dt))):
        touching = sim.probe_touching()
        if touching or sim.probe_force()[2] > 2.0:
            break
        p = p - np.array([0, 0, 0.03 * sim.dt])
        _check_point(p)
        sim.set_probe_target(p)
        yield
    touching = sim.probe_touching()
    if obj not in touching:
        other = ", ".join(sorted(touching)) or "nothing"
        raise SafetyViolation(f"{primitive}: no contact with {obj} (touching {other}; obstructed?)")


def lift(sim: LabSim, obj: str, height_m: float = 0.05, hold_s: float = 0.8, events: list | None = None) -> Ctrl:
    """Descend onto the object's top centre, grip (suction), lift, hold, place back."""
    if not (0.0 < height_m <= 0.12):
        raise SafetyViolation("lift height must be in (0, 0.12] m")
    pos, _ = sim.object_pose(obj)
    top = _obj_top_z(sim, obj)
    yield from _approach(sim, pos[:2], top + PROBE_RADIUS_M + 0.02)
    # descend slowly until touching
    yield from _descend_until_contact(sim, obj, "lift")
    sim.set_weld_here(f"grip_{obj}", True)
    if events is not None:
        events.append(Event(sim.step_count, f"grip_{obj}", True))
    up = sim.probe_target() + np.array([0, 0, height_m])
    yield from move_to(sim, up, 0.05)
    yield from wait(sim, hold_s)
    yield from move_to(sim, up - np.array([0, 0, height_m - 0.002]), 0.05)
    yield from wait(sim, 0.2)
    sim.set_weld_here(f"grip_{obj}", False)
    if events is not None:
        events.append(Event(sim.step_count, f"grip_{obj}", False))
    yield from _retract(sim)


def drop(sim: LabSim, obj: str, height_m: float = 0.08, events: list | None = None) -> Ctrl:
    """Grip, raise to ``height_m`` above the table, release, and watch the fall."""
    if not (0.0 < height_m <= MAX_DROP_HEIGHT_M):
        raise SafetyViolation(f"drop height must be in (0, {MAX_DROP_HEIGHT_M}] m")
    pos, _ = sim.object_pose(obj)
    top = _obj_top_z(sim, obj)
    yield from _approach(sim, pos[:2], top + PROBE_RADIUS_M + 0.02)
    yield from _descend_until_contact(sim, obj, "drop")
    sim.set_weld_here(f"grip_{obj}", True)
    if events is not None:
        events.append(Event(sim.step_count, f"grip_{obj}", True))
    yield from move_to(sim, sim.probe_target() + np.array([0, 0, height_m]), 0.08)
    yield from wait(sim, 0.4)
    sim.set_weld_here(f"grip_{obj}", False)
    if events is not None:
        events.append(Event(sim.step_count, f"grip_{obj}", False))
    yield from move_to(sim, sim.probe_target() + np.array([0, 0, 0.05]), 0.8)
    yield from wait(sim, 1.2)
    yield from _retract(sim)


def press(sim: LabSim, obj: str, max_force_n: float = 10.0, hold_s: float = 0.5) -> Ctrl:
    """Press down on the object's top centre until ``max_force_n``, hold, release."""
    if not (0.0 < max_force_n <= MAX_PRESS_FORCE_N):
        raise SafetyViolation(f"press force must be in (0, {MAX_PRESS_FORCE_N}] N")
    pos, _ = sim.object_pose(obj)
    top = _obj_top_z(sim, obj)
    yield from _approach(sim, pos[:2], top + PROBE_RADIUS_M + 0.01)
    p = sim.probe_target()
    rate = 0.01  # m/s descent of the target
    for _ in range(int(0.05 / (rate * sim.dt))):
        if sim.probe_force()[2] >= max_force_n:
            break
        p = p - np.array([0, 0, rate * sim.dt])
        sim.set_probe_target(p)
        yield
    yield from wait(sim, hold_s)
    yield from _retract(sim)


def nudge_pair(sim: LabSim, obj_a: str, obj_b: str, distance_m: float = 0.04) -> Ctrl:
    """Push ``obj_a`` towards ``obj_b``."""
    pa, _ = sim.object_pose(obj_a)
    pb, _ = sim.object_pose(obj_b)
    d = pb - pa
    yield from push(sim, obj_a, math.atan2(d[1], d[0]), distance_m=distance_m, speed_mps=0.05)


def observe(sim: LabSim, seconds: float = 0.5) -> Ctrl:
    yield from wait(sim, seconds)


PRIMITIVES = {
    "push": push,
    "strike": strike,
    "lift": lift,
    "drop": drop,
    "press": press,
    "nudge_pair": nudge_pair,
    "observe": observe,
}
EVENT_PRIMITIVES = {"lift", "drop"}
