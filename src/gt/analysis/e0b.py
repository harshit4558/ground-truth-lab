"""E0b identifiability matrix: priors, scenes, rollouts, observation summaries and verdicts.

Pre-registered in ``reports/p0/identifiability_matrix.md`` §1 (docs/planning/18 §3, D-136, D-139).

Pipeline for one sample:

1. Draw hidden properties θ from the E0b prior (:func:`variables`, :func:`sample_theta`) and the
   nuisances (size, yaw, placement, initial-condition jitter), build a :class:`WorldSpec`.
2. Run one primitive on a fresh simulator and record a noise-free :class:`Trace`
   (object poses and probe position at 100 Hz, wrist force at 100 Hz, the exact command stream, events).
3. Observe the trace at a noise level (:func:`observe`, ``gt.analysis.noise``): object poses at 10 Hz
   with pose noise, wrist force at 100 Hz with white noise + bias + drift. The probe's own
   position and the command stream are known exactly (noise model, "not modelled").
4. Reduce the observation to a fixed summary: the hand-crafted primary summary
   (:func:`features`) or the generic trajectory summary used for the sensitivity check
   (:func:`raw_trajectory`, compressed by PCA at analysis time).

Coordinates: every positive scale property is estimated in log coordinates, so products such as
μ·m·g become linear combinations and the joint-only rule (a linear best combination) can detect them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.spatial.transform import Rotation

from gt.analysis.noise import LEVELS, EpisodeNoise, jitter_world
from gt.lab.builder import WEIGHT_FRACTION
from gt.lab.runner import Runner
from gt.lab.spec import ContactParams, EnvSpec, ObjectSpec, RelationSpec, WorldSpec

SHAPES = ("box", "cylinder", "sphere")
PRIMS = ("push", "strike", "lift", "drop", "press")
REL_PRIMS = ("push", "strike", "lift", "press", "nudge_pair")
SENSORS = ("V", "F")  # vision only; vision + wrist force + probe pose

PRIM_PARAMS: dict[str, dict] = {
    "push": dict(distance_m=0.05, speed_mps=0.05),
    "strike": dict(speed_mps=0.5, stroke_m=0.02, coast_s=1.5),
    "lift": dict(height_m=0.05, hold_s=0.8),
    "drop": dict(height_m=0.08),
    "press": dict(max_force_n=10.0, hold_s=0.5),
    "nudge_pair": dict(distance_m=0.04),
}
NUDGE_SPEED = 0.05  # gt.lab.primitives.nudge_pair pushes at 0.05 m/s
FRAME_HZ = 100.0  # internal recording rate of poses and force
POSE_DECIM = 10  # 100 Hz -> 10 Hz vision frames
BASELINE_S = 0.3  # force baseline window at the start of every interaction (probe free)

# Sentinels (in-situ known-answer checks, §1.5 of the pre-registration)
SENTINEL_SIGMA = 0.3
SENTINEL_C_TRUE = 1.0 - SENTINEL_SIGMA**2 / (1.0 + SENTINEL_SIGMA**2)  # 0.9174 for a N(0,1) prior


# --------------------------------------------------------------------- variables / priors
@dataclass(frozen=True)
class Var:
    """One estimated coordinate. ``kind='uniform'``: uniform on [lo, hi]; ``'normal'``: N(0, 1)."""

    name: str
    lo: float
    hi: float
    theory: str | None  # column of the theory table (docs/planning/18 §2) or None
    kind: str = "uniform"

    @property
    def prior_var(self) -> float:
        return 1.0 if self.kind == "normal" else (self.hi - self.lo) ** 2 / 12.0

    @property
    def prior_entropy(self) -> float:
        return 0.5 * math.log(2 * math.pi * math.e) if self.kind == "normal" else math.log(self.hi - self.lo)

    def sample(self, rng: np.random.Generator) -> float:
        return float(rng.normal()) if self.kind == "normal" else float(rng.uniform(self.lo, self.hi))


L = math.log
VAR_DEFS = {
    "log_m": Var("log_m", L(0.05), L(1.5), "m"),
    "log_mu_s": Var("log_mu_s", L(0.1), L(0.8), "mu_s"),
    "log_mu_r": Var("log_mu_r", L(2e-4), L(2e-3), "mu_r"),
    "zeta": Var("zeta", 0.6, 1.0, "e"),  # contact damping ratio -> effective restitution (E0a calibrates)
    "log_tau": Var("log_tau", L(0.01), L(0.05), "k"),  # contact time constant -> compliance
    "c_x": Var("c_x", -0.4, 0.4, "c"),  # CoM offset, fraction of the feasible half-extent (body frame)
    "c_y": Var("c_y", -0.4, 0.4, "c"),
    "c_z": Var("c_z", -0.4, 0.4, None),  # supplementary (theory column c is about horizontal offset)
    "c_ecc": Var("c_ecc", 0.0, 0.4, "c"),  # sphere: eccentricity only (F-08)
    "log_mu_T": Var("log_mu_T", L(0.8), L(1.2), "mu_T"),
    "log_g": Var("log_g", L(0.8), L(1.2), "g"),
    "s_pos": Var("s_pos", 0.0, 0.0, None, "normal"),
    "s_null": Var("s_null", 0.0, 0.0, None, "normal"),
}
SENTINELS = ("s_pos", "s_null")


def variables(shape: str, cond: str) -> list[Var]:
    """Estimated coordinates for a shape class and condition ('K': g known = 1; 'G': g varies)."""
    names = ["log_m", "log_mu_s"]
    if shape != "box":
        names.append("log_mu_r")
    names += ["zeta", "log_tau"]
    names += ["c_ecc"] if shape == "sphere" else ["c_x", "c_y", "c_z"]
    names.append("log_mu_T")
    if cond == "G":
        names.append("log_g")
    return [VAR_DEFS[n] for n in names]


def sample_theta(shape: str, cond: str, rng: np.random.Generator) -> dict[str, float]:
    return {v.name: v.sample(rng) for v in variables(shape, cond)}


# --------------------------------------------------------------------- scenes
def _size(shape: str, rng: np.random.Generator) -> tuple[tuple[float, ...], float]:
    """Nuisance size (same rule as gt.lab.generator for a given shape). Returns (size, half-height)."""
    s = rng.uniform(0.015, 0.04)
    if shape == "box":
        size = (s * rng.uniform(0.7, 1.3), s * rng.uniform(0.7, 1.3), s * rng.uniform(0.6, 1.2))
        return size, size[2]
    if shape == "cylinder":
        size = (s * rng.uniform(0.7, 1.1), s * rng.uniform(0.6, 1.2))
        return size, size[1]
    return (s,), s


def _feasible(shape: str, size: tuple[float, ...]) -> np.ndarray:
    if shape == "box":
        return np.array(size)
    if shape == "sphere":
        return np.full(3, size[0] / math.sqrt(3))
    return np.array([size[0] / math.sqrt(2), size[0] / math.sqrt(2), size[1]])


def footprint_radius(shape: str, size: tuple[float, ...]) -> float:
    return float(math.hypot(size[0], size[1])) if shape == "box" else float(size[0])


def make_object(name: str, shape: str, theta: dict[str, float], xy, rng: np.random.Generator) -> ObjectSpec:
    size, half_h = _size(shape, rng)
    feas = _feasible(shape, size) * WEIGHT_FRACTION
    if shape == "sphere":
        com = (0.0, 0.0, -theta["c_ecc"] * feas[2] * 0.999)
    else:
        com = tuple(float(theta[k] * feas[i] * 0.999) for i, k in enumerate(("c_x", "c_y", "c_z")))
    yaw = float(rng.uniform(-math.pi, math.pi)) if shape != "sphere" else 0.0
    return ObjectSpec(
        name=name,
        shape=shape,  # type: ignore[arg-type]
        size_m=tuple(float(x) for x in size),
        pos_m=(float(xy[0]), float(xy[1]), float(half_h) + 1e-4),
        yaw_rad=yaw,
        mass_kg=math.exp(theta["log_m"]),
        com_offset_m=com,  # type: ignore[arg-type]
        mu_slide=math.exp(theta["log_mu_s"]),
        mu_roll=math.exp(theta["log_mu_r"]) if shape != "box" else 1e-4,
        contact=ContactParams(timeconst_s=math.exp(theta["log_tau"]), dampratio=theta["zeta"]),
    )


def single_object_world(shape: str, theta: dict[str, float], rng: np.random.Generator, seed: int) -> WorldSpec:
    """E0b-A scene: one object near the table centre; nuisances drawn from ``rng``; jittered."""
    xy = rng.uniform(-0.03, 0.03, 2)
    o = make_object("obj0", shape, theta, xy, rng)
    env = EnvSpec(table_mu_scale=math.exp(theta["log_mu_T"]), gravity_scale=math.exp(theta.get("log_g", 0.0)))
    return jitter_world(WorldSpec(seed=seed, objects=(o,), env=env, arrangement="e0b"), rng)


def relation_world(rng: np.random.Generator, seed: int) -> tuple[WorldSpec, dict[str, int], float]:
    """E0b-R scene: target obj0 (box or cylinder) with a box neighbour obj1 2 mm beyond their footprints.

    Hidden: z_att (obj0 welded to obj1) and z_pin (obj0 pinned to the world at a random point of its
    bottom face), independent Bernoulli(0.5). All object properties are nuisances from the E0b prior.
    Returns (world, labels, angle from obj0 to obj1).
    """
    shape0 = "box" if rng.random() < 0.5 else "cylinder"
    th0 = sample_theta(shape0, "K", rng)
    th1 = sample_theta("box", "K", rng)
    th1["log_mu_T"] = th0["log_mu_T"]
    o0 = make_object("obj0", shape0, th0, rng.uniform(-0.03, 0.03, 2), rng)
    o1 = make_object("obj1", "box", th1, (0.0, 0.0), rng)
    ang = float(rng.uniform(-math.pi, math.pi))
    d = footprint_radius(o0.shape, o0.size_m) + footprint_radius(o1.shape, o1.size_m) + 0.002
    o1 = replace(o1, pos_m=(o0.pos_m[0] + d * math.cos(ang), o0.pos_m[1] + d * math.sin(ang), o1.pos_m[2]))
    z = {"z_att": int(rng.random() < 0.5), "z_pin": int(rng.random() < 0.5)}
    rels = []
    if z["z_att"]:
        rels.append(RelationSpec("attached", "obj0", "obj1"))
    if z["z_pin"]:
        feas = _feasible(o0.shape, o0.size_m)
        half_h = o0.size_m[2] if o0.shape == "box" else o0.size_m[1]
        anchor = (float(rng.uniform(-1, 1) * feas[0]), float(rng.uniform(-1, 1) * feas[1]), -float(half_h))
        rels.append(RelationSpec("pinned", "obj0", anchor_m=anchor))
    env = EnvSpec(table_mu_scale=math.exp(th0["log_mu_T"]))
    w = WorldSpec(seed=seed, objects=(o0, o1), relations=tuple(rels), env=env, arrangement="e0b-rel")
    return jitter_world(w, rng), z, ang


def context(world: WorldSpec, objs=("obj0",)) -> list[float]:
    """Observable geometry: sizes (and, for the relation scene, the target's shape)."""
    out: list[float] = []
    for n in objs:
        o = world.object(n)
        out += list(o.size_m)
        if len(objs) > 1 and n == "obj0":
            out.append(1.0 if o.shape == "box" else 0.0)
            if o.shape != "box":
                out.append(0.0)  # pad cylinders to the box's 3 sizes so all rows have equal length
    return out


# --------------------------------------------------------------------- rollouts
@dataclass
class Trace:
    """Noise-free record of one interaction (times in seconds since its start)."""

    dt: float
    t: np.ndarray  # (n,) 100 Hz frame times
    pos: np.ndarray  # (n, n_obj, 3) body-frame origin positions
    quat: np.ndarray  # (n, n_obj, 4) (w, x, y, z)
    probe: np.ndarray  # (n, 3) probe tip position
    force: np.ndarray  # (n, 3) wrist force
    cmd: np.ndarray  # (n_steps + 1, 3) probe target, row 0 = before the first step
    events: list = field(default_factory=list)  # (t, eq_name, active)
    aborted: bool = False
    reason: str = ""


def rollout(world: WorldSpec, primitive: str, params: dict, objs=("obj0",)) -> Trace:
    runner = Runner(world)
    sim = runner.sim
    decim = max(1, int(round(1.0 / (FRAME_HZ * sim.dt))))
    s0 = sim.step_count
    rec_t, rec_p, rec_q, rec_pr, rec_f = [], [], [], [], []
    bodies = [sim.obj_body[n] for n in objs]

    acc: list[np.ndarray] = []  # physics-rate force since the last 100 Hz sample

    def record():
        d = sim.data
        rec_t.append((sim.step_count - s0) * sim.dt)
        rec_p.append(d.xpos[bodies].copy())
        rec_q.append(d.xquat[bodies].copy())
        rec_pr.append(sim.probe_pos())
        # Each 100 Hz force sample is the mean over its 10 ms window (box-car anti-aliasing filter, as a
        # real F/T sensor would low-pass before sampling). It preserves impulse; point samples alias short
        # contact spikes (a strike's 10-20 ms peak) and were found to lose most of the impulse.
        rec_f.append(np.mean(acc, axis=0) if acc else sim.probe_force())
        acc.clear()

    orig_step = sim.step

    def step(n: int = 1) -> None:
        for _ in range(n):
            orig_step(1)
            acc.append(sim.probe_force())
            if (sim.step_count - s0) % decim == 0:
                record()

    record()
    cmd0 = sim.probe_target()
    sim.step = step  # type: ignore[method-assign]
    it = runner.act(primitive, **params)
    sim.step = orig_step  # type: ignore[method-assign]
    cmd = np.vstack([cmd0[None], np.asarray(it.ctrl_mocap)]) if it.ctrl_mocap else cmd0[None]
    events = [((e.step - s0) * sim.dt, e.eq_name, e.active) for e in it.events]
    return Trace(sim.dt, np.array(rec_t), np.array(rec_p), np.array(rec_q), np.array(rec_pr), np.array(rec_f),
                 cmd, events, it.aborted, it.abort_reason)  # fmt: skip


# --------------------------------------------------------------------- phases (from known commands/events)
def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Maximal runs of True as (first, last) indices."""
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def phases(tr: Trace, primitive: str, params: dict) -> dict[str, float]:
    """Phase times derived only from the agent's own commands and events (never from hidden state).

    Step k's command takes effect over step k, which ends at time (k + 1)·dt.
    """
    v = np.linalg.norm(np.diff(tr.cmd, axis=0), axis=1) / tr.dt  # speed during step k
    dt = tr.dt
    out: dict[str, float] = {"end": float(tr.t[-1])}

    def speed_runs(speed, tol=0.02):
        return [r for r in _runs(np.abs(v - speed) < tol * speed) if r[1] - r[0] >= 2]

    ev_on = [t for t, n, a in tr.events if n.startswith("grip_") and a]
    ev_off = [t for t, n, a in tr.events if n.startswith("grip_") and not a]
    if primitive in ("push", "nudge_pair"):
        sp = params.get("speed_mps", NUDGE_SPEED)
        rs = speed_runs(sp)
        if rs:
            a, b = max(rs, key=lambda r: r[1] - r[0])
            out["a0"], out["a1"] = a * dt, (b + 1) * dt
    elif primitive == "strike":
        # the forward stroke and the withdrawal run back-to-back at the same speed: split by direction
        phi = params["direction_rad"]
        along = np.diff(tr.cmd, axis=0)[:, :2] @ np.array([math.cos(phi), math.sin(phi)]) / tr.dt
        sp = params["speed_mps"]
        fwd = [r for r in _runs(np.abs(along - sp) < 0.02 * sp) if r[1] - r[0] >= 2]
        back = [r for r in _runs(np.abs(along + sp) < 0.02 * sp) if r[1] - r[0] >= 2]
        if fwd and back:
            out["a0"], out["a1"] = fwd[0][0] * dt, (fwd[0][1] + 1) * dt
            out["b1"] = (back[0][1] + 1) * dt
    elif primitive in ("lift", "drop"):
        if ev_on:
            out["on"] = ev_on[0]
            sp = 0.05 if primitive == "lift" else 0.08
            rs = [r for r in speed_runs(sp) if r[0] * dt >= ev_on[0] - 1e-9]
            if rs:
                out["up0"], out["up1"] = rs[0][0] * dt, (rs[0][1] + 1) * dt
        if ev_off:
            out["off"] = ev_off[0]
        if primitive == "lift" and "up1" in out:
            out["hold1"] = out["up1"] + params["hold_s"]
    elif primitive == "press":
        rs = speed_runs(0.01)
        if rs:
            out["a0"], out["a1"] = rs[0][0] * dt, (rs[0][1] + 1) * dt
            out["hold1"] = out["a1"] + params["hold_s"]
    return out


def active_start(primitive: str, ph: dict[str, float]) -> float:
    key = {"lift": "on", "drop": "on"}.get(primitive, "a0")
    return ph.get(key, ph["end"])


# --------------------------------------------------------------------- observation
@dataclass
class Obs:
    t10: np.ndarray
    pos10: np.ndarray  # (n10, n_obj, 3) noisy
    quat10: np.ndarray  # (n10, n_obj, 4) noisy
    probe10: np.ndarray  # (n10, 3) exact
    t100: np.ndarray
    f100: np.ndarray  # (n100, 3) noisy
    aborted: bool


def observe(tr: Trace, level: str, rng: np.random.Generator) -> Obs:
    """Apply the stated noise model; level 'none' returns the noise-free observation (tests)."""
    idx = np.arange(0, len(tr.t), POSE_DECIM)
    pos, quat, f = tr.pos[idx], tr.quat[idx], tr.force
    if level != "none":
        en = EpisodeNoise(LEVELS[level], rng)
        pos, quat = en.pose(pos, quat)
        f = en.force(tr.t, tr.force)
    return Obs(tr.t[idx], pos, quat, tr.probe[idx], tr.t, f, tr.aborted)


# --------------------------------------------------------------------- summaries
def _rot(phi: float) -> np.ndarray:
    c, s = math.cos(phi), math.sin(phi)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])  # world -> action frame


class _Pose:
    """Pose of object ``j`` relative to its mean pre-action pose, expressed in the action frame."""

    def __init__(self, ob: Obs, j: int, t_start: float, phi: float):
        self.ob, self.j, self.R = ob, j, _rot(phi)
        pre = ob.t10 < t_start - 1e-9
        if not pre.any():
            pre = np.zeros(len(ob.t10), bool)
            pre[0] = True
        self.p0 = ob.pos10[pre, j].mean(0)
        q = ob.quat10[pre, j]
        q = q * np.sign(q @ q[0])[:, None]
        q0 = q.mean(0)
        R0 = Rotation.from_quat(np.r_[q0[1:], q0[0]])
        self.R0inv = R0.inv()
        bx = R0.apply([1.0, 0.0, 0.0])  # body x-axis in the world: the initial yaw (F-22 fix, E0b v2)
        self.yaw0 = math.atan2(bx[1], bx[0])
        qa = ob.quat10[:, j]
        rv = (Rotation.from_quat(np.c_[qa[:, 1:], qa[:, :1]]) * self.R0inv).as_rotvec()
        self.dp = (ob.pos10[:, j] - self.p0) @ self.R.T
        self.rv = rv @ self.R.T

    def _idx(self, t0: float, t1: float) -> np.ndarray:
        m = (self.ob.t10 >= t0 - 1e-9) & (self.ob.t10 <= t1 + 1e-9)
        if not m.any():
            m = np.zeros(len(self.ob.t10), bool)
            m[min(np.searchsorted(self.ob.t10, t0), len(m) - 1)] = True
        return m

    def at(self, t: float) -> np.ndarray:
        """(dx, dy, dz, rx, ry, rz) at the latest frame at or before t (clamped to the record)."""
        k = int(np.clip(np.searchsorted(self.ob.t10, t + 1e-9, side="right") - 1, 0, len(self.ob.t10) - 1))
        return np.r_[self.dp[k], self.rv[k]]

    def mean(self, t0: float, t1: float) -> np.ndarray:
        m = self._idx(t0, t1)
        return np.r_[self.dp[m].mean(0), self.rv[m].mean(0)]


class _Force:
    def __init__(self, ob: Obs, phi: float):
        self.ob = ob
        base = ob.f100[ob.t100 <= BASELINE_S + 1e-9].mean(0)
        self.f = (ob.f100 - base) @ _rot(phi).T

    def _m(self, t0, t1):
        m = (self.ob.t100 >= t0 - 1e-9) & (self.ob.t100 <= t1 + 1e-9)
        if not m.any():
            m[min(np.searchsorted(self.ob.t100, t0), len(m) - 1)] = True
        return m

    def mean(self, t0, t1) -> np.ndarray:
        return self.f[self._m(t0, t1)].mean(0)

    def std(self, t0, t1) -> np.ndarray:
        return self.f[self._m(t0, t1)].std(0)

    def impulse(self, t0, t1) -> np.ndarray:
        return self.f[self._m(t0, t1)].sum(0) / FRAME_HZ


def _probe_at(ob: Obs, t: float) -> np.ndarray:
    k = int(np.clip(np.searchsorted(ob.t10, t + 1e-9, side="right") - 1, 0, len(ob.t10) - 1))
    return ob.probe10[k]


def features(primitive: str, ob: Obs, ph: dict[str, float], phi: float, n_obj: int = 1,
             half_h: float = 0.0, body_frame: bool = False) -> tuple[list[float], list[float]]:  # fmt: skip
    """Primary hand-crafted summary: (vision features, force/probe features).

    Missing phases (an aborted interaction) fall back to the end of the record; the abort
    indicator is part of the context. All features use only noisy observations, the agent's own
    commands/events and observable geometry (``half_h``).

    ``body_frame`` (E0b v2, F-22 fix): also report the object's initial yaw relative to the action, ψ, as
    (cos ψ, sin ψ), plus body-frame versions of the CoM-sensitive responses: for push, the final yaw
    response times (cos ψ, sin ψ); for lift and press, the hold tilt rotated into the body frame. Assumes
    the object's full orientation is observable (as the pose-noise model already does). E0b v1 used False.
    """
    end = ph["end"]
    t_s = active_start(primitive, ph)
    P = [_Pose(ob, j, t_s, phi) for j in range(n_obj)]
    p = P[0]
    Fo = _Force(ob, phi)
    fin = p.mean(end - 0.3, end)  # final rest pose
    V: list[float] = []
    F: list[float] = []
    nb: list[float] = []  # neighbour block (relation scene)
    if primitive in ("push", "nudge_pair"):
        a0, a1 = ph.get("a0", end), ph.get("a1", end)
        e = p.at(a1)
        V += [e[0], e[1], e[5], math.hypot(e[3], e[4]), fin[0], fin[1], fin[5], math.hypot(fin[3], fin[4])]
        mid = 0.5 * (a0 + a1)
        F += [*Fo.mean(mid, a1), Fo.std(mid, a1)[0], Fo.mean(a0, mid)[0]]
        for q in P[1:]:
            e2, f2 = q.at(a1), q.mean(end - 0.3, end)
            nb += [e2[0], e2[1], e2[5], f2[0], f2[1], f2[5]]
    elif primitive == "strike":
        a0, a1, b1 = ph.get("a0", end), ph.get("a1", end), ph.get("b1", end)
        for dt_ in (0.2, 0.4, 0.8, 1.6):
            V += list(p.at(b1 + dt_)[:2])
        V += [fin[5], math.hypot(fin[3], fin[4])]
        # rest-to-rest window: the probe's own acceleration impulses cancel, leaving the contact impulse
        F += [*Fo.impulse(a0 - 0.05, b1 + 0.15)[:2], Fo.mean(a0, b1)[2], float(np.min(Fo.f[Fo._m(a0, b1), 0]))]
        for q in P[1:]:
            e2, f2 = q.at(b1 + 0.4), q.mean(end - 0.3, end)
            nb += [e2[0], e2[1], e2[5], f2[0], f2[1], f2[5]]
    elif primitive == "lift":
        on, u0, u1 = ph.get("on", end), ph.get("up0", end), ph.get("up1", end)
        h1 = ph.get("hold1", end)
        hm = p.mean(u1, h1)
        V += [hm[2], hm[3], hm[4], fin[0], fin[1], fin[5]]
        fh = Fo.mean(u1, h1)
        top = p.p0[2] + half_h
        F += [*fh, Fo.std(u1, h1)[2], Fo.mean(u0, u1)[2], _probe_at(ob, on)[2] - top]
        for q in P[1:]:
            e2, f2 = q.mean(u1, h1), q.mean(end - 0.3, end)
            nb += [e2[0], e2[1], e2[2], f2[0], f2[1], f2[5]]
    elif primitive == "drop":
        on, off = ph.get("on", end), ph.get("off", end)
        rest = fin[2]
        V += [p.at(off)[2] - rest]
        V += [p.at(off + d)[2] - rest for d in (0.1, 0.2, 0.3, 0.5, 1.0)]
        V += [fin[0], fin[1], fin[5], math.hypot(fin[3], fin[4])]
        F += [Fo.mean(off - 0.4, off)[2], Fo.mean(ph.get("up0", on), ph.get("up1", off))[2]]
    elif primitive == "press":
        a0, a1, h1 = ph.get("a0", end), ph.get("a1", end), ph.get("hold1", end)
        hm = p.mean(a1, h1)
        V += [hm[2], hm[3], hm[4], fin[0], fin[1], fin[5]]
        F += [a1 - a0, Fo.mean(a1 - 0.1, a1)[2], Fo.mean(a1 - 0.3, a1 - 0.2)[2], Fo.mean(a1, h1)[2],
              _probe_at(ob, h1)[2] - _probe_at(ob, a1)[2]]  # fmt: skip
        for q in P[1:]:
            e2 = q.mean(a1, h1)
            nb += [e2[0], e2[1], e2[2], e2[5]]
    else:  # pragma: no cover
        raise ValueError(primitive)
    if body_frame:
        psi = p.yaw0 - phi
        c, s = math.cos(psi), math.sin(psi)
        V += [c, s]
        if primitive in ("push", "nudge_pair"):
            V += [fin[5] * c, fin[5] * s]
        elif primitive in ("lift", "press"):
            rx, ry = hm[3], hm[4]  # action-frame tilt during the hold
            V += [c * rx + s * ry, -s * rx + c * ry]  # rotated into the body frame
    return V + nb, F


RAW_DURATION_S = {"push": 1.5, "strike": 2.0, "lift": 2.5, "drop": 1.5, "press": 1.5}


def raw_trajectory(primitive: str, ob: Obs, ph: dict[str, float], phi: float) -> tuple[np.ndarray, np.ndarray]:
    """Generic summary input (sensitivity check): aligned 10 Hz trajectories from the active start.

    Returns (vision part, force/probe part). Vision: object (dx, dy, dz, rx, ry, rz) per frame.
    Force part: 0.1 s means of baseline-subtracted force (3) + probe displacement (3) per frame.
    """
    t_s = {"drop": ph.get("off", ph["end"])}.get(primitive, active_start(primitive, ph))
    p = _Pose(ob, 0, active_start(primitive, ph), phi)
    Fo = _Force(ob, phi)
    n = int(round(RAW_DURATION_S[primitive] * 10))
    V, F = [], []
    pr0 = _probe_at(ob, t_s)
    for k in range(n):
        t = t_s + 0.1 * k
        V.append(p.at(t))
        F.append(np.r_[Fo.mean(t, t + 0.1 - 1e-6), _probe_at(ob, t) - pr0])
    return np.concatenate(V), np.concatenate(F)


# --------------------------------------------------------------------- per-sample simulation
def simulate_single(shape: str, cond: str, seed: int, levels=("optimistic", "expected", "pessimistic"),
                    raw: bool = True, body_frame: bool = False) -> dict:  # fmt: skip
    """One E0b-A sample: θ, then every primitive on a fresh simulator, summarised at every level."""
    rng = np.random.default_rng(seed)
    theta = sample_theta(shape, cond, rng)
    world = single_object_world(shape, theta, rng, seed)
    o = world.object("obj0")
    half_h = o.size_m[2] if shape == "box" else (o.size_m[1] if shape == "cylinder" else o.size_m[0])
    ctx = context(world)
    out = {"theta": theta, "prims": {}}
    for prim in PRIMS:
        params = dict(PRIM_PARAMS[prim], obj="obj0")
        if prim in ("push", "strike"):
            params["direction_rad"] = 0.0
        tr = rollout(world, prim, params)
        ph = phases(tr, prim, params)
        rec = {"aborted": tr.aborted, "reason": tr.reason, "levels": {}}
        for lev in levels:
            ob = observe(tr, lev, rng)
            V, F = features(prim, ob, ph, 0.0, half_h=half_h, body_frame=body_frame)
            c = ctx + [float(tr.aborted)]
            rec["levels"][lev] = {"V": np.array(V + c), "F": np.array(V + F + c)}
            if raw and lev == "expected":
                rv, rf = raw_trajectory(prim, ob, ph, 0.0)
                rec["raw"] = {"V": rv, "F": np.r_[rv, rf], "ctx": np.array(c)}
        out["prims"][prim] = rec
    return out


def simulate_relation(seed: int, levels=("optimistic", "expected", "pessimistic")) -> dict:
    """One E0b-R sample: relation labels, then every relation primitive on a fresh simulator."""
    rng = np.random.default_rng(seed)
    world, z, ang = relation_world(rng, seed)
    o = world.object("obj0")
    half_h = o.size_m[2] if o.shape == "box" else o.size_m[1]
    ctx = context(world, ("obj0", "obj1"))
    out = {"z": z, "prims": {}}
    for prim in REL_PRIMS:
        if prim == "nudge_pair":
            params = dict(PRIM_PARAMS[prim], obj_a="obj0", obj_b="obj1")
            phi = ang
        else:
            params = dict(PRIM_PARAMS[prim], obj="obj0")
            phi = ang + math.pi / 2
            if prim in ("push", "strike"):
                params["direction_rad"] = phi
        tr = rollout(world, prim, params, objs=("obj0", "obj1"))
        ph = phases(tr, prim, params)
        rec = {"aborted": tr.aborted, "reason": tr.reason, "levels": {}}
        for lev in levels:
            ob = observe(tr, lev, rng)
            V, F = features(prim, ob, ph, phi, n_obj=2, half_h=half_h)
            c = ctx + [float(tr.aborted)]
            rec["levels"][lev] = {"V": np.array(V + c), "F": np.array(V + F + c)}
        out["prims"][prim] = rec
    return out


# --------------------------------------------------------------------- theory table (docs/planning/18 §2)
_SYM = {"✓": "identifiable", "J": "joint only", "~": "partial", "✗": "not identifiable", "—": None}
_COLS = ("m", "mu_s", "mu_r", "e", "c", "k", "mu_T", "g", "attached", "pinned")
_ROWS = {
    ("push", "V"): "✗ ✗ ~ ✗ ✓ ✗ ✗ ✗ ✓ ✓",
    ("push", "F"): "J J ~ ✗ ✓ ✗ J J ✓ ✓",
    ("strike", "V"): "✗ ✓ ✓ ~ ~ ~ J J ✓ ✓",
    ("strike", "F"): "✓ ✓ ✓ ~ ~ ~ J J ✓ ✓",
    ("lift", "F"): "✓ ✗ ✗ ✗ ✓ ✗ ✗ J ✓ ✓",
    ("drop", "V"): "✗ ~ ✗ ✓ ~ J ✗ ✓ — —",
    ("press", "F"): "✗ ✗ ✗ ~ ✗ ✓ ✗ ✗ — ✓",
    ("nudge_pair", "V"): "J ~ ~ ~ ~ ~ ~ ✗ ✓ ✓",
}
THEORY: dict[tuple[str, str], dict[str, str | None]] = {
    k: dict(zip(_COLS, (_SYM[s] for s in v.split()), strict=True)) for k, v in _ROWS.items()
}


# --------------------------------------------------------------------- verdict combination (D-139)
def combine(v_mdn: str, ok_mdn: bool, v_abc: str, ok_abc: bool) -> tuple[str, str]:
    """Cell verdict from the two estimators: definite only if both are calibrated and agree.

    Returns (verdict, reason); reason is '' for a definite verdict, else one of
    'calibration', 'disagreement', 'straddle'.
    """
    if not (ok_mdn and ok_abc):
        return "inconclusive", "calibration"
    if v_mdn == "inconclusive" or v_abc == "inconclusive":
        return "inconclusive", "straddle"
    if v_mdn != v_abc:
        return "inconclusive", "disagreement"
    return v_mdn, ""
