"""Sensor suites for the sensor study E0s (D-160): one rollout, seen by several sensor sets.

E0c-N gave the estimator free help: exact object sizes, a noise-free probe position, perfectly known puck and no force
scale error, and the robot aimed with exact poses. Here each is a switch. Noise draws are shared between suites (same
standard normals, scaled), so differences between suites are paired.

All values are 1 SD. Labels: V = read in the maker's document, E = ESTIMATE.
 wrist force/torque (V): Bota SensONE data sheet, noise-free resolution = 6 SD at 100 Hz: 0.3 N, 7 / 2.5 N·mm;
   Robotiq FT 300 manual, SD over 1 s at 100 Hz: from 10/2017 0.1 N, 5 / 3 N·mm; before 1.2 / 0.5 N, 20 / 30 N·mm.
 scale error, drift, probe position, object size, puck, aiming error: E.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from gt.analysis import e0b, newprobes
from gt.analysis.newprobes import N_FEAT, Abort, Rec, act, feats
from gt.analysis.noise import LEVELS, TIMING, delay_quat, delay_series, rotvec_to_quat
from gt.lab import primitives as P

_EXP = LEVELS["expected"]


@dataclass(frozen=True)
class Suite:
    """One sensor set. Force in N, torque in N·m, lengths in m."""

    force: tuple[float, float] = (0.2, 0.2)  # white noise per 100 Hz sample: (x and y, z)
    torque: tuple[float, float] = (0.010, 0.010)
    bias: float = 0.1  # constant per action; torque bias and drift use the 5 cm lever of E0c-N
    drift: float = 0.02  # N/s
    scale: float = 0.0  # calibration error per axis, constant per action
    probe: float = 0.0  # reported probe position, per sample
    size: float = 0.0  # each measured half-dimension, constant per object
    knows_puck: bool = True
    pos: float = _EXP.pos_m
    rot: float = _EXP.rot_rad
    stride: int = 10  # one pose per this many 10 ms samples
    pose_delay: float = TIMING["T1"]["pose_s"]  # largest unknown delay of the poses


KNOWN = Suite()  # E0c-N's sensing and help
PRECISE = Suite((0.05, 0.05), (0.0012, 0.0004), 0.025, 0.005, 0.005, 0.00003, 0.0003, False)
TYPICAL = Suite((0.1, 0.1), (0.005, 0.003), 0.05, 0.01, 0.01, 0.0001, 0.001, False)
ROUGH = Suite((1.2, 0.5), (0.020, 0.030), 0.5, 0.02, 0.03, 0.0003, 0.002, False)
SUITES = {
    "known": KNOWN,
    "no size": replace(KNOWN, size=TYPICAL.size),
    "no probe": replace(KNOWN, probe=TYPICAL.probe),
    "no scale": replace(KNOWN, scale=TYPICAL.scale),
    "no puck": replace(KNOWN, knows_puck=False),
    "precise": PRECISE,
    "typical": TYPICAL,
    "rough": ROUGH,
}
PUCK_SD = (0.005, 0.05)  # E: log-errors of the puck's stated mass and friction
AIM_SD = 0.002  # E: constant error per axis of the object position the robot acts on
PROBES = ("inspect", "drag", "roll", "vib", "refdrag", "refhold")


def observe(r: Rec, s: Suite, seed: int) -> dict:
    """What suite ``s`` reports for a finished recording; the same seed gives the same underlying draws."""
    r.check()
    rng, tm = np.random.default_rng(seed), TIMING["T1"]
    t = np.array(r.t)
    n = len(t)
    df, dp = rng.uniform(0, tm["force_s"]), rng.uniform(0, s.pose_delay)

    def wrench(x, sd, lever):
        gain, bias, drift, white = rng.normal(size=3), rng.normal(size=3), rng.normal(size=3), rng.normal(size=(n, 3))
        sd = np.array([sd[0], sd[0], sd[1]])
        x = delay_series(t, np.array(x), df) * (1 + s.scale * gain)
        return x + lever * (s.bias * bias + s.drift * drift * t[:, None]) + sd * white

    f, q = wrench(r.f, s.force, 1.0), wrench(r.q, s.torque, newprobes.LEVER_M)
    pp = np.array(r.pp) + s.probe * rng.normal(size=(n, 3))
    i = np.arange(s.stride - 1, n, s.stride)
    pos = delay_series(t, np.array(r.pos), dp)[i] + s.pos * rng.normal(size=(len(i), 3))
    q0, dq = delay_quat(t, np.array(r.quat), dp)[i], rotvec_to_quat(s.rot * rng.normal(size=(len(i), 3)))
    w0, v0, w1, v1 = q0[:, :1], q0[:, 1:], dq[:, :1], dq[:, 1:]
    quat = np.c_[w0 * w1 - (v0 * v1).sum(1, keepdims=True), w0 * v1 + w1 * v0 + np.cross(v0, v1)]
    quat *= np.where(quat[:, :1] < 0, -1.0, 1.0) / np.linalg.norm(quat, axis=1, keepdims=True)
    return {"t": t, "f": f, "q": q, "pp": pp, "ti": t[i], "pos": pos, "quat": quat, "force_delay": df}


def _aim(r: Rec, rng, size_error: float):
    """The robot acts on a slightly wrong position and size; the recording keeps the true pose."""
    off = AIM_SD * rng.normal(size=3)
    r.s.object_pose = lambda name: (r.true_pose(name)[0] + off, r.true_pose(name)[1])
    r.s.size_error_m = size_error


def simulate(shape: str, seed: int, suites=None) -> dict:
    """θ from the E0b prior (condition G); every action once; features per suite. Missing values are NaN + a flag."""
    suites = suites or SUITES
    rng = np.random.default_rng(seed)
    theta = e0b.sample_theta(shape, "G", rng)
    world = e0b.single_object_world(shape, theta, rng, seed)
    ctx = np.array(e0b.context(world))
    z_size, puck = rng.normal(size=len(ctx)), np.array(PUCK_SD) * rng.normal(size=2)
    seen = {k: np.maximum(ctx + s.size * z_size, 0.005) for k, s in suites.items()}
    size_error = float(np.maximum(ctx + TYPICAL.size * z_size, 0.005)[0] - ctx[0])
    out = {"theta": theta, "true_ctx": ctx, "puck": puck, "abort": {},
           "seen": {k: {"ctx": seen[k], "x": {}, "tq": {}} for k in suites}}  # fmt: skip
    for probe in PROBES:
        ref = probe.startswith("ref")
        base = {"refdrag": "drag", "refhold": "inspect"}.get(probe, probe)
        if probe == "roll" and shape == "box":
            continue
        sh = "box" if ref else shape
        r = Rec(newprobes.ref_world(theta, rng, puck) if ref else world)
        _aim(r, rng, 0.0 if ref else size_error)
        noise = int(rng.integers(2**62))
        why, usable = "", True
        try:
            act(r, base, sh)
        except (Abort, P.SafetyViolation) as e:
            r.check()
            r.missing.append(str(e)[:30])
            usable = {"inspect": "hold", "roll": "watch0"}.get(base) in r.marks
        why = "; ".join(r.missing)
        done = {}  # the rolling fit is slow and only depends on the pose noise and the seen radius
        for k, s in suites.items():
            nf, nq = N_FEAT[base]
            x, q = [math.nan] * nf, [math.nan] * nq
            if usable:
                key = (s.pos, s.rot, seen[k][0]) if probe == "roll" else k
                if key not in done:
                    done[key] = feats(observe(r, s, noise), r.marks, base, sh, seen[k])
                x, q = done[key]
                assert (len(x), len(q)) == (nf, nq), (probe, len(x), len(q))
            out["seen"][k]["x"][probe], out["seen"][k]["tq"][probe] = [*x, float(bool(why))], q
        out["abort"][probe] = why
    return out
