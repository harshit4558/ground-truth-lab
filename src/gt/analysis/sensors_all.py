"""E0s stage 3: the five original actions and the new ones, seen by more kinds of sensors (D-160).

Added to `sensors`:
 camera   three more pose sensors: poor, good (33 Hz) and motion capture (100 Hz)
 touch    contact force at the fingertip, every physics step. Used only while the finger is not gripping: the simulated
          grip is a weld, which a real touch pad would feel differently. It senses finger-object contact, not the table
 accel    accelerometer in the wrist sensor, sharing its clock: every physics step for hits, 10 ms means for vibration

Original actions keep E0b's summary (`e0b.features`, body frame), computed at each camera's own rate, plus a bounce
summary for the drop. Rolling fits always use every 10th motion-capture or 3rd fast-camera pose (about 10 Hz), as the
fit was built for that rate; a better camera helps there only through its lower noise.
Levels are 1 SD; E = ESTIMATE, S = from a summary, to be re-checked (`brainstorms/sensor-study/`).
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from gt.analysis import e0b, newprobes, sensors
from gt.analysis.newprobes import N_FEAT, VIB_HZ, Abort, Rec, act, feats
from gt.analysis.sensors import PRECISE, PROBES, PUCK_SD, ROUGH, TYPICAL
from gt.lab import primitives as P

MOCAP = dict(pos=0.0004, rot=math.radians(0.23), stride=1, pose_delay=0.010)  # noise S, rate and delay E
SUITES = {
    "typical": TYPICAL,
    "poor camera": replace(TYPICAL, pos=0.010, rot=math.radians(10.0)),  # E0b "pessimistic"
    "good camera": replace(TYPICAL, pos=0.001, rot=math.radians(1.0), stride=3, pose_delay=0.030),  # E
    "mocap": replace(TYPICAL, **MOCAP),
    "rough": ROUGH,
    "rough + mocap": replace(ROUGH, **MOCAP),
    "precise + mocap": replace(PRECISE, **MOCAP),
}
TOUCH_SD, TOUCH_SCALE, TOUCH_ON = 0.05, 0.05, 0.3  # N per step, calibration error per axis, contact threshold (N): E
ACC_SD, ACC_SCALE = 0.05, 0.01  # m/s² per step, calibration error per axis: E
START_S = 0.5  # rest before every original action, for the sensor zero
N_TOUCH, N_ACC = {"push": 4, "strike": 6, "press": 4}, {"strike": 4, "vib": 12}
N_BOUNCE = 8


class RichRec(Rec):
    """`Rec` that also keeps the commands, the touch force and the probe acceleration at every physics step."""

    def __init__(self, world):
        super().__init__(world)
        self.cmd, self.touch, self.vel = [self.s.probe_target()], [], []
        step = self.s.step

        def stepped(n: int = 1):
            for _ in range(n):
                self.cmd.append(self.s.probe_target())
                step(1)
                self.touch.append(self.s.probe_contact_force())
                self.vel.append(self.s.data.cvel[self.probe_body][3:].copy())

        self.s.step = stepped

    def fast(self, seed: int) -> dict:
        """Noisy touch force and acceleration at the physics rate; one quality level each."""
        rng, dt = np.random.default_rng(seed), self.s.dt
        n = len(self.vel)
        tc, a = np.array(self.touch), np.diff(np.array(self.vel), axis=0, prepend=np.zeros((1, 3))) / dt
        tc = tc * (1 + TOUCH_SCALE * rng.normal(size=3)) + TOUCH_SD * rng.normal(size=(n, 3))
        a = a * (1 + ACC_SCALE * rng.normal(size=3)) + ACC_SD * rng.normal(size=(n, 3))
        return {"t": dt * np.arange(1, n + 1), "touch": tc, "acc": a}


def _window(o, key, t0, t1):
    k = (o["t"] >= t0 - 1e-9) & (o["t"] <= t1 + 1e-9)
    return o["t"][k], o[key][k]


def touch_feats(prim: str, o: dict, ph: dict, probe_z=None) -> list[float]:
    n, dt = N_TOUCH[prim], o["t"][1] - o["t"][0]
    if "a0" not in ph or "a1" not in ph:
        return [math.nan] * n
    if prim == "push":
        f = _window(o, "touch", 0.5 * (ph["a0"] + ph["a1"]), ph["a1"])[1]
        return [*f.mean(0), f[:, 0].std()] if len(f) else [math.nan] * n
    if prim == "strike":
        t, f = _window(o, "touch", ph["a0"], ph.get("b1", ph["a1"]))
        s = np.linalg.norm(f, axis=1)
        on = s > TOUCH_ON
        if not on.any():
            return [math.nan] * n
        hits = e0b._runs(on)
        a, b = max(hits, key=lambda r: s[r[0] : r[1] + 1].sum())  # the main hit
        J, peak = s[a : b + 1].sum() * dt, s[a : b + 1].max()
        return [*(f[on].sum(0) * dt)[[0, 2]], math.log(peak), math.log(J), math.log((b - a + 1) * dt), J / peak]
    f = _window(o, "touch", ph["a1"], ph.get("hold1", ph["end"]))[1][:, 2]
    t, g = _window(o, "touch", ph["a0"], ph["a1"])
    k = g[:, 2] < -1.0 if np.mean(f) < 0 else g[:, 2] > 1.0
    rise = np.polyfit(t[k], g[k, 2], 1)[0] if k.sum() > 4 else 0.0  # N/s at a known, constant approach speed
    return [f.mean(), f.std(), rise, k.sum() * dt]


def acc_feats(prim: str, o: dict, ph: dict) -> list[float]:
    """Strike: the jolt of the hit. The stroke itself starts and stops smoothly only up to the drive's stiffness, so
    the window is the middle of the stroke."""
    dt = o["t"][1] - o["t"][0]
    if "a0" not in ph or "a1" not in ph:
        return [math.nan] * N_ACC[prim]
    t, a = _window(o, "acc", ph["a0"] + 0.03, ph["a1"])
    if len(t) < 5:
        return [math.nan] * N_ACC[prim]
    x = a[:, 0]
    i = int(np.argmin(x))
    return [x[i], t[i] - ph["a0"], x[max(0, i - 5) : i + 6].sum() * dt, x.std()]


def vib_acc_feats(o: dict, r: Rec, marks: dict) -> list[float]:
    """Force ÷ motion at the three vibration frequencies, with the motion taken from the accelerometer.

    Both share one clock, so the unknown delay cancels, and no probe position is needed."""
    out = []
    for i, hz in enumerate(VIB_HZ):
        mark, w = marks[f"vib{i}"], 2 * math.pi * hz
        t, f = newprobes._m(o, mark, "f", (0.25, 1.0))
        _, a = newprobes._m(o, mark, "acc10", (0.25, 1.0))
        F, X = complex(*newprobes._sine(t, f[:, 2], hz)), -complex(*newprobes._sine(t, a[:, 2], hz)) / w**2
        H = -F / X if abs(X) > 1e-7 else 0j
        out += [math.log(abs(H) + 1.0), float(np.angle(H)), H.real / 1000, H.imag / 1000]
    return out


def bounce_feats(o: dict, ph: dict, pos_sd: float) -> list[float]:
    """The fall and the bounces after letting go, from the seen height."""
    if "off" not in ph:
        return [math.nan] * N_BOUNCE
    t, z = o["ti"], o["pos"][:, 2]
    k = t > ph["off"]
    rest = z[t > t[-1] - 0.3].mean()
    t, h = t[k] - ph["off"], z[k] - rest
    low = np.flatnonzero(h < 0.002 + pos_sd)
    if len(low) == 0 or len(t) < 4:
        return [math.nan] * N_BOUNCE
    i = low[0]
    after = (t > t[i]) & (t <= t[i] + 0.4)
    if after.sum() < 2:
        return [math.nan] * N_BOUNCE
    j = np.flatnonzero(after)[int(np.argmax(h[after]))]
    near = (t > t[i] - 0.05) & (t <= t[i] + 0.1)
    late = t > t[j] + 0.05
    up = (t > t[i]) & (t < t[i] + 0.4) & (h > 0.002 + pos_sd)
    return [t[i], h[j], t[j] - t[i], h[near].min(), h[late].max() if late.any() else 0.0, h[after].std(), up.mean(),
            math.sqrt(max(h[j], 0.0))]  # fmt: skip


def lift_torque(o: dict, ph: dict) -> list[float]:
    """Wrist torque ÷ weight during the level hold (lever arms, m, world frame)."""
    if "up1" not in ph:
        return [math.nan] * 3
    a, b = ph["up1"], ph["hold1"]
    k0, k = o["t"] <= START_S, (o["t"] > a + 0.1) & (o["t"] <= b)
    if not k.any():
        return [math.nan] * 3
    w = max(o["f"][k0, 2].mean() - o["f"][k, 2].mean(), 0.1)
    return list((o["q"][k].mean(0) - o["q"][k0].mean(0)) / w)


def original(world, prim: str, shape: str, suites: dict, seen: dict, rng) -> dict:
    """One original action, summarised for every suite: V (camera), F (force), T (torque), touch and accel."""
    r = RichRec(world)
    sensors._aim(r, rng, 0.0)  # these actions only use the seen position and the outer size
    noise, fast_noise = int(rng.integers(2**62)), int(rng.integers(2**62))
    params, events, why = dict(e0b.PRIM_PARAMS[prim]), [], ""
    if prim in ("push", "strike"):
        params["direction_rad"] = 0.0
    kw = {"events": events} if prim in P.EVENT_PRIMITIVES else {}
    try:
        r.run(P.wait(r.s, START_S))
        r.run(P.PRIMITIVES[prim](r.s, r.name, **params, **kw))
    except (Abort, P.SafetyViolation) as e:
        why = str(e)[:30] or type(e).__name__
    r.check()
    ev = [(e.step * r.s.dt, e.eq_name, e.active) for e in events]
    tr = e0b.Trace(r.s.dt, np.array(r.t), None, None, None, None, np.array(r.cmd[: r.n + 1]), ev)
    ph = e0b.phases(tr, prim, params)
    fast = r.fast(fast_noise)
    out = {"abort": why, "V": {}, "F": {}, "T": {},
           "touch": touch_feats(prim, fast, ph) if prim in N_TOUCH else [],
           "acc": acc_feats(prim, fast, ph) if prim in N_ACC else []}  # fmt: skip
    for k, s in suites.items():
        o = sensors.observe(r, s, noise)
        i = np.searchsorted(o["t"], o["ti"] - 1e-9)
        ob = e0b.Obs(o["ti"], o["pos"][:, None], o["quat"][:, None], o["pp"][i], o["t"], o["f"], bool(why))
        half = seen[k][{"box": 2, "cylinder": 1, "sphere": 0}[shape]]
        V, F = e0b.features(prim, ob, ph, 0.0, half_h=half, body_frame=True)
        if prim == "drop":
            V = V + bounce_feats(o, ph, s.pos)
        out["V"][k], out["F"][k] = [*map(float, V), float(bool(why))], list(map(float, F))
        out["T"][k] = lift_torque(o, ph) if prim == "lift" else []
    return out


def simulate(shape: str, seed: int, suites=None) -> dict:
    """θ from the E0b prior (condition G); every original and new action once; features per suite."""
    suites = suites or SUITES
    rng = np.random.default_rng(seed)
    theta = e0b.sample_theta(shape, "G", rng)
    world = e0b.single_object_world(shape, theta, rng, seed)
    ctx = np.array(e0b.context(world))
    z_size, puck = rng.normal(size=len(ctx)), np.array(PUCK_SD) * rng.normal(size=2)
    seen = {k: np.maximum(ctx + s.size * z_size, 0.005) for k, s in suites.items()}
    size_error = float(np.maximum(ctx + TYPICAL.size * z_size, 0.005)[0] - ctx[0])
    out = {"theta": theta, "true_ctx": ctx, "puck": puck, "abort": {}, "orig": {}, "vib_acc": None,
           "seen": {k: {"ctx": seen[k], "x": {}, "tq": {}} for k in suites}}  # fmt: skip
    for prim in e0b.PRIMS:
        out["orig"][prim] = original(world, prim, shape, suites, seen, rng)
        out["abort"][prim] = out["orig"][prim]["abort"]
    for probe in PROBES:
        ref = probe.startswith("ref")
        base = {"refdrag": "drag", "refhold": "inspect"}.get(probe, probe)
        if probe == "roll" and shape == "box":
            continue
        sh = "box" if ref else shape
        r = (RichRec if probe == "vib" else Rec)(newprobes.ref_world(theta, rng, puck) if ref else world)
        sensors._aim(r, rng, 0.0 if ref else size_error)
        noise, usable = int(rng.integers(2**62)), True
        try:
            act(r, base, sh)
        except (Abort, P.SafetyViolation) as e:
            r.check()
            r.missing.append(str(e)[:30])
            usable = {"inspect": "hold", "roll": "watch0"}.get(base) in r.marks
        why, done, vib = "; ".join(r.missing), {}, {}
        for k, s in suites.items():
            nf, nq = N_FEAT[base]
            x, q = [math.nan] * nf, [math.nan] * nq
            if usable:
                # the slow rolling fit is shared by suites with the same camera, at the typical size error: stage 2
                # found that the size error costs rolling friction at most 0.005
                size, key = (seen["typical"], (s.pos, s.rot, s.stride)) if probe == "roll" else (seen[k], k)
                if key not in done:
                    o = sensors.observe(r, s, noise)
                    if probe == "vib":
                        a = r.fast(noise + 1)["acc"]
                        a = a[: len(o["t"]) * r.dec].reshape(-1, r.dec, 3).mean(1)
                        o["acc10"] = newprobes.delay_series(o["t"], a, o["force_delay"])
                        vib[k] = vib_acc_feats(o, r, r.marks)
                    if probe == "roll" and s.stride < 10:
                        j = slice(None, None, 10 // s.stride)
                        o |= {"ti": o["ti"][j], "pos": o["pos"][j], "quat": o["quat"][j]}
                    done[key] = feats(o, r.marks, base, sh, size)
                x, q = done[key]
                assert (len(x), len(q)) == (nf, nq), (probe, len(x), len(q))
            out["seen"][k]["x"][probe], out["seen"][k]["tq"][probe] = [*x, float(bool(why))], q
        if probe == "vib":
            out["vib_acc"] = {k: vib.get(k, [math.nan] * N_ACC["vib"]) for k in suites}
        out["abort"][probe] = why
    return out
