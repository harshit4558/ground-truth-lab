"""New probing actions for the properties E0b could not pin down (study E0c-N).

E0b's fixed actions leave some properties unidentified for *structural* reasons, which no estimator can fix:
 - table contact uses only the product μ_s·μ_T (`builder.pair_params`), so single-object data never separate them;
 - weight gives m·g, so g needs a gravity-free mass measurement;
 - an upright cylinder never rolls, so its μ_r has no effect;
 - a level hold carries no torque from c_z.

Each probe runs on a fresh simulator and returns features of noisy observations only:
 inspect  tare, grip, lift, level hold, 60° tilt hold, sideways shake, put down, tare again (ABA weighing)
 drag     grip, press at two loads, slide at each: ΔF_t/ΔF_n is friction without mass
 roll     tap and watch it coast, twice (a cylinder is first laid on its side); a motion fit gives μ_r (`rollfit`)
 vib      press, then small vertical vibration at three frequencies: amplitude and phase of the force
 refdrag  `drag` on a puck of known mass and friction on the same table: isolates μ_T
 refhold  `inspect` on the same puck: known mass, so its weight isolates g

Sensing: noise level "expected" plus the T1 unknown delays (force ≤ 10 ms, pose ≤ 100 ms). The wrist *torque* noise
is PROPOSED here (force noise × a 5 cm lever); it is not part of the approved noise model, so results are reported with
and without torque.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from gt.analysis import e0b, rollfit
from gt.analysis.noise import LEVELS, TIMING, EpisodeNoise, delay_quat, delay_series
from gt.lab import primitives as P
from gt.lab.sim import LabSim
from gt.lab.spec import ContactParams, EnvSpec, ObjectSpec, WorldSpec

G0 = 9.81
LEVER_M = 0.05  # torque noise = force noise × this lever (PROPOSED)
LEVERS_M = (0.025, 0.05, 0.1, 0.2)  # sensor-quality sweep: same noise draws, scaled
SHAKE_A, SHAKE_HZ, SHAKE_S = 0.03, 2.5, 2.4
VIB_A, VIB_HZ, VIB_S = 0.0004, (4.0, 11.0, 23.0), 0.8
ROLL_V = (0.25, 0.4)
ROLL_START = 0.18
DRAG_N = (1.0, 4.0)  # light loads: heavier ones tip high-friction objects on the soft wrist
REF_MASS, REF_MU, REF_SIZE = 0.5, 0.5, (0.03, 0.03, 0.02)
PROBES = ("inspect", "drag", "roll", "vib", "refdrag", "refhold")


class Abort(Exception):
    pass


class Rec:
    """Steps a simulator and records what the sensors would see (100 Hz force/torque means, 10 Hz poses)."""

    def __init__(self, world: WorldSpec):
        self.s = LabSim(world)
        self.name = world.objects[0].name
        self.t, self.f, self.q, self.pp, self.pos, self.quat, self.acc = [], [], [], [], [], [], []
        self.marks: dict[str, tuple[float, float]] = {}
        self.n = 0
        self.missing: list[str] = []
        self.dec = int(round(0.01 / self.s.dt))
        self.probe_body = mujoco.mj_name2id(self.s.model, mujoco.mjtObj.mjOBJ_BODY, "probe")

    def wrench(self) -> np.ndarray:
        """Force (N) and torque (N·m) on the wrist sensor, world frame.

        The probe drive is the first equality constraint and always active, so its 6 rows come first. MuJoCo's weld
        rotation rows are half-angle rows in the probe's body frame: the physical torque is 0.5·R·row (tested against
        Jᵀf and against m·g·lever). LabSim.probe_wrist_torque returns the raw rows, so it is not used here.
        """
        d = self.s.data
        w = -d.efc_force[:6]
        return np.r_[w[:3], 0.5 * d.xmat[self.probe_body].reshape(3, 3) @ w[3:]]

    def run(self, gen, mark: str | None = None):
        t0 = self.n * self.s.dt
        for _ in gen:
            self.s.step()
            self.n += 1
            w6 = self.wrench()
            self.acc.append(w6)
            if w6[0] ** 2 + w6[1] ** 2 + w6[2] ** 2 > P.MAX_FORCE_N**2:
                raise Abort("force")
            if self.n % self.dec == 0:
                w = np.mean(self.acc, 0)
                self.acc.clear()
                p, q = self.s.object_pose(self.name)
                self.t.append(self.n * self.s.dt)
                self.f.append(w[:3])
                self.q.append(w[3:])
                self.pp.append(self.s.probe_pos())
                self.pos.append(p)
                self.quat.append(q)
        if mark:
            self.marks[mark] = (t0, self.n * self.s.dt)

    def observe(self, rng: np.random.Generator, level="expected", timing="T1") -> dict:
        lv, tm = LEVELS[level], TIMING[timing]
        en, et = EpisodeNoise(lv, rng), EpisodeNoise(lv, rng)
        t = np.array(self.t)
        df, dp = rng.uniform(0, tm["force_s"]), rng.uniform(0, tm["pose_s"])
        f = en.force(t, delay_series(t, np.array(self.f), df))
        q0, qn = delay_series(t, np.array(self.q), df), et.force(t, np.zeros((len(t), 3)))
        q = q0 + LEVER_M * qn
        i = np.arange(9, len(t), 10)
        pos, quat = en.pose(delay_series(t, np.array(self.pos), dp)[i], delay_quat(t, np.array(self.quat), dp)[i])
        return {"t": t, "f": f, "q": q, "q0": q0, "qn": qn,
                "pp": np.array(self.pp), "ti": t[i], "pos": pos, "quat": quat}  # fmt: skip


# ---------------------------------------------------------------- motions
def _grip(r: Rec):
    s = r.s
    top = P._obj_top_z(s, r.name)
    pos, _ = s.object_pose(r.name)
    r.run(P._approach(s, pos[:2], top + P.PROBE_RADIUS_M + 0.02))
    r.run(P._descend_until_contact(s, r.name, "probe"))
    s.set_weld_here(f"grip_{r.name}", True)


def _rotate(s: LabSim, axis, angle: float, seconds: float):
    q0 = s.data.mocap_quat[s.mocap_id].copy()
    R0 = Rotation.from_quat(np.r_[q0[1:], q0[0]])
    n = int(seconds / s.dt)
    for k in range(1, n + 1):
        q = (Rotation.from_rotvec(np.asarray(axis, float) * angle * k / n) * R0).as_quat()
        s.data.mocap_quat[s.mocap_id] = np.r_[q[3], q[:3]]
        yield


def _shake(s: LabSim):
    c = s.probe_target()
    n = int(SHAKE_S / s.dt)
    for k in range(n):
        ramp = min(1.0, k * s.dt / 0.4)
        s.set_probe_target(c + np.array([SHAKE_A * ramp * math.sin(2 * math.pi * SHAKE_HZ * k * s.dt), 0, 0]))
        yield
    s.set_probe_target(c)


def _press_to(s: LabSim, force: float, rate=0.01):
    p = s.probe_target()
    for _ in range(int(0.03 / (rate * s.dt))):
        if s.probe_force()[2] >= force:
            return
        p = p - np.array([0, 0, rate * s.dt])
        s.set_probe_target(p)
        yield


def _until_still(s: LabSim, name: str, limit: float, v=0.004):
    """Wait until the object has moved less than v·0.5 s in 0.5 s, or the limit."""
    n, last = int(0.5 / s.dt), s.object_pose(name)[0]
    for _ in range(max(1, int(limit / 0.5))):
        for _ in range(n):
            yield
        now = s.object_pose(name)[0]
        if np.linalg.norm(now - last) < v * 0.5:
            return
        last = now
    raise P.SafetyViolation("still moving")


def _tap(s: LabSim, name: str, ax: int, sign: float, v: float):
    """Push a round object from behind through its centre height, 3 cm past contact, then get out of its way."""
    rad = s.model.geom_size[s.obj_geom[name]][0]
    u = np.zeros(3)
    u[ax] = sign
    pos, _ = s.object_pose(name)
    start = pos - u * (rad + P.PROBE_RADIUS_M + 0.02)
    start[2] = max(rad, P.PROBE_RADIUS_M + 0.002)
    yield from P._approach(s, start[:2], start[2])
    yield from P.move_to(s, start + u * 0.05, v)


def _back_off(s: LabSim, ax: int, sign: float):
    u = np.zeros(3)
    u[ax] = sign
    yield from P.move_to(s, s.probe_target() - u * 0.03, P.TRAVEL_SPEED_MPS)
    yield from P._retract(s)


def _vib(s: LabSim, hz: float):
    c = s.probe_target()
    for k in range(int(VIB_S / s.dt)):
        s.set_probe_target(c + np.array([0, 0, VIB_A * math.sin(2 * math.pi * hz * k * s.dt)]))
        yield
    s.set_probe_target(c)


def _place(r: Rec, shape: str, ax: int, rad: float, first: bool):
    """Grip, carry to one end of the rolling axis, set down and let go (a cylinder is first laid on its side)."""
    s = r.s
    _grip(r)
    r.run(P.move_to(s, s.probe_target() + np.array([0, 0, 0.06]), 0.15))
    if shape == "cylinder" and first:  # axis along x
        r.run(_rotate(s, (0, 1, 0), math.pi / 2, 0.6))
    d = -s.object_pose(r.name)[0]
    d[2] = 0.0
    d[ax] -= ROLL_START
    r.run(P.move_to(s, s.probe_target() + d, 0.3))
    r.run(P.wait(s, 0.2))
    z = s.object_pose(r.name)[0][2]
    r.run(P.move_to(s, s.probe_target() - np.array([0, 0, z - rad - 0.0005]), 0.08))
    r.run(P.wait(s, 0.2))
    s.set_weld_here(f"grip_{r.name}", False)
    if shape == "cylinder" and first:
        r.run(P.move_to(s, s.probe_target() + np.array([0.04, 0, 0]), 0.1))
    r.run(P._retract(s))


def act(r: Rec, probe: str, shape: str) -> None:
    s = r.s
    if probe == "inspect":
        r.run(P.wait(s, 1.0), "tare0")
        _grip(r)
        r.run(P.move_to(s, s.probe_target() + np.array([0, 0, 0.08]), 0.1))
        r.run(P.wait(s, 0.3))
        r.run(P.wait(s, 1.0), "hold")
        r.run(_rotate(s, (0, 1, 0), math.radians(60), 0.5))
        r.run(P.wait(s, 0.3))
        r.run(P.wait(s, 1.0), "tilt")
        r.run(_rotate(s, (0, 1, 0), -math.radians(60), 0.5))
        r.run(P.wait(s, 0.3))
        r.run(_shake(s), "shake")
        r.run(P.wait(s, 0.3))
        r.run(P.move_to(s, s.probe_target() - np.array([0, 0, 0.078]), 0.1))
        r.run(P.wait(s, 0.2))
        s.set_weld_here(f"grip_{r.name}", False)
        r.run(P._retract(s))
        r.run(P.wait(s, 0.2))
        r.run(P.wait(s, 1.0), "tare1")
    elif probe == "drag":
        r.run(P.wait(s, 1.0), "tare0")
        _grip(r)
        for k, load in enumerate(DRAG_N):
            if k:  # unload first, so the second load does not inherit the first stroke's side tension
                r.run(P.move_to(s, np.array([*s.probe_pos()[:2], s.probe_target()[2] + 0.002]), 0.02))
            r.run(_press_to(s, load))
            r.run(P.wait(s, 0.1))
            r.run(P.move_to(s, s.probe_target() + np.array([0.05, 0, 0]), 0.05), f"slide{k}")
    elif probe == "roll":
        ax = 1 if shape == "cylinder" else 0  # rolling axis; the object starts at one end of the table
        rad = s.model.geom_size[s.obj_geom[r.name]][0]
        for k, v in enumerate(ROLL_V):
            try:  # a failed bout is recorded as missing; the other bout is kept
                r.run(_until_still(s, r.name, 6.0))
                _place(r, shape, ax, rad, first=k == 0)
                r.run(_until_still(s, r.name, 6.0), f"release{k}")
                sign = 1.0 if s.object_pose(r.name)[0][ax] < 0 else -1.0
                r.run(_tap(s, r.name, ax, sign, v), f"push{k}")
                r.run(_back_off(s, ax, sign), f"roll{k}")
                r.run(P.wait(s, 4.0), f"watch{k}")
            except P.SafetyViolation as e:
                r.missing.append(f"tap{k}: {e}"[:40])
                s.set_weld_here(f"grip_{r.name}", False)
                r.run(P._retract(s))
    elif probe == "vib":
        r.run(P.wait(s, 1.0), "tare0")
        pos, _ = s.object_pose(r.name)
        r.run(P._approach(s, pos[:2], P._obj_top_z(s, r.name) + P.PROBE_RADIUS_M + 0.01))
        r.run(_press_to(s, 6.0), "press")
        r.run(P.wait(s, 0.3), "rest")
        for k, hz in enumerate(VIB_HZ):
            r.run(_vib(s, hz), f"vib{k}")
    else:  # pragma: no cover
        raise ValueError(probe)


# ---------------------------------------------------------------- features
def _m(o, mark, key="f", frac=(0.0, 1.0)):
    t = o["ti"] if key in ("pos", "quat") else o["t"]
    a, b = mark
    lo, hi = a + frac[0] * (b - a), a + frac[1] * (b - a)
    k = (t > lo + 1e-9) & (t <= hi + 1e-9)
    return t[k], o[key][k]


def _sine(t, x, hz):
    """(in-phase, quadrature) amplitude of x at hz, with offset and slope removed."""
    w = 2 * math.pi * hz
    B = np.c_[np.sin(w * t), np.cos(w * t), np.ones(len(t)), t - t.mean()]
    return np.linalg.lstsq(B, x, rcond=None)[0][:2]


def _tare(o, mk, key, t):
    """Sensor zero at time t: linear between the tares before and after (removes bias and linear drift)."""
    t0, a = _m(o, mk["tare0"], key)
    if "tare1" not in mk:
        return a.mean(0)
    t1, b = _m(o, mk["tare1"], key)
    u = (t - t0.mean()) / (t1.mean() - t0.mean())
    return (1 - u) * a.mean(0) + u * b.mean(0)


def _yaw(o, mark):
    q = _m(o, mark, "quat")[1]
    bx = Rotation.from_quat(np.c_[q[:, 1:], q[:, :1]]).apply([1.0, 0, 0]).mean(0)
    return math.atan2(bx[1], bx[0])


N_FEAT = {"inspect": (10, 7), "drag": (11, 0), "roll": (23, 0), "vib": (17, 0)}  # (force/vision, torque)


def feats(o, mk, probe, shape, ctx) -> tuple[list, list]:
    if probe == "inspect":
        h, s_, ti = mk["hold"], mk.get("shake"), mk.get("tilt")
        th, fh = _m(o, h)
        W = -(fh.mean(0) - _tare(o, mk, "f", th.mean()))[2]
        m_in = fa = ratio = math.nan  # stays missing if the probe stopped before the shake
        if s_:
            ts, fs = _m(o, s_, frac=(0.3, 1.0))
            k = (o["t"] > ts[0] - 1e-9) & (o["t"] <= ts[-1] + 1e-9)
            a, b = _sine(ts, fs[:, 0], SHAKE_HZ), _sine(ts, o["pp"][k, 0], SHAKE_HZ)
            tp, ps = _m(o, s_, "pos", (0.3, 1.0))
            c = _sine(tp, ps[:, 0], SHAKE_HZ)
            w2 = (2 * math.pi * SHAKE_HZ) ** 2
            fa, ax, ao = np.hypot(*a), np.hypot(*b), np.hypot(*c)
            m_in = max(fa / (ax * w2) - 0.051, 1e-3)  # inertial mass, probe mass removed
            ratio = ao / ax
        psi = _yaw(o, mk["tare0"])
        qh = _m(o, h, "quat")[1]
        rot = Rotation.from_quat(np.c_[qh[:, 1:], qh[:, :1]]).apply([0, 0, 1.0]).mean(0)
        cs, sn = math.cos(psi), math.sin(psi)
        x = [math.log(max(W, 0.05)), math.log(m_in), math.log(max(W, 0.05) / m_in / G0), fa, ratio,
             cs, sn, cs * rot[0] + sn * rot[1], -sn * rot[0] + cs * rot[1], rot[2]]  # fmt: skip
        tq, qh_ = _m(o, h, "q")
        q0 = (qh_.mean(0) - _tare(o, mk, "q", tq.mean())) / max(W, 0.1)
        q1 = np.full(3, math.nan)
        if ti:
            tt, qt = _m(o, ti, "q")
            q1 = (qt.mean(0) - _tare(o, mk, "q", tt.mean())) / max(W, 0.1)
        # lever arms (m): torque / weight, rotated into the body frame
        y = [cs * q0[1] - sn * q0[0], sn * q0[1] + cs * q0[0], q1[0], q1[1], cs * q1[1], sn * q1[1], q1[2]]
        return x, y
    if probe == "drag":
        z = _tare(o, mk, "f", 0.0)
        out = []
        for k in (0, 1):
            f = _m(o, mk[f"slide{k}"], frac=(0.4, 1.0))[1] - z
            out.append((f[:, 2].mean(), -f[:, 0].mean(), f[:, 0].std()))
        (n0, t0, s0), (n1, t1, s1) = out
        slope = (t1 - t0) / (n1 - n0) if abs(n1 - n0) > 0.5 else 0.0
        d = _m(o, (mk["slide0"][0], mk["slide1"][1]), "pos")[1]
        ls, lr = math.log(np.clip(slope, 0.02, 3)), math.log(np.clip(t1 / max(n1, 0.5), 0.02, 3))
        up = []
        for k in (0, 1):  # seen tilt of the object during the stroke: large means tipping, not sliding
            a = Rotation.from_quat(np.roll(_m(o, mk["tare0"], "quat")[1], -1, 1)).mean()
            b = Rotation.from_quat(np.roll(_m(o, mk[f"slide{k}"], "quat", (0.4, 1.0))[1], -1, 1)).mean()
            up.append((b * a.inv()).magnitude())
        return [n0, t0, s0, n1, t1, s1, ls, lr, d[-1, 0] - d[0, 0], *up], []
    if probe == "roll":
        ax, r = 1 if shape == "cylinder" else 0, ctx[0]
        done = [f"watch{k}" in mk for k in range(len(ROLL_V))]
        bs = [rollfit.bout(o, mk, k, ax, r) if d else None for k, d in enumerate(done)]
        out = []
        for k, sel in enumerate((bs, bs[:1], bs[1:])):  # both taps together, then each alone
            sel = [b for b in sel if b is not None and len(b[0]) >= 5]
            out += rollfit.fit_roll(sel, r, shape, np.random.default_rng(k)).tolist() if sel else [math.nan] * 5
        for k, d in enumerate(done):
            if not d:
                out += [math.nan] * 4
                continue
            t, x = _m(o, (mk[f"push{k}"][0], mk[f"watch{k}"][1]), "pos")
            y, z = x[:, 1 - ax], _m(o, mk[f"release{k}"], "pos")[1][:, ax]
            out += [len(bs[k][0]) / 40, x[-8:, ax].mean() - x[:4, ax].mean(), y[-8:].mean() - y[:4].mean(),
                    z[-3:].mean() - z[:3].mean()]  # fmt: skip
        return out, []
    if probe == "vib":
        z = _tare(o, mk, "f", 0.0)
        t, f = _m(o, mk["press"])
        out = [mk["press"][1] - mk["press"][0], (_m(o, mk["rest"])[1] - z)[:, 2].mean()]
        k = f[:, 2] - z[2] > 1.0
        pz = _m(o, mk["press"], "pp")[1][:, 2]
        out.append(np.polyfit(-pz[k], f[k, 2], 1)[0] / 1000 if k.sum() > 4 and np.ptp(pz[k]) > 1e-7 else 0.0)
        ph = []
        for i, hz in enumerate(VIB_HZ):
            mark, fr = mk[f"vib{i}"], (0.25, 1.0)
            tv, fv = _m(o, mark, "f", fr)
            _, pv = _m(o, mark, "pp", fr)
            F, X = complex(*_sine(tv, fv[:, 2], hz)), complex(*_sine(tv, pv[:, 2], hz))
            H = -F / X if abs(X) > 1e-7 else 0j
            ph.append(np.angle(H))
            out += [math.log(abs(H) + 1.0), ph[-1], H.real / 1000, H.imag / 1000]
        # an unknown constant delay adds phase ∝ frequency; these differences cancel it
        out += [ph[1] - ph[0] * VIB_HZ[1] / VIB_HZ[0], ph[2] - ph[1] * VIB_HZ[2] / VIB_HZ[1]]
        return out, []
    raise ValueError(probe)


# ---------------------------------------------------------------- one sample
def ref_world(theta: dict, rng) -> WorldSpec:
    o = ObjectSpec("obj0", "box", REF_SIZE, (*rng.uniform(-0.01, 0.01, 2), REF_SIZE[2] + 1e-4), mass_kg=REF_MASS,
                   mu_slide=REF_MU, contact=ContactParams(0.02, 1.0))  # fmt: skip
    return WorldSpec(0, (o,), env=EnvSpec(math.exp(theta["log_mu_T"]), math.exp(theta["log_g"])), arrangement="e0c-ref")


def simulate(shape: str, seed: int) -> dict:
    """θ from the E0b prior (condition G), then every probe on a fresh simulator. Missing values are NaN + a flag."""
    rng = np.random.default_rng(seed)
    theta = e0b.sample_theta(shape, "G", rng)
    world = e0b.single_object_world(shape, theta, rng, seed)
    out = {"theta": theta, "ctx": e0b.context(world), "x": {}, "tq": {}, "tq_sweep": {}, "abort": {}}
    for probe in PROBES:
        ref = probe.startswith("ref")
        base = {"refdrag": "drag", "refhold": "inspect"}.get(probe, probe)
        nf, nq = N_FEAT[base]
        if probe == "roll" and shape == "box":
            continue
        r = Rec(ref_world(theta, rng) if ref else world)
        try:
            try:
                act(r, base, "box" if ref else shape)
            except (Abort, P.SafetyViolation) as e:
                r.missing.append(str(e)[:30])
                if base != "inspect" or "hold" not in r.marks:
                    raise  # nothing usable; a stopped inspect keeps the holds it completed
            o, sh = r.observe(rng), "box" if ref else shape
            x, q = feats(o, r.marks, base, sh, out["ctx"])
            if nq:
                out["tq_sweep"][probe] = {
                    v: feats({**o, "q": o["q0"] + v * o["qn"]}, r.marks, base, sh, out["ctx"])[1] for v in LEVERS_M
                }
            assert (len(x), len(q)) == (nf, nq), (probe, len(x), len(q))
            why = "; ".join(r.missing)
        except (Abort, P.SafetyViolation) as e:
            x, q, why = [math.nan] * nf, [math.nan] * nq, str(e)[:30]
        out["x"][probe], out["tq"][probe], out["abort"][probe] = x + [float(bool(why))], q, why
    return out
