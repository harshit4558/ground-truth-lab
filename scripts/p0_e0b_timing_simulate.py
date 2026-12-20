"""E0b-T (timing check) simulation: pre-registered in reports/p0/timing_check.md §1.

Fresh single-object samples (E0b-A, condition K, all three shapes, M = 12,000 each), every primitive rolled out once
with the frozen E0b code (`e0b.phases`, `observe`, `features`, body-frame summaries; the rollout is `e0b.rollout`
plus a record of the physics-rate wrist force, asserted bit-identical to `e0b.rollout` at zero delay) and observed at
the "expected" noise level under four conditions:
  T0   no timing offsets (the E0b noise model as frozen);
  T0n  null replicate: no offsets, an independent observation-noise realisation (estimator/noise background);
  T1   + episode-constant delays of wrist force U(0, 10 ms) and object pose U(0, 100 ms) (noise.TIMING["T1"]);
  T2   + stress delays U(0, 30 ms) and U(0, 250 ms) (noise.TIMING["T2"]).
T0n, T1 and T2 share one observation-noise seed (independent of T0's), so T0 → T0n and T0 → T1 / T2 have the same
noise structure and T1 / T2 differ from T0n by the timing offsets only (pre-freeze review 9, finding 1).

Delays (prereg §1.3): the wrist-force stream is shifted at the physics rate (δ rounded to the 2 ms step) *before* the
sensor's 10 ms box-car average, so a delay moves transients without smoothing them; the pose stream is linearly
interpolated on the 100 Hz record (smooth motion). Probe position and the command clock stay exact.

Writes <work>/<cond>/A-K_<shape>.npz in the E0b v2 layout (`<prim>/expected/<V|F>`, so the frozen v2 analysis loads it
unchanged), plus `<prim>/delay` (force, pose delays in s; the force delay as applied, i.e. rounded) and summary.json.

Run from the repo root:  PYTHONPATH=src:scripts .venv/bin/python scripts/p0_e0b_timing_simulate.py WORKERS [N]
  N = 12000 is the study; any other N is an engineering pilot on disjoint seeds, in its own folder.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from gt.analysis import e0b
from gt.analysis.noise import TIMING, delay_quat, delay_series
from gt.lab.runner import Runner

N = 12000
WORK = Path("reports/p0/_work/e0b_timing")
SEED_BASE = 410_000_000  # disjoint from E0b v1 (10–30 M), v2 (110–130 M, + 0 … 11,999 per stratum)
PILOT_OFFSET = 500_000  # pilots use base + 500,000 + i: disjoint from the study's base + 0 … 11,999
CONDS = ("T0", "T0n", "T1", "T2")


def rollout_fine(world, primitive: str, params: dict, objs=("obj0",)) -> tuple[e0b.Trace, np.ndarray, int]:
    """A copy of `e0b.rollout` that also returns the physics-rate wrist force and the decimation.

    f_phys[0] is the force before the first step, f_phys[s] the force after step s.
    """
    runner = Runner(world)
    sim = runner.sim
    decim = max(1, int(round(1.0 / (e0b.FRAME_HZ * sim.dt))))
    s0 = sim.step_count
    rec_t, rec_p, rec_q, rec_pr, rec_f = [], [], [], [], []
    bodies = [sim.obj_body[n] for n in objs]
    acc: list[np.ndarray] = []
    fine: list[np.ndarray] = []

    def record():
        d = sim.data
        rec_t.append((sim.step_count - s0) * sim.dt)
        rec_p.append(d.xpos[bodies].copy())
        rec_q.append(d.xquat[bodies].copy())
        rec_pr.append(sim.probe_pos())
        rec_f.append(np.mean(acc, axis=0) if acc else sim.probe_force())
        acc.clear()

    orig_step = sim.step

    def step(n: int = 1) -> None:
        for _ in range(n):
            orig_step(1)
            f = sim.probe_force()
            acc.append(f)
            fine.append(f)
            if (sim.step_count - s0) % decim == 0:
                record()

    record()
    fine.insert(0, rec_f[0])
    cmd0 = sim.probe_target()
    sim.step = step  # type: ignore[method-assign]
    it = runner.act(primitive, **params)
    sim.step = orig_step  # type: ignore[method-assign]
    cmd = np.vstack([cmd0[None], np.asarray(it.ctrl_mocap)]) if it.ctrl_mocap else cmd0[None]
    events = [((e.step - s0) * sim.dt, e.eq_name, e.active) for e in it.events]
    tr = e0b.Trace(sim.dt, np.array(rec_t), np.array(rec_p), np.array(rec_q), np.array(rec_pr), np.array(rec_f),
                   cmd, events, it.aborted, it.abort_reason)  # fmt: skip
    return tr, np.array(fine), decim


def delayed_force(f_phys: np.ndarray, decim: int, n_frames: int, q: int) -> np.ndarray:
    """100 Hz box-car samples of the physics-rate force delayed by q steps (first value held before the start)."""
    idx = np.maximum(np.arange(len(f_phys)) - q, 0)
    g = f_phys[idx]
    out = [g[0]] + [g[(k - 1) * decim + 1 : k * decim + 1].mean(0) for k in range(1, n_frames)]
    return np.array(out)


def delayed(tr: e0b.Trace, f_phys: np.ndarray, decim: int, d_force: float, d_pose: float) -> tuple[e0b.Trace, float]:
    q = int(round(d_force / tr.dt))
    tr2 = dataclasses.replace(
        tr,
        pos=delay_series(tr.t, tr.pos, d_pose),
        quat=delay_quat(tr.t, tr.quat, d_pose),
        force=delayed_force(f_phys, decim, len(tr.t), q) if q else tr.force,
    )
    return tr2, q * tr.dt


def simulate(shape: str, seed: int) -> dict:
    """As `e0b.simulate_single` (cond K, body frame, no raw), observed under T0, T0n, T1 and T2."""
    rng = np.random.default_rng(seed)
    theta = e0b.sample_theta(shape, "K", rng)
    world = e0b.single_object_world(shape, theta, rng, seed)
    o = world.object("obj0")
    half_h = o.size_m[2] if shape == "box" else (o.size_m[1] if shape == "cylinder" else o.size_m[0])
    ctx = e0b.context(world)
    out = {"theta": theta, "prims": {}}
    for prim in e0b.PRIMS:
        params = dict(e0b.PRIM_PARAMS[prim], obj="obj0")
        if prim in ("push", "strike"):
            params["direction_rad"] = 0.0
        tr, f_phys, decim = rollout_fine(world, prim, params)
        assert np.array_equal(delayed_force(f_phys, decim, len(tr.t), 0), tr.force) or len(tr.t) < 2
        ph = e0b.phases(tr, prim, params)
        obs_seed, null_seed = (int(s) for s in rng.integers(2**63, size=2))
        rec = {"aborted": tr.aborted, "reason": tr.reason, "conds": {}}
        for cond in CONDS:
            if cond in ("T0", "T0n"):
                tr_c, d = tr, (0.0, 0.0)
            else:
                df, dp = float(rng.uniform(0, TIMING[cond]["force_s"])), float(rng.uniform(0, TIMING[cond]["pose_s"]))
                tr_c, df_applied = delayed(tr, f_phys, decim, df, dp)
                d = (df_applied, dp)
            ob = e0b.observe(tr_c, "expected", np.random.default_rng(obs_seed if cond == "T0" else null_seed))
            V, F = e0b.features(prim, ob, ph, 0.0, half_h=half_h, body_frame=True)
            c = ctx + [float(tr.aborted)]
            rec["conds"][cond] = {"V": np.array(V + c), "F": np.array(V + F + c), "delay": d}
        out["prims"][prim] = rec
    return out


def job(args):
    shape, seed = args
    try:
        return simulate(shape, seed)
    except Exception as exc:  # recorded and counted, never silently dropped
        return {"error": f"{type(exc).__name__}: {exc}", "seed": seed}


def pack(shape: str, ok: list[dict], cond: str) -> dict[str, np.ndarray]:
    names = [v.name for v in e0b.variables(shape, "K")]
    out = {"T": np.array([[r["theta"][n] for n in names] for r in ok]), "T_names": np.array(names)}
    for prim in e0b.PRIMS:
        out[f"{prim}/aborted"] = np.array([r["prims"][prim]["aborted"] for r in ok])
        out[f"{prim}/delay"] = np.array([r["prims"][prim]["conds"][cond]["delay"] for r in ok])
        for s in e0b.SENSORS:
            out[f"{prim}/expected/{s}"] = np.array([r["prims"][prim]["conds"][cond][s] for r in ok], np.float32)
    return out


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    n = int(sys.argv[2]) if len(sys.argv) > 2 else N
    pilot = n != N
    work = WORK.with_name(f"e0b_timing_pilot{n}") if pilot else WORK
    for cond in CONDS:
        (work / cond).mkdir(parents=True, exist_ok=True)
    summary = {}
    with Pool(workers) as pool:
        for shape in e0b.SHAPES:
            base = SEED_BASE + 1_000_000 * e0b.SHAPES.index(shape) + (PILOT_OFFSET if pilot else 0)
            t0 = time.perf_counter()
            results = pool.map(job, [(shape, base + i) for i in range(n)], chunksize=4)
            errors = [r for r in results if "error" in r]
            if errors:  # no partial strata: a simulation error stops the study (prereg §1.6)
                raise RuntimeError(f"{shape}: {len(errors)} errors, first: {errors[0]}")
            for cond in CONDS:
                out = pack(shape, results, cond)
                assert all(np.all(np.isfinite(v)) for k, v in out.items() if v.dtype.kind == "f"), (shape, cond)
                np.savez_compressed(work / cond / f"A-K_{shape}.npz", **out)
            reasons = Counter(r["prims"][p]["reason"].split(":")[0][:12] for r in results for p in e0b.PRIMS
                              if r["prims"][p]["aborted"])  # fmt: skip
            summary[shape] = {"n_ok": len(results), "n_errors": 0, "wall_s": time.perf_counter() - t0,
                              "abort_rate": {p: float(np.mean([r["prims"][p]["aborted"] for r in results]))
                                             for p in e0b.PRIMS}, "abort_reasons": dict(reasons)}  # fmt: skip
            print(shape, json.dumps(summary[shape]), flush=True)
    (work / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
