"""D-133 time-boxed investigation (pre-registered in reports/p0/d133_investigation.md §1).

Runs the fixed candidate set over the damping grid and applies the pre-registered
pass criteria and decision rule. Writes reports/p0/d133_results.json and
reports/p0/d133_results.md. Do not edit candidates or criteria after seeing results.
"""

from __future__ import annotations

import dataclasses
import json
import math
import platform
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

from gt.lab.generator import sample_world
from gt.lab.runner import Runner, replay_continue
from gt.lab.sim import LabSim
from gt.lab.spec import ContactParams, EnvSpec, ObjectSpec, WorldSpec

G = 9.81
DEFAULT_IMP = (0.9, 0.95, 0.001)
CANDIDATES = {
    "B0": dict(integrator="implicitfast", dt=0.002, tc=(0.01, 0.05), imp=DEFAULT_IMP),
    "C1": dict(integrator="RK4", dt=0.002, tc=(0.01, 0.05), imp=DEFAULT_IMP),
    "C2": dict(integrator="implicitfast", dt=0.001, tc=(0.01, 0.05), imp=DEFAULT_IMP),
    "C3": dict(integrator="RK4", dt=0.001, tc=(0.01, 0.05), imp=DEFAULT_IMP),
    "C4": dict(integrator="implicit", dt=0.002, tc=(0.01, 0.05), imp=DEFAULT_IMP),
    "C5": dict(integrator="implicitfast", dt=0.002, tc=(0.01, 0.05), imp=(0.95, 0.99, 0.0005)),
    "C6": dict(integrator="implicitfast", dt=0.002, tc=(0.02, 0.05), imp=DEFAULT_IMP),
}
DAMPING = [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]
MUS = [0.1, 0.3, 0.6, 0.8]
TCS = [0.01, 0.02, 0.05]
REST_SEEDS = range(150)
OUT = Path("reports/p0")


def env_for(cfg, base: EnvSpec | None = None) -> EnvSpec:
    base = base or EnvSpec()
    return dataclasses.replace(base, timestep_s=cfg["dt"], integrator=cfg["integrator"])


def contact_for(cfg, tc: float, dr: float) -> ContactParams:
    lo, hi = cfg["tc"]
    return ContactParams(timeconst_s=float(np.clip(tc, lo, hi)), dampratio=dr, impedance=cfg["imp"])


def apply(world: WorldSpec, cfg, dr: float) -> WorldSpec:
    objs = tuple(dataclasses.replace(o, contact=contact_for(cfg, o.contact.timeconst_s, dr)) for o in world.objects)
    return dataclasses.replace(world, objects=objs, env=env_for(cfg, world.env))


# ------------------------------------------------------------------ metrics
def m1_rest(cfg, dr):
    drifts = []
    for seed in REST_SEEDS:
        w = apply(sample_world(seed), cfg, dr)
        sim = LabSim(w)
        p0 = {o.name: sim.object_pose(o.name)[0] for o in w.objects}
        sim.step(int(round(3.0 / cfg["dt"])))
        drifts += [float(np.linalg.norm(sim.object_pose(o.name)[0][:2] - p0[o.name][:2])) for o in w.objects]
    d = np.array(drifts)
    return {"p99_mm": float(np.quantile(d, 0.99) * 1e3), "max_mm": float(d.max() * 1e3), "n": int(d.size)}


def _decel_ratio(cfg, mu, tc, dr):
    o = ObjectSpec("a", "box", (0.03, 0.03, 0.03), (-0.2, 0, 0.0301), mu_slide=mu, contact=contact_for(cfg, tc, dr))
    sim = LabSim(WorldSpec(seed=0, objects=(o,), env=env_for(cfg)))
    sim.step(int(round(0.6 / cfg["dt"])))
    sim.data.qvel[0] = 0.6
    mujoco.mj_forward(sim.model, sim.data)
    ts, vs = [], []
    for _ in range(int(1.2 / cfg["dt"])):
        sim.step()
        vx = sim.data.qvel[0]
        if vx < 0.02:
            break
        ts.append(sim.time)
        vs.append(vx)
    ts, vs = np.array(ts), np.array(vs)
    keep = (ts > ts[0] + 0.02) & (vs > 0.05)
    if keep.sum() < 5:
        return float("nan")
    return float(-np.polyfit(ts[keep], vs[keep], 1)[0] / (mu * G))


def m2_friction(cfg, dr):
    return {f"mu{mu}_tc{tc}": _decel_ratio(cfg, mu, tc, dr) - 1.0 for mu in MUS for tc in TCS}


def _drop(cfg, shape, tc, dr, h=0.08):
    size, hh = {"sphere": ((0.02,), 0.02), "box": ((0.02, 0.02, 0.02), 0.02)}[shape]
    o = ObjectSpec("a", shape, size, (0, 0, hh + h), mu_roll=0.001, contact=contact_for(cfg, tc, dr))
    sim = LabSim(WorldSpec(seed=0, objects=(o,), env=env_for(cfg)))
    sim.model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
    zs = []
    for _ in range(int(round(2.0 / cfg["dt"]))):
        sim.step()
        zs.append(sim.object_pose("a")[0][2] - hh)
    zs = np.array(zs)
    i = int(np.argmax(zs < 0.0005))
    e = math.sqrt(max(float(zs[i:].max()), 0.0) / h) if i > 0 else 0.0
    # kinetic energy of the dropped object only (probe is gravity-compensated and idle)
    v = sim.object_vel("a")
    ke = 0.5 * o.mass_kg * float(v[3:] @ v[3:])
    return e, ke


def m3_m4_restitution_energy(cfg, dr):
    out, ok = {}, True
    for shape in ("sphere", "box"):
        for tc in TCS:
            e, ke = _drop(cfg, shape, tc, dr)
            out[f"{shape}_tc{tc}"] = e
            ok = ok and e <= 1.0 and ke < 1e-6
            out[f"{shape}_tc{tc}_ke_end_J"] = ke
    return out, ok


def m5_throughput(cfg):
    w = None
    for seed in range(500):
        w = sample_world(seed)
        if len(w.objects) == 4:
            break
    sim = LabSim(apply(w, cfg, 0.5))
    n = int(round(3.0 / cfg["dt"]))
    t = time.perf_counter()
    sim.step(n)
    return 3.0 / (time.perf_counter() - t)


def m6_replay(cfg, dr):
    cp = contact_for(cfg, 0.02, dr)
    objs = (
        ObjectSpec("a", "box", (0.03, 0.03, 0.03), (0.0, 0.0, 0.0301), mass_kg=0.4, contact=cp),
        ObjectSpec("b", "cylinder", (0.025, 0.03), (0.15, 0.05, 0.0301), mass_kg=0.2, contact=cp),
        ObjectSpec("c", "sphere", (0.025,), (-0.12, -0.1, 0.0251), mu_roll=0.001, contact=cp),
    )
    r = Runner(WorldSpec(seed=1, objects=objs, env=env_for(cfg)))
    r.act("observe", seconds=0.2)
    r.act("push", obj="a", direction_rad=0.0, distance_m=0.04)
    r.act("strike", obj="b", direction_rad=math.pi / 2, speed_mps=0.6)
    r.act("lift", obj="a", height_m=0.04)
    r.act("drop", obj="c", height_m=0.06)
    r.act("press", obj="a", max_force_n=8.0)
    log = r.finish()
    aborted = [it.primitive for it in log.interactions if it.aborted]
    bitwise = all(
        np.array_equal(replay_continue(log, from_interaction=k).checkpoint().state, log.final_checkpoint.state)
        for k in range(len(log.interactions))
    )
    return {"bitwise": bitwise, "aborted_primitives": aborted}


def run_cell(args):
    name, dr = args
    cfg = CANDIDATES[name]
    t = time.perf_counter()
    res = {"candidate": name, "damping": dr, "rest": m1_rest(cfg, dr), "friction_err": m2_friction(cfg, dr)}
    res["restitution"], res["energy_ok"] = m3_m4_restitution_energy(cfg, dr)
    res["replay"] = m6_replay(cfg, dr)
    res["seconds"] = time.perf_counter() - t
    return res


def main():
    cells = [(n, dr) for n in CANDIDATES for dr in DAMPING]
    t0 = time.perf_counter()
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as pool:
        results = pool.map(run_cell, cells, chunksize=1)
    throughput = {n: m5_throughput(c) for n, c in CANDIDATES.items()}  # serial, uncontended
    baseline_fric = next(r["friction_err"] for r in results if r["candidate"] == "B0" and r["damping"] == 0.5)

    for r in results:
        rest_ok = r["rest"]["p99_mm"] <= 1.0 and r["rest"]["max_mm"] <= 6.0
        fric_ok = all(
            (not math.isnan(err)) and abs(err) <= max(0.05, abs(baseline_fric[k])) + 0.02
            for k, err in r["friction_err"].items()
        )
        thr_ok = throughput[r["candidate"]] >= 20.0
        r["pass"] = {
            "M1_rest": rest_ok,
            "M2_friction": fric_ok,
            "M4_energy": r["energy_ok"],
            "M5_throughput": thr_ok,
            "M6_replay": r["replay"]["bitwise"],
        }
        r["all_pass"] = all(r["pass"].values())

    summary = {}
    for n in CANDIDATES:
        rows = sorted((r for r in results if r["candidate"] == n), key=lambda r: r["damping"])
        passing = [r for r in rows if r["all_pass"]]
        best = passing[0] if passing else None
        summary[n] = {
            "lowest_passing_damping": best["damping"] if best else None,
            "achievable_restitution_sphere_tc0.02": best["restitution"]["sphere_tc0.02"] if best else None,
            "throughput_sim_s_per_s": throughput[n],
        }
    qualifying = {n: s for n, s in summary.items() if (s["achievable_restitution_sphere_tc0.02"] or 0) >= 0.40}
    meta = {
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "platform": platform.platform(),
        "mujoco": mujoco.__version__,
        "wall_clock_s": time.perf_counter() - t0,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "d133_results.json").write_text(
        json.dumps({"meta": meta, "summary": summary, "qualifying": qualifying, "cells": results}, indent=1)
    )
    write_markdown(results, summary, qualifying, throughput, meta)
    print(json.dumps({"summary": summary, "qualifying": list(qualifying)}, indent=1))


def write_markdown(results, summary, qualifying, throughput, meta):
    L = [
        f"Generated by `scripts/p0_d133_investigation.py` on {meta['date']} "
        f"({meta['platform']}, MuJoCo {meta['mujoco']}); "
        f"wall clock {meta['wall_clock_s'] / 60:.1f} min.",
        "",
    ]
    L += [
        "### Per-candidate summary",
        "",
        "| Candidate | Lowest damping passing all criteria | Achievable restitution (sphere, tc 0.02) "
        "| Throughput (sim s / wall s) |",
        "|---|---|---|---|",
    ]
    for n, s in summary.items():
        e = s["achievable_restitution_sphere_tc0.02"]
        L.append(
            f"| {n} | {s['lowest_passing_damping'] if s['lowest_passing_damping'] is not None else 'none'} | "
            f"{'' if e is None else f'{e:.2f}'} | {s['throughput_sim_s_per_s']:.0f} |"
        )
    L += [
        "",
        f"**Qualifying under the pre-registered rule (achievable restitution ≥ 0.40):** "
        f"{', '.join(qualifying) if qualifying else 'none'}.",
        "",
    ]
    L += [
        "### All cells",
        "",
        "| Cand. | Damping | M1 rest p99 / max (mm) | M2 worst friction error "
        "| M3 e sphere tc .01/.02/.05 | M4 energy | M6 replay | Pass |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(results, key=lambda r: (r["candidate"], r["damping"])):
        worst = max(r["friction_err"].items(), key=lambda kv: abs(kv[1]) if not math.isnan(kv[1]) else 9)
        rs = r["restitution"]
        fails = [k for k, v in r["pass"].items() if not v]
        L.append(
            f"| {r['candidate']} | {r['damping']} | {r['rest']['p99_mm']:.2f} / {r['rest']['max_mm']:.1f} | "
            f"{worst[1] * 100:+.1f}% ({worst[0]}) | "
            f"{rs['sphere_tc0.01']:.2f} / {rs['sphere_tc0.02']:.2f} / {rs['sphere_tc0.05']:.2f} | "
            f"{'ok' if r['energy_ok'] else 'FAIL'} | {'bitwise' if r['replay']['bitwise'] else 'FAIL'} | "
            f"{'PASS' if r['all_pass'] else 'fail: ' + ', '.join(fails)} |"
        )
    (OUT / "d133_results.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
