"""Execute primitives, record a layered episode log, and replay it.

Log layers (docs/planning/19 §2.1) and who may read them:

==========  ===========================================  ==================
Layer       Content                                      Readable by
==========  ===========================================  ==================
L-spec      WorldSpec JSON (contains hidden properties)  simulator / eval
L-ckpt      full integration state + eq_data at the      simulator / eval
            start of every interaction (the state also
            reveals active constraints, i.e. relations)
L-ctrl      primitive calls + exact per-step probe        simulator / agent
            targets (float64) + equality events
L-train     20 Hz qpos/qvel (+ time)                      agent (as obs)*
L-sensor    per-step probe force during interactions      agent
==========  ===========================================  ==================

(*) In later phases agents see perceived observations, not raw qpos.

Replay levels (safeguard S3):

* :func:`render_frames` (R-VIS)     uses L-train qpos only; frames are *visual* re-renders.
* :func:`replay_continue` (R-CONT)  uses L-spec + L-ckpt + L-ctrl; must be bitwise
  identical on the same machine/build/thread settings.
* R-CF lives in ``gt.lab.counterfactual``.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field

import numpy as np

from gt.lab import primitives as P
from gt.lab.sim import Checkpoint, LabSim, runtime_info
from gt.lab.spec import WorldSpec

TRAIN_RATE_HZ = 20.0


@dataclass
class EventRecord:
    step: int
    eq_name: str
    active: bool
    eq_data_row: np.ndarray


@dataclass
class InteractionLog:
    primitive: str
    params: dict
    checkpoint: Checkpoint
    start_step: int
    end_step: int = -1
    ctrl_mocap: list = field(default_factory=list)  # float64 (3,) per step
    force: list = field(default_factory=list)  # float32 (3,) per step
    events: list = field(default_factory=list)
    aborted: bool = False
    abort_reason: str = ""


@dataclass
class EpisodeLog:
    spec_json: str
    xml_hash: str
    runtime: dict
    interactions: list = field(default_factory=list)
    train_step: list = field(default_factory=list)
    train_time: list = field(default_factory=list)
    train_qpos: list = field(default_factory=list)
    train_qvel: list = field(default_factory=list)
    final_checkpoint: Checkpoint | None = None

    # ------------------------------------------------------------- sizes
    def layer_bytes(self) -> dict[str, int]:
        """Uncompressed size of each layer as it would be stored."""
        spec = len(self.spec_json.encode()) + len(self.xml_hash)
        ckpt = sum(i.checkpoint.nbytes() for i in self.interactions)
        if self.final_checkpoint is not None:
            ckpt += self.final_checkpoint.nbytes()
        ctrl_exact = sum(len(i.ctrl_mocap) * 3 * 8 for i in self.interactions)
        calls = sum(len(json.dumps({"p": i.primitive, "a": i.params})) for i in self.interactions)
        events = sum(len(i.events) * (16 + 11 * 8) for i in self.interactions)
        nq = len(self.train_qpos[0]) if self.train_qpos else 0
        nv = len(self.train_qvel[0]) if self.train_qvel else 0
        train = len(self.train_qpos) * (nq + nv + 1) * 4
        sensor = sum(len(i.force) * 3 * 4 for i in self.interactions)
        return {
            "L-spec": spec,
            "L-ckpt": ckpt,
            "L-ctrl(exact float64 stream)": ctrl_exact,
            "L-ctrl(primitive calls)": calls + events,
            "L-train(20Hz float32)": train,
            "L-sensor(full-rate float32)": sensor,
        }

    def compressed_bytes(self) -> int:
        """Size of the whole log as a compressed .npz (measured, not estimated)."""
        buf = io.BytesIO()
        arrays = {
            "train_qpos": np.asarray(self.train_qpos, dtype=np.float32),
            "train_qvel": np.asarray(self.train_qvel, dtype=np.float32),
        }
        for k, it in enumerate(self.interactions):
            arrays[f"ck{k}"] = it.checkpoint.state
            arrays[f"ctrl{k}"] = np.asarray(it.ctrl_mocap, dtype=np.float64)
            arrays[f"force{k}"] = np.asarray(it.force, dtype=np.float32)
        np.savez_compressed(buf, **arrays)
        return buf.getbuffer().nbytes + len(self.spec_json)


class Runner:
    """Runs primitives on a :class:`LabSim` and records an :class:`EpisodeLog`."""

    def __init__(self, world: WorldSpec):
        self.sim = LabSim(world)
        self.log = EpisodeLog(world.to_json(), self.sim.xml_hash, runtime_info())
        self._decim = max(1, int(round(1.0 / (TRAIN_RATE_HZ * self.sim.dt))))
        self._record_train()

    def _record_train(self) -> None:
        d = self.sim.data
        self.log.train_step.append(self.sim.step_count)
        self.log.train_time.append(float(d.time))
        self.log.train_qpos.append(d.qpos.astype(np.float32).copy())
        self.log.train_qvel.append(d.qvel.astype(np.float32).copy())

    def act(self, primitive: str, **params) -> InteractionLog:
        sim = self.sim
        it = InteractionLog(primitive, params, sim.checkpoint(), sim.step_count)
        events: list[P.Event] = []
        fn = P.PRIMITIVES[primitive]
        kwargs = dict(params)
        if primitive in P.EVENT_PRIMITIVES:
            kwargs["events"] = events
        gen = fn(sim, **kwargs)
        n_seen = 0
        try:
            for _ in gen:
                # record events issued by the primitive for this step (with eq_data)
                while n_seen < len(events):
                    e = events[n_seen]
                    i = sim.eq_id(e.eq_name)
                    it.events.append(
                        EventRecord(e.step, e.eq_name, e.active, sim.model.eq_data[i].copy())
                    )
                    n_seen += 1
                it.ctrl_mocap.append(sim.probe_target())
                sim.step()
                f = sim.probe_force()
                it.force.append(f.astype(np.float32))
                if sim.step_count % self._decim == 0:
                    self._record_train()
                if float(np.linalg.norm(f)) > P.MAX_FORCE_N:
                    it.aborted, it.abort_reason = True, f"force {np.linalg.norm(f):.1f} N"
                    break
        except P.SafetyViolation as exc:
            it.aborted, it.abort_reason = True, f"safety: {exc}"
        finally:
            gen.close()
        if it.aborted:
            self._safe_recover(it)
        it.end_step = sim.step_count
        self.log.interactions.append(it)
        return it

    def _safe_recover(self, it: InteractionLog) -> None:
        """Release any grip and retract to safe height (recorded like any control)."""
        sim = self.sim
        for name in sim.object_names:
            i = sim.eq_id(f"grip_{name}")
            if sim.data.eq_active[i]:
                sim.set_weld_here(f"grip_{name}", False)
                it.events.append(
                    EventRecord(sim.step_count, f"grip_{name}", False, sim.model.eq_data[i].copy())
                )
        for _ in P._retract(sim):
            it.ctrl_mocap.append(sim.probe_target())
            sim.step()
            it.force.append(sim.probe_force().astype(np.float32))
            if sim.step_count % self._decim == 0:
                self._record_train()

    def finish(self) -> EpisodeLog:
        self.log.final_checkpoint = self.sim.checkpoint()
        return self.log


# ------------------------------------------------------------------ replay
def replay_continue(
    log: EpisodeLog, from_interaction: int = 0, to_interaction: int | None = None
) -> LabSim:
    """R-CONT: rebuild the model from L-spec, restore an L-ckpt, apply L-ctrl.

    Returns the simulator positioned at the end of ``to_interaction`` (inclusive;
    default: the last one). Bitwise identity with the original run is expected
    only on the same machine, MuJoCo build and thread settings.
    """
    world = WorldSpec.from_json(log.spec_json)
    sim = LabSim(world)
    if sim.xml_hash != log.xml_hash:
        raise RuntimeError("MJCF hash mismatch: generator/builder changed since logging")
    last = len(log.interactions) - 1 if to_interaction is None else to_interaction
    sim.restore(log.interactions[from_interaction].checkpoint)
    for it in log.interactions[from_interaction : last + 1]:
        if sim.step_count != it.start_step:
            raise RuntimeError("replay step mismatch")
        ev = {}
        for e in it.events:
            ev.setdefault(e.step, []).append(e)
        for k, target in enumerate(it.ctrl_mocap):
            step = it.start_step + k
            for e in ev.get(step, []):
                i = sim.eq_id(e.eq_name)
                sim.model.eq_data[i] = e.eq_data_row
                sim.data.eq_active[i] = e.active
            sim.set_probe_target(target)
            sim.step()
    return sim


def render_frames(log: EpisodeLog, camera: str = "cam_persp", width: int = 640, height: int = 360):
    """R-VIS: re-render frames from 20 Hz positions only (no dynamics)."""
    import mujoco

    world = WorldSpec.from_json(log.spec_json)
    sim = LabSim(world)
    with mujoco.Renderer(sim.model, height=height, width=width) as r:
        for q in log.train_qpos:
            sim.set_pose_state(np.asarray(q, dtype=np.float64))
            r.update_scene(sim.data, camera=camera)
            yield r.render()
