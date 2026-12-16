"""Simulation wrapper: model/data, sensors, full-state checkpoints, interventions.

Replay levels (safeguard S3, docs/planning/19 §9):

* **R-VIS** visual re-rendering needs only generalised positions (``qpos``);
  see :meth:`LabSim.set_pose_state`.
* **R-CONT** restore-and-continue needs the full integration state
  (``mjSTATE_INTEGRATION``: time, qpos, qvel, activations, warm-start, controls,
  mocap, equality activity, applied forces, ...) **plus** the model fields we
  modify at run time (``eq_data`` for grip welds). Both are captured by
  :meth:`LabSim.checkpoint`.
* **R-CF** counterfactual replay = R-CONT + a structure-preserving intervention
  (``gt.lab.interventions``) + perturbed runs.
"""

from __future__ import annotations

import platform
from dataclasses import dataclass

import mujoco
import numpy as np

from gt.lab.builder import build_mjcf, mjcf_hash
from gt.lab.spec import WorldSpec

STATE_INTEGRATION = mujoco.mjtState.mjSTATE_INTEGRATION


@dataclass
class Checkpoint:
    """Everything needed for R-CONT from this instant (on the same build)."""

    step: int
    state: np.ndarray  # mjSTATE_INTEGRATION vector
    eq_data: np.ndarray  # model eq_data (grip welds' relative poses change at run time)

    def nbytes(self) -> int:
        return int(self.state.nbytes + self.eq_data.nbytes)


def runtime_info() -> dict:
    return {
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }


class LabSim:
    """A compiled lab world. Agent-facing code must not access ``self.world``."""

    def __init__(self, world: WorldSpec):
        self.world = world
        self.xml = build_mjcf(world)
        self.xml_hash = mjcf_hash(self.xml)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.step_count = 0
        m = self.model
        self.object_names = [o.name for o in world.objects]
        self.probe_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "probe_tip")
        self.mocap_id = int(m.body("probe_target").mocapid[0])
        self.obj_geom = {
            n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{n}_geom")
            for n in self.object_names
        }
        self.geom_to_obj = {g: n for n, g in self.obj_geom.items()}
        self.obj_body = {n: m.body(n).id for n in self.object_names}
        mujoco.mj_forward(m, self.data)
        self._f6 = np.zeros(6)
        self._drive_eq = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, "probe_drive")
        self._drive_rows: list[int] = []
        self._drive_rows_step = -1

    # ---------------------------------------------------------------- stepping
    def step(self, n: int = 1) -> None:
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)
        self.step_count += n

    @property
    def dt(self) -> float:
        return float(self.model.opt.timestep)

    @property
    def time(self) -> float:
        return float(self.data.time)

    # ----------------------------------------------------------------- probe
    def set_probe_target(self, pos: np.ndarray) -> None:
        self.data.mocap_pos[self.mocap_id] = pos

    def probe_target(self) -> np.ndarray:
        return self.data.mocap_pos[self.mocap_id].copy()

    def probe_pos(self) -> np.ndarray:
        return self.data.geom_xpos[self.probe_geom].copy()

    def probe_force(self) -> np.ndarray:
        """Wrist force sensor (world frame, N): the load the environment puts on the probe.

        Measured as the negated translational force in the ``probe_drive`` weld
        that connects the probe to its mocap target, so it includes contact
        forces *and* loads carried through a grip (e.g. a lifted object's
        weight), like a real wrist F/T sensor. Positive z = environment pushes
        the probe up (e.g. pressing); negative z = load hangs from the probe.
        Verified empirically: holding a 0.4 kg object reads -3.924 N in z.
        """
        d = self.data
        if self._drive_rows_step != self.step_count:
            self._drive_rows = [
                r
                for r in range(d.nefc)
                if d.efc_type[r] == mujoco.mjtConstraint.mjCNSTR_EQUALITY
                and d.efc_id[r] == self._drive_eq
            ]
            self._drive_rows_step = self.step_count
        if len(self._drive_rows) < 3:
            return np.zeros(3)
        return -d.efc_force[self._drive_rows[:3]].copy()

    def probe_wrist_torque(self) -> np.ndarray:
        """Torque part of the wrist sensor (world frame, N·m), same sign convention."""
        self.probe_force()  # refresh row cache
        if len(self._drive_rows) < 6:
            return np.zeros(3)
        return -self.data.efc_force[self._drive_rows[3:6]].copy()

    def probe_contact_force(self) -> np.ndarray:
        """Contact-only force (world frame, N) exerted ON the probe tip.

        MuJoCo's ``mj_contactForce`` rotated by the contact frame gives the force
        geom1 exerts on geom2 (verified empirically, 2026-12-16).
        """
        total = np.zeros(3)
        d = self.data
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 == self.probe_geom or c.geom2 == self.probe_geom:
                mujoco.mj_contactForce(self.model, d, i, self._f6)
                f_on_geom2 = c.frame.reshape(3, 3).T @ self._f6[:3]
                total += -f_on_geom2 if c.geom1 == self.probe_geom else f_on_geom2
        return total

    def probe_touching(self) -> set[str]:
        out = set()
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if c.geom1 == self.probe_geom and c.geom2 in self.geom_to_obj:
                out.add(self.geom_to_obj[c.geom2])
            elif c.geom2 == self.probe_geom and c.geom1 in self.geom_to_obj:
                out.add(self.geom_to_obj[c.geom1])
        return out

    # ------------------------------------------------------------- equality
    def eq_id(self, name: str) -> int:
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, name)

    def set_weld_here(self, name: str, active: bool) -> None:
        """Activate a weld holding the two bodies at their *current* relative pose.

        Weld ``eq_data`` layout: anchor(3), relpos(3), relquat(4), torquescale(1).
        The relative pose is **body2's pose expressed in body1's frame** (verified
        empirically on MuJoCo 4.1.0: the opposite convention produced a ~49 N
        jump on activation, this one zero; see tests/lab/test_sim.py).
        """
        m, d = self.model, self.data
        i = self.eq_id(name)
        if active:
            b1, b2 = m.eq_obj1id[i], m.eq_obj2id[i]
            p1, q1 = d.xpos[b1], d.xquat[b1]
            p2, q2 = d.xpos[b2], d.xquat[b2]
            q1inv = np.zeros(4)
            mujoco.mju_negQuat(q1inv, q1)
            relpos = np.zeros(3)
            mujoco.mju_rotVecQuat(relpos, p2 - p1, q1inv)
            relquat = np.zeros(4)
            mujoco.mju_mulQuat(relquat, q1inv, q2)
            m.eq_data[i, 0:3] = 0.0
            m.eq_data[i, 3:6] = relpos
            m.eq_data[i, 6:10] = relquat
            m.eq_data[i, 10] = 1.0
        d.eq_active[i] = active

    # ----------------------------------------------------------- checkpoints
    def checkpoint(self) -> Checkpoint:
        n = mujoco.mj_stateSize(self.model, STATE_INTEGRATION)
        s = np.empty(n)
        mujoco.mj_getState(self.model, self.data, s, STATE_INTEGRATION)
        return Checkpoint(self.step_count, s, self.model.eq_data.copy())

    def restore(self, ck: Checkpoint) -> None:
        self.model.eq_data[:] = ck.eq_data
        mujoco.mj_setState(self.model, self.data, ck.state, STATE_INTEGRATION)
        mujoco.mj_forward(self.model, self.data)
        self.step_count = ck.step
        self._drive_rows_step = -1

    def set_pose_state(self, qpos: np.ndarray) -> None:
        """R-VIS: set positions only and recompute kinematics (for rendering)."""
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)

    # ----------------------------------------------------------- observables
    def object_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        b = self.obj_body[name]
        return self.data.xpos[b].copy(), self.data.xquat[b].copy()

    def object_vel(self, name: str) -> np.ndarray:
        """6-D velocity (angular, linear) of the object body in world frame."""
        v = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.obj_body[name], v, 0
        )
        return v

    def contact_pairs(self) -> list[tuple[str, str, float]]:
        """(geom name 1, geom name 2, normal force N) for all active contacts."""
        out = []
        m, d = self.model, self.data
        for i in range(d.ncon):
            c = d.contact[i]
            mujoco.mj_contactForce(m, d, i, self._f6)
            out.append(
                (
                    mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1),
                    mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2),
                    float(self._f6[0]),
                )
            )
        return out

    def support_graph(self, min_force_n: float = 1e-3) -> list[tuple[str, str]]:
        """Directed edges (supporter, supported) between objects/static geoms.

        A contact whose normal is mostly vertical carries weight from the upper
        body to the lower one; the lower one is the supporter.
        """
        edges = set()
        m, d = self.model, self.data
        for i in range(d.ncon):
            c = d.contact[i]
            mujoco.mj_contactForce(m, d, i, self._f6)
            if self._f6[0] < min_force_n:
                continue
            nz = c.frame[2]  # z-component of the normal (geom1 -> geom2)
            if abs(nz) < 0.7:
                continue
            g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1)
            g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2)
            n1, n2 = _strip(g1), _strip(g2)
            # normal points from geom1 to geom2; if it points up, geom1 is below.
            edges.add((n1, n2) if nz > 0 else (n2, n1))
        return sorted(edges)


def _strip(geom_name: str) -> str:
    return geom_name[: -len("_geom")] if geom_name.endswith("_geom") else geom_name
