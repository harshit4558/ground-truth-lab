"""Lab tests: spec, builder, physics sanity, sensors, relations, safety, replay.

Several tests pin down MuJoCo behaviours that were verified empirically on
4.1.0 (friction combination, contact-force sign, weld relative-pose
convention) so that an upgrade that changes them fails loudly.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from gt.lab import primitives as P
from gt.lab.builder import build_mjcf, object_inertial
from gt.lab.runner import Runner, replay_continue
from gt.lab.sim import LabSim
from gt.lab.spec import ContactParams, EnvSpec, ObjectSpec, RelationSpec, WorldSpec

G = 9.81


def box(name="a", pos=(0.0, 0.0, 0.03), **kw) -> ObjectSpec:
    return ObjectSpec(name, "box", (0.03, 0.03, 0.03), pos, **kw)


def world(*objs, relations=(), env=None) -> WorldSpec:
    return WorldSpec(seed=0, objects=tuple(objs), relations=tuple(relations), env=env or EnvSpec())


# ---------------------------------------------------------------- spec/builder
def test_spec_json_roundtrip():
    w = world(
        box(com_offset_m=(0.01, 0.0, 0.0), contact=ContactParams(0.03, 0.4)),
        ObjectSpec("b", "sphere", (0.02,), (0.1, 0.0, 0.02)),
        relations=[RelationSpec("pinned", "a", anchor_m=(0.01, 0.0, 0.0))],
        env=EnvSpec(table_mu_scale=0.7, gravity_scale=0.9),
    )
    assert type(w).from_json(w.to_json()) == w


def test_build_is_deterministic_and_pair_only():
    w = world(box(), box("b", pos=(0.1, 0.0, 0.03)))
    assert build_mjcf(w) == build_mjcf(w)
    m = mujoco.MjModel.from_xml_string(build_mjcf(w))
    # no geom takes part in default collision detection: all contacts are explicit pairs
    assert np.all(m.geom_contype == 0) and np.all(m.geom_conaffinity == 0)
    assert m.npair > 0


def test_mujoco_default_friction_is_max_documented_reason_for_pairs():
    """Pins the behaviour that motivated explicit pairs (MuJoCo 4.1.0)."""
    xml = """<mujoco><worldbody><geom type='plane' size='1 1 .1' friction='.8 .005 .0001'/>
    <body pos='0 0 .049'><freejoint/><geom type='box' size='.05 .05 .05' friction='.3 .005 .0001'/>
    </body></worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    assert d.ncon > 0 and d.contact[0].friction[0] == pytest.approx(0.8)


def test_pair_friction_follows_documented_rule():
    w = world(box(mu_slide=0.4), env=EnvSpec(table_mu_scale=0.5))
    sim = LabSim(w)
    sim.step(50)
    table_contacts = [
        sim.data.contact[i]
        for i in range(sim.data.ncon)
        if {sim.data.contact[i].geom1, sim.data.contact[i].geom2}
        == {sim.obj_geom["a"], mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, "table")}
    ]
    assert table_contacts
    assert table_contacts[0].friction[0] == pytest.approx(0.4 * 0.5)


def test_inertial_com_offset_and_positive_definite():
    o = box(mass_kg=0.5, com_offset_m=(0.012, -0.005, 0.0))
    com, m, inertia = object_inertial(o)
    assert m == 0.5 and np.allclose(com, [0.012, -0.005, 0.0])
    assert np.all(np.linalg.eigvalsh(inertia) > 0)
    with pytest.raises(ValueError):
        object_inertial(box(com_offset_m=(0.025, 0.0, 0.0)))  # weight (at c/0.7) would sit outside the box


# --------------------------------------------------------------- physics sanity
def _slide_deceleration(mu: float, scale: float = 1.0) -> float:
    w = world(box(mu_slide=mu), env=EnvSpec(table_mu_scale=scale))
    sim = LabSim(w)
    sim.step(200)  # settle
    sim.data.qvel[0] = 0.5  # set object sliding along +x
    mujoco.mj_forward(sim.model, sim.data)
    sim.step(5)
    v0, t0 = sim.data.qvel[0], sim.time
    sim.step(50)
    v1, t1 = sim.data.qvel[0], sim.time
    return (v0 - v1) / (t1 - t0)


@pytest.mark.parametrize("mu", [0.2, 0.5])
def test_sliding_deceleration_close_to_mu_g(mu):
    assert _slide_deceleration(mu) == pytest.approx(mu * G, rel=0.10)


def test_table_scale_changes_deceleration():
    assert _slide_deceleration(0.5, scale=0.5) == pytest.approx(0.25 * G, rel=0.10)


# ----------------------------------------------------------------------- probe
def test_contact_force_sign_convention():
    sim = LabSim(world(box(mass_kg=0.4)))
    sim.set_probe_target(np.array([0.0, 0.0, 0.06 + 0.008 - 0.002]))
    sim.step(1500)
    fc = sim.probe_contact_force()
    assert fc[2] > 1.0  # object pushes the probe up


def test_grip_activation_does_not_jump():
    sim = LabSim(world(box(yaw_rad=0.3)))
    sim.set_probe_target(np.array([0.01, 0.005, 0.068]))
    sim.step(800)
    before = sim.object_pose("a")[0]
    sim.set_weld_here("grip_a", True)
    sim.step(5)
    assert np.linalg.norm(sim.object_pose("a")[0] - before) < 1e-3
    assert np.linalg.norm(sim.probe_force()) < 1.0


def test_wrist_sensor_reads_weight_when_lifting():
    r = Runner(world(box(mass_kg=0.4)))
    r.act("observe", seconds=0.2)
    it = r.act("lift", obj="a", height_m=0.05, hold_s=0.8)
    assert not it.aborted
    fz = np.array(it.force)[:, 2]
    # hold window: the longest run of near-constant negative force
    held = fz[fz < -1.0]
    assert np.median(held) == pytest.approx(-0.4 * G, rel=0.03)


def test_press_reaches_target_force():
    r = Runner(world(box()))
    it = r.act("press", obj="a", max_force_n=8.0)
    assert not it.aborted and np.array(it.force)[:, 2].max() == pytest.approx(8.0, abs=0.3)


# -------------------------------------------------------------------- relations
def test_attached_objects_move_together():
    a, b = box("a", pos=(0.0, 0.0, 0.03)), box("b", pos=(0.0605, 0.0, 0.03))
    r = Runner(world(a, b, relations=[RelationSpec("attached", "a", "b")]))
    pb0 = r.sim.object_pose("b")[0]
    r.act("push", obj="a", direction_rad=0.0, distance_m=0.04)
    assert np.linalg.norm(r.sim.object_pose("b")[0] - pb0) > 0.02


def test_unattached_neighbour_still_pushed_by_contact_but_separable():
    a, b = box("a", pos=(0.0, 0.0, 0.03)), box("b", pos=(0.0605, 0.0, 0.03))
    r = Runner(world(a, b))
    r.act("push", obj="b", direction_rad=0.0, distance_m=0.04)  # push b away from a
    assert np.linalg.norm(r.sim.object_pose("a")[0][:2]) < 2e-3  # a stays


def test_pinned_object_keeps_pivot_fixed():
    anchor = np.array([0.02, 0.0, 0.0])
    r = Runner(world(box(), relations=[RelationSpec("pinned", "a", anchor_m=tuple(anchor))]))

    def pivot_world():
        pos, quat = r.sim.object_pose("a")
        out = np.zeros(3)
        mujoco.mju_rotVecQuat(out, anchor, quat)
        return pos + out

    p0 = pivot_world()
    # perp of +y is -x, so offset +0.02 pushes at x = -0.02: 4 cm from the pivot at x = +0.02
    r.act("push", obj="a", direction_rad=math.pi / 2, offset_m=0.02, distance_m=0.04)
    _, q = r.sim.object_pose("a")
    yaw = 2 * math.atan2(q[3], q[0])
    assert np.linalg.norm(pivot_world() - p0) < 2e-3  # pivot did not translate
    assert abs(yaw) > 0.1  # but the object rotated about it


# ----------------------------------------------------------------------- safety
def test_safety_rejects_out_of_envelope_parameters():
    r = Runner(world(box()))
    it = r.act("drop", obj="a", height_m=0.5)
    assert it.aborted and "safety" in it.abort_reason
    it = r.act("press", obj="a", max_force_n=100.0)
    assert it.aborted


def test_lift_reports_obstruction_instead_of_pressing():
    """Lifting the base of a stack must stop at the obstruction, not press into it."""
    base = box("a", pos=(0.0, 0.0, 0.03))
    top = ObjectSpec("b", "cylinder", (0.02, 0.02), (0.0, 0.0, 0.0801), mass_kg=1.4)
    r = Runner(world(base, top))
    r.act("observe", seconds=0.3)
    it = r.act("lift", obj="a", height_m=0.05)
    assert it.aborted and "obstructed" in it.abort_reason and "b" in it.abort_reason
    assert np.abs(np.array(it.force)[:, 2]).max() < 10.0  # stopped early, did not press to the limit


def test_safety_rejects_target_outside_workspace():
    sim = LabSim(world(box()))
    with pytest.raises(P.SafetyViolation):
        list(P.move_to(sim, np.array([1.0, 0.0, 0.1]), 0.2))


# ------------------------------------------------------------------------ replay
def _episode() -> Runner:
    objs = (
        box("a", mass_kg=0.4, com_offset_m=(0.01, 0.0, 0.0)),
        ObjectSpec("b", "cylinder", (0.025, 0.03), (0.15, 0.05, 0.03), mass_kg=0.2),
        ObjectSpec("c", "sphere", (0.025,), (-0.12, -0.1, 0.025)),
    )
    r = Runner(WorldSpec(seed=1, objects=objs))
    r.act("observe", seconds=0.2)
    r.act("push", obj="a", direction_rad=0.0, distance_m=0.04)
    r.act("strike", obj="b", direction_rad=math.pi / 2, speed_mps=0.6)
    r.act("lift", obj="a", height_m=0.04)
    r.act("drop", obj="c", height_m=0.06)
    r.finish()
    return r


def test_r_cont_bitwise_from_every_checkpoint():
    r = _episode()
    log = r.log
    for k in range(len(log.interactions)):
        sim = replay_continue(log, from_interaction=k)
        assert np.array_equal(sim.checkpoint().state, log.final_checkpoint.state), k


def test_r_cont_intermediate_checkpoints_match():
    r = _episode()
    log = r.log
    for k in range(len(log.interactions) - 1):
        sim = replay_continue(log, from_interaction=k, to_interaction=k)
        assert np.array_equal(sim.checkpoint().state, log.interactions[k + 1].checkpoint.state)


def test_replay_detects_changed_builder():
    r = _episode()
    log = r.log
    log.xml_hash = "0" * 64
    with pytest.raises(RuntimeError):
        replay_continue(log)
