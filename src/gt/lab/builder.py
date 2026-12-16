"""Build a MuJoCo MJCF model from a ``WorldSpec``.

Design decisions implemented here (docs/planning/18 §1, 19 §2.1, D-133 pending):

* **Explicit contact pairs only.** MuJoCo by default combines two geoms' friction
  by taking the element-wise maximum, or uses the higher-``priority`` geom's
  value (verified empirically on MuJoCo 4.1.0, 2026-12-16). Neither gives
  independent control of object friction and environment (table) friction. All
  geoms therefore have ``contype=conaffinity=0``, and every allowed contact is
  declared as a ``<pair>`` with parameters computed by :func:`pair_params`.
* **Hidden centre of mass.** An object is modelled as a uniform body plus an
  internal point weight. Mass ``m`` and CoM offset ``c`` are the hidden
  properties; the weight carries a fixed fraction of the mass, and the full
  inertia tensor about the CoM is computed exactly from that decomposition.
* **Structure-preserving relations.** Every relation a counterfactual might
  add or cut is pre-declared as an equality constraint and only toggled
  (``eq_active``), so logged states stay valid for the model (S3, R-CF).
* **Probe.** A light, gravity-compensated body is welded softly to a mocap
  target. Moving the mocap target drives the probe; contact forces on the
  probe tip are the force/torque "sensor" (computed in ``gt.lab.sensors``).
"""

from __future__ import annotations

import hashlib
import itertools
import math
from dataclasses import dataclass

import numpy as np

from gt.lab.spec import ContactParams, ObjectSpec, WorldSpec

# Lab geometry (metres). The table top is the plane z = 0.
TABLE_HALF_M = 0.35
WALL_HEIGHT_M = 0.03
WEIGHT_FRACTION = 0.5  # fraction of mass in the internal point weight when CoM is offset
PROBE_RADIUS_M = 0.008
PROBE_MASS_KG = 0.05
PROBE_MU = 0.5  # known instrument property (probe-object friction)
TABLE_BASE_MU = 1.0  # objects' mu_slide is defined against a table with scale 1

# Fixtures: name -> (pos, size(half extents), euler) ; all static, all contactable.
FIXTURES: dict[
    str, tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
] = {
    "scale_plate": ((0.22, 0.22, 0.002), (0.06, 0.06, 0.002), (0.0, 0.0, 0.0)),
    "ledge": ((-0.24, 0.22, 0.02), (0.08, 0.06, 0.02), (0.0, 0.0, 0.0)),
    "ramp": ((0.22, -0.22, 0.015), (0.08, 0.06, 0.004), (0.0, 0.25, 0.0)),
}


@dataclass(frozen=True)
class PairParams:
    friction: tuple[float, float, float, float, float]
    condim: int
    solref: tuple[float, float]
    solimp: tuple[float, float, float]


def _fmt(v) -> str:
    return " ".join(f"{float(x):.6g}" for x in np.atleast_1d(v))


def is_round(o: ObjectSpec) -> bool:
    return o.shape in ("sphere", "cylinder", "capsule")


def uniform_inertia(o: ObjectSpec, mass_kg: float) -> np.ndarray:
    """Inertia tensor (3x3) of the uniform shape about its geometric centre."""
    s = o.size_m
    if o.shape == "box":
        a, b, c = s
        d = np.array([b * b + c * c, a * a + c * c, a * a + b * b]) * mass_kg / 3.0
    elif o.shape == "cylinder":
        r, h = s[0], s[1]
        ixx = mass_kg * (3 * r * r + 4 * h * h) / 12.0
        d = np.array([ixx, ixx, mass_kg * r * r / 2.0])
    elif o.shape == "sphere":
        d = np.full(3, 0.4 * mass_kg * s[0] ** 2)
    elif o.shape == "capsule":
        # Approximation: cylinder of half-length h + r/2 (documented).
        r, h = s[0], s[1] + s[0] / 2.0
        ixx = mass_kg * (3 * r * r + 4 * h * h) / 12.0
        d = np.array([ixx, ixx, mass_kg * r * r / 2.0])
    else:  # pragma: no cover
        raise ValueError(o.shape)
    return np.diag(d)


def _half_extent(o: ObjectSpec) -> np.ndarray:
    s = o.size_m
    if o.shape == "box":
        return np.array(s[:3])
    if o.shape == "sphere":
        return np.full(3, s[0] / math.sqrt(3))  # inscribed cube
    r, h = s[0], s[1]
    return np.array([r / math.sqrt(2), r / math.sqrt(2), h])


def object_inertial(o: ObjectSpec) -> tuple[np.ndarray, float, np.ndarray]:
    """Return (com_pos, mass, full inertia about CoM) for an object.

    The object is a uniform body of mass (1-w)m plus a point weight w·m at
    p = c / w, so that the overall CoM is c. With c = 0 the object is uniform.
    """
    m = o.mass_kg
    c = np.array(o.com_offset_m, dtype=float)
    if np.allclose(c, 0.0):
        return c, m, uniform_inertia(o, m)
    w = WEIGHT_FRACTION
    p = c / w
    if np.any(np.abs(p) > _half_extent(o) + 1e-9):
        raise ValueError(f"{o.name}: CoM offset {c} needs weight outside the object")
    mb, mw = (1 - w) * m, w * m
    eye = np.eye(3)
    i_body = uniform_inertia(o, mb) + mb * (c @ c * eye - np.outer(c, c))
    d = p - c
    i_weight = mw * (d @ d * eye - np.outer(d, d))
    return c, m, i_body + i_weight


def pair_params(
    a: ObjectSpec | None, b: ObjectSpec | None, world: WorldSpec, kind: str
) -> PairParams:
    """Contact parameters for a declared pair (our documented mixing rule).

    * object-table/fixture: mu = mu_obj * table_mu_scale; object's contact params.
    * object-object: mu = sqrt(mu_a * mu_b); softer timeconst (max), mean dampratio.
    * probe-object: mu = PROBE_MU; object's contact params.
    """
    assert a is not None
    roll = is_round(a) or (b is not None and is_round(b))
    condim = 6 if roll else 4
    if kind == "static":
        mu = a.mu_slide * world.env.table_mu_scale * TABLE_BASE_MU
        cp = a.contact
        tors, rol = a.mu_torsion, a.mu_roll
    elif kind == "object":
        assert b is not None
        mu = math.sqrt(a.mu_slide * b.mu_slide)
        cp = ContactParams(
            timeconst_s=max(a.contact.timeconst_s, b.contact.timeconst_s),
            dampratio=0.5 * (a.contact.dampratio + b.contact.dampratio),
            impedance=a.contact.impedance,
        )
        tors = math.sqrt(a.mu_torsion * b.mu_torsion)
        rol = math.sqrt(a.mu_roll * b.mu_roll)
    elif kind == "probe":
        mu, cp, tors, rol = PROBE_MU, a.contact, a.mu_torsion, a.mu_roll
    else:  # pragma: no cover
        raise ValueError(kind)
    return PairParams(
        friction=(mu, mu, tors, rol, rol),
        condim=condim,
        solref=(cp.timeconst_s, cp.dampratio),
        solimp=cp.impedance,
    )


def _geom_xml(o: ObjectSpec) -> str:
    s = o.size_m
    if o.shape == "box":
        size = _fmt(s[:3])
    elif o.shape == "sphere":
        size = _fmt(s[:1])
    else:
        size = _fmt(s[:2])
    return (
        f'<geom name="{o.name}_geom" type="{o.shape}" size="{size}" rgba="{_fmt(o.rgba)}" '
        f'contype="0" conaffinity="0" group="1"/>'
    )


def build_mjcf(world: WorldSpec) -> str:
    """Return the MJCF XML string for ``world`` (deterministic)."""
    env = world.env
    g = 9.81 * env.gravity_scale
    objs = world.objects
    lines: list[str] = []
    a = lines.append
    a('<mujoco model="ground_truth_lab">')
    a('  <compiler angle="radian" autolimits="true"/>')
    a(
        f'  <option timestep="{env.timestep_s:.6g}" gravity="0 0 {-g:.6g}" '
        'integrator="implicitfast" cone="elliptic"/>'
    )
    a('  <visual><global offwidth="1280" offheight="720"/><quality shadowsize="4096"/></visual>')
    a("  <asset>")
    a(
        '    <texture name="grid" type="2d" builtin="checker" rgb1=".86 .84 .80" '
        'rgb2=".80 .78 .74" width="256" height="256"/>'
    )
    a('    <material name="table" texture="grid" texrepeat="6 6" reflectance="0.05"/>')
    a(
        '    <texture name="sky" type="skybox" builtin="gradient" rgb1=".96 .96 .96" '
        'rgb2=".75 .78 .82" width="256" height="256"/>'
    )
    a("  </asset>")
    a("  <worldbody>")
    a('    <light pos="0.3 -0.3 1.2" dir="-0.25 0.25 -1" diffuse=".8 .8 .8" castshadow="true"/>')
    a('    <light pos="-0.4 0.4 1.0" dir="0.3 -0.3 -1" diffuse=".35 .35 .35" castshadow="false"/>')
    a('    <camera name="cam_top" pos="0 0 1.05" xyaxes="1 0 0 0 1 0" fovy="45"/>')
    a(
        '    <camera name="cam_persp" pos="0.62 -0.62 0.55" xyaxes="0.707 0.707 0 -0.36 0.36 0.86" fovy="45"/>'
    )
    t = TABLE_HALF_M
    a(
        f'    <geom name="table" type="box" pos="0 0 -0.01" size="{t} {t} 0.01" material="table" '
        'contype="0" conaffinity="0"/>'
    )
    walls = {
        "wall_n": ((0, t + 0.01, WALL_HEIGHT_M / 2), (t + 0.02, 0.01, WALL_HEIGHT_M / 2)),
        "wall_s": ((0, -t - 0.01, WALL_HEIGHT_M / 2), (t + 0.02, 0.01, WALL_HEIGHT_M / 2)),
        "wall_e": ((t + 0.01, 0, WALL_HEIGHT_M / 2), (0.01, t, WALL_HEIGHT_M / 2)),
        "wall_w": ((-t - 0.01, 0, WALL_HEIGHT_M / 2), (0.01, t, WALL_HEIGHT_M / 2)),
    }
    for name, (pos, size) in walls.items():
        a(
            f'    <geom name="{name}" type="box" pos="{_fmt(pos)}" size="{_fmt(size)}" '
            'rgba=".55 .52 .48 1" contype="0" conaffinity="0"/>'
        )
    fixture_rgba = {"scale_plate": ".35 .45 .55 1", "ledge": ".5 .45 .4 1", "ramp": ".45 .5 .4 1"}
    for name, (pos, size, euler) in FIXTURES.items():
        a(f'    <body name="{name}" pos="{_fmt(pos)}" euler="{_fmt(euler)}">')
        a(
            f'      <geom name="{name}" type="box" size="{_fmt(size)}" rgba="{fixture_rgba[name]}" '
            'contype="0" conaffinity="0"/>'
        )
        if name == "scale_plate":
            a('      <site name="scale_site" pos="0 0 0" size="0.005"/>')
        a("    </body>")

    for o in objs:
        com, m, inertia = object_inertial(o)
        full = (
            inertia[0, 0],
            inertia[1, 1],
            inertia[2, 2],
            inertia[0, 1],
            inertia[0, 2],
            inertia[1, 2],
        )
        a(f'    <body name="{o.name}" pos="{_fmt(o.pos_m)}" euler="0 0 {o.yaw_rad:.6g}">')
        a(f'      <freejoint name="{o.name}_free"/>')
        a(f'      <inertial pos="{_fmt(com)}" mass="{m:.6g}" fullinertia="{_fmt(full)}"/>')
        a(f"      {_geom_xml(o)}")
        a("    </body>")

    # Probe: mocap target + compliant, gravity-compensated tip body.
    a('    <body name="probe_target" mocap="true" pos="0 0 0.25">')
    a('      <geom type="sphere" size="0.004" rgba="0 0 0 0" contype="0" conaffinity="0"/>')
    a("    </body>")
    a('    <body name="probe" pos="0 0 0.25" gravcomp="1">')
    a('      <freejoint name="probe_free"/>')
    a(
        f'      <geom name="probe_tip" type="sphere" size="{PROBE_RADIUS_M}" mass="{PROBE_MASS_KG}" '
        'rgba=".85 .25 .2 1" contype="0" conaffinity="0"/>'
    )
    a(
        '      <geom name="probe_shaft" type="capsule" fromto="0 0 0.01 0 0 0.12" size="0.004" '
        'mass="0.001" rgba=".3 .3 .32 1" contype="0" conaffinity="0"/>'
    )
    a("    </body>")
    a("  </worldbody>")

    # Contact pairs.
    a("  <contact>")
    statics = ["table", *walls.keys(), *FIXTURES.keys()]
    for o in objs:
        for sg in statics:
            p = pair_params(o, None, world, "static")
            a(_pair_xml(f"{o.name}_geom", sg, p))
    for oa, ob in itertools.combinations(objs, 2):
        p = pair_params(oa, ob, world, "object")
        a(_pair_xml(f"{oa.name}_geom", f"{ob.name}_geom", p))
    for o in objs:
        p = pair_params(o, None, world, "probe")
        a(_pair_xml("probe_tip", f"{o.name}_geom", p))
    a(
        '    <pair geom1="probe_tip" geom2="table" condim="3" friction="0.3 0.3 0.005 0.0001 0.0001"/>'
    )
    a("  </contact>")

    # Equality constraints: probe drive, suction (per object), relations.
    a("  <equality>")
    a('    <weld name="probe_drive" body1="probe" body2="probe_target" solref="0.005 1"/>')
    for o in objs:
        a(
            f'    <weld name="grip_{o.name}" body1="probe" body2="{o.name}" active="false" solref="0.005 1"/>'
        )
    true_attached = {
        frozenset((r.a, r.b)) for r in world.relations if r.kind == "attached" and r.b is not None
    }
    for oa, ob in itertools.combinations(objs, 2):
        active = "true" if frozenset((oa.name, ob.name)) in true_attached else "false"
        a(
            f'    <weld name="attach_{oa.name}_{ob.name}" body1="{oa.name}" body2="{ob.name}" '
            f'active="{active}" solref="0.004 1"/>'
        )
    for i, r in enumerate(world.relations):
        if r.kind == "pinned":
            a(
                f'    <connect name="pin_{r.a}_{i}" body1="{r.a}" anchor="{_fmt(r.anchor_m)}" solref="0.004 1"/>'
            )
        elif r.kind == "hinged":
            a(
                f'    <connect name="hinge_{r.a}_{r.b}_{i}" body1="{r.a}" body2="{r.b}" '
                f'anchor="{_fmt(r.anchor_m)}" solref="0.004 1"/>'
            )
    a("  </equality>")
    a("</mujoco>")
    return "\n".join(lines) + "\n"


def _pair_xml(g1: str, g2: str, p: PairParams) -> str:
    return (
        f'    <pair geom1="{g1}" geom2="{g2}" condim="{p.condim}" friction="{_fmt(p.friction)}" '
        f'solref="{_fmt(p.solref)}" solimp="{_fmt(p.solimp)}"/>'
    )


def mjcf_hash(xml: str) -> str:
    return hashlib.sha256(xml.encode()).hexdigest()
