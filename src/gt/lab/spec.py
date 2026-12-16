"""World specification: the complete, serialisable description of one lab world.

A ``WorldSpec`` contains everything needed to rebuild the MuJoCo model exactly
(layer L-spec of the logging design, docs/planning/19 §2.1), including the hidden
physical properties and relations. It is therefore *ground truth*: agent-facing
code must never read it (truth isolation, docs/planning/12 §3).

Units are SI throughout. Names carry unit suffixes where ambiguous.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from typing import Literal

GENERATOR_VERSION = "p0.1"

Shape = Literal["box", "cylinder", "sphere", "capsule"]
RelationKind = Literal["attached", "pinned", "hinged"]


@dataclass(frozen=True)
class ContactParams:
    """Contact softness of an object, in MuJoCo's solref/solimp terms.

    ``timeconst_s`` mainly controls compliance (larger = softer) and ``dampratio``
    mainly controls energy loss at impact (smaller = bouncier). Both act together;
    Phase 0 study E0a calibrates their mapping to effective restitution and
    compliance (docs/planning/18 §1, ambiguity case A6).
    """

    timeconst_s: float = 0.02
    dampratio: float = 1.0
    impedance: tuple[float, float, float] = (0.9, 0.95, 0.001)


@dataclass(frozen=True)
class ObjectSpec:
    """One movable object and its hidden physical properties."""

    name: str
    shape: Shape
    size_m: tuple[float, ...]  # MuJoCo geom size convention (half-extents / radius, half-length)
    pos_m: tuple[float, float, float]
    yaw_rad: float = 0.0
    rgba: tuple[float, float, float, float] = (0.6, 0.6, 0.6, 1.0)
    appearance: str = "plain"
    # --- hidden properties -------------------------------------------------
    mass_kg: float = 0.3
    com_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mu_slide: float = 0.5
    mu_torsion: float = 0.005
    mu_roll: float = 0.0001
    contact: ContactParams = field(default_factory=ContactParams)


@dataclass(frozen=True)
class RelationSpec:
    """A hidden structural relation.

    * ``attached``: rigid weld between objects ``a`` and ``b``.
    * ``pinned``: object ``a`` is pinned to the world at ``anchor_m`` (in ``a``'s
      body frame); it can rotate about the pivot but not translate it.
    * ``hinged``: objects ``a`` and ``b`` share a point joint at ``anchor_m``
      (in ``a``'s frame).
    """

    kind: RelationKind
    a: str
    b: str | None = None
    anchor_m: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class EnvSpec:
    """Environment-level hidden physics."""

    table_mu_scale: float = 1.0  # multiplies object-table friction
    gravity_scale: float = 1.0
    timestep_s: float = 0.002
    # Simulator setting (not hidden physics), stored here so replay rebuilds the same simulator.
    integrator: str = "implicitfast"


@dataclass(frozen=True)
class WorldSpec:
    seed: int
    objects: tuple[ObjectSpec, ...]
    relations: tuple[RelationSpec, ...] = ()
    env: EnvSpec = field(default_factory=EnvSpec)
    arrangement: str = "free"
    generator_version: str = GENERATOR_VERSION

    def object(self, name: str) -> ObjectSpec:
        for o in self.objects:
            if o.name == name:
                return o
        raise KeyError(name)

    # --- serialisation -----------------------------------------------------
    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), sort_keys=True)

    @staticmethod
    def from_json(text: str) -> WorldSpec:
        d = json.loads(text)
        objects = tuple(
            ObjectSpec(
                **{
                    **o,
                    "size_m": tuple(o["size_m"]),
                    "pos_m": tuple(o["pos_m"]),
                    "rgba": tuple(o["rgba"]),
                    "com_offset_m": tuple(o["com_offset_m"]),
                    "contact": ContactParams(**{**o["contact"], "impedance": tuple(o["contact"]["impedance"])}),
                }
            )
            for o in d["objects"]
        )
        relations = tuple(RelationSpec(**{**r, "anchor_m": tuple(r["anchor_m"])}) for r in d["relations"])
        return WorldSpec(
            seed=d["seed"],
            objects=objects,
            relations=relations,
            env=EnvSpec(**d["env"]),
            arrangement=d["arrangement"],
            generator_version=d["generator_version"],
        )
