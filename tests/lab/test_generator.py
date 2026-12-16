"""World generator: determinism, validity, resting stability."""

from __future__ import annotations

import numpy as np
import pytest

from gt.lab.builder import object_inertial
from gt.lab.generator import OOD, TRAIN, sample_world
from gt.lab.sim import LabSim


def test_deterministic():
    assert sample_world(123) == sample_world(123)
    assert sample_world(123) != sample_world(124)


@pytest.mark.parametrize("ranges,offset", [(TRAIN, 0), (OOD, 10_000)])
def test_worlds_valid_and_within_ranges(ranges, offset):
    for seed in range(offset, offset + 40):
        w = sample_world(seed, ranges)
        assert ranges.n_objects[0] <= len(w.objects) <= ranges.n_objects[1]
        for o in w.objects:
            object_inertial(o)  # CoM feasible
            assert ranges.mass_kg[0] - 1e-9 <= o.mass_kg <= ranges.mass_kg[1] + 1e-9
            assert ranges.mu_slide[0] - 1e-9 <= o.mu_slide <= ranges.mu_slide[1] + 1e-9
            assert o.contact.timeconst_s >= 5 * w.env.timestep_s - 1e-12  # stability rule (F-04)
            if o.shape == "sphere":
                assert o.com_offset_m[0] == 0.0 and o.com_offset_m[1] == 0.0 and o.com_offset_m[2] <= 0.0


def test_generated_worlds_start_at_rest():
    """Objects in untouched worlds must not move (provisional contact settings, F-04/F-05)."""
    drifts = []
    for seed in range(40):
        w = sample_world(seed)
        sim = LabSim(w)
        p0 = {o.name: sim.object_pose(o.name)[0] for o in w.objects}
        sim.step(1000)  # 2 s
        drifts += [np.linalg.norm(sim.object_pose(o.name)[0][:2] - p0[o.name][:2]) for o in w.objects]
    assert np.quantile(drifts, 0.95) < 1e-3
    assert max(drifts) < 6e-3
