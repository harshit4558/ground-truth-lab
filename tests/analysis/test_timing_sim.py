"""E0b-T simulation: the physics-rate force path reproduces the frozen rollout, and a delay moves force transients
without smoothing them (pre-freeze review finding 1)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import p0_e0b_timing_simulate as TS  # noqa: E402

from gt.analysis import e0b  # noqa: E402


def _world(seed=410_000_005, shape="box"):
    rng = np.random.default_rng(seed)
    theta = e0b.sample_theta(shape, "K", rng)
    return e0b.single_object_world(shape, theta, rng, seed)


def _params(prim):
    p = dict(e0b.PRIM_PARAMS[prim], obj="obj0")
    if prim in ("push", "strike"):
        p["direction_rad"] = 0.0
    return p


def test_rollout_fine_is_bit_identical_to_frozen_rollout():
    for shape, prim in [(s, p) for s in e0b.SHAPES for p in e0b.PRIMS]:
        w = _world(shape=shape)
        ref = e0b.rollout(w, prim, _params(prim))
        tr, f_phys, decim = TS.rollout_fine(w, prim, _params(prim))
        for k in ("t", "pos", "quat", "probe", "force", "cmd"):
            assert np.array_equal(getattr(ref, k), getattr(tr, k)), (shape, prim, k)
        assert ref.events == tr.events and ref.aborted == tr.aborted
        assert np.array_equal(TS.delayed_force(f_phys, decim, len(tr.t), 0), tr.force)


def test_force_delay_keeps_strike_peak_and_impulse():
    tr, f_phys, decim = TS.rollout_fine(_world(), "strike", _params("strike"))
    peak0 = np.abs(tr.force[:, 0]).max()
    imp0 = tr.force[:, 0].sum()
    for d in (0.003, 0.005, 0.007, 0.010):
        tr2, d_applied = TS.delayed(tr, f_phys, decim, d, 0.0)
        assert abs(d_applied - d) <= tr.dt / 2 + 1e-12
        f = tr2.force[:, 0]
        # a 2 ms-quantised shift re-bins the 10 ms box-car: the peak changes by at most a re-binning, not a blur
        assert np.abs(f).max() >= 0.75 * peak0, (d, np.abs(f).max(), peak0)
        assert abs(f.sum() - imp0) <= 0.02 * abs(imp0) + 1e-6  # impulse preserved (only the record end can differ)
        k0, k1 = np.argmax(np.abs(tr.force[:, 0])), np.argmax(np.abs(f))
        assert 0 <= k1 - k0 <= 1  # the transient moves later by at most one frame


def test_pose_delay_only_changes_pose():
    tr, f_phys, decim = TS.rollout_fine(_world(), "push", _params("push"))
    tr2, _ = TS.delayed(tr, f_phys, decim, 0.0, 0.05)
    assert np.array_equal(tr2.force, tr.force) and np.array_equal(tr2.probe, tr.probe)
    assert not np.array_equal(tr2.pos, tr.pos)
