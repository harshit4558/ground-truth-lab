import math
import sys
from pathlib import Path

import numpy as np
import pytest

from gt.analysis import guess as G
from gt.analysis import validation_joint as VJ
from gt.analysis import validation_screen as VS
from gt.analysis.estimators import IDENT, JOINT, NOT_IDENT, PARTIAL
from gt.analysis.screen import SCREEN, ScreenedGuess

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))


def _data(n=4000, seed=0):
    p = VS.ScreenRegimes()
    T, Y = p.simulate(n, np.random.default_rng(seed))
    return p, T, Y


def test_block_design_closed_form():
    p = VS.ScreenRegimes()
    t = p.truth
    assert np.allclose(np.abs(t["corr"][::2]), [0.70, 0.60, 0.70, 0.64, 0.55])
    assert np.allclose(t["c"][[0, 2, 6, 8]], [0.65, 0.65, 0.72, 0.72])
    assert t["cond_c"][0] == pytest.approx(0.8215, abs=1e-4)
    assert t["cond_c"][2] == pytest.approx(0.776, abs=1e-4)
    assert t["cond_c"][4] == pytest.approx(0.70, abs=1e-9)
    assert t["cond_c"][6] == pytest.approx(0.8347, abs=1e-4)
    assert t["cond_c"][8] == pytest.approx(0.8047, abs=1e-4)
    # c(a|y,b) = 1 − (1 − c_a)(1 − ρ²) and the combination is ≥ the conditional (two-variable Gaussian)
    assert np.allclose(t["cond_c"], 1 - (1 - t["c"]) * (1 - t["corr"] ** 2))
    assert (t["c_comb"] >= t["cond_c"] - 1e-12).all()
    v = VS.verdict_screen(p)
    assert v == [JOINT, NOT_IDENT, PARTIAL, NOT_IDENT, PARTIAL, PARTIAL, JOINT, NOT_IDENT, PARTIAL, NOT_IDENT]
    acc = [VS.acceptable(p, j) for j in range(10)]
    assert acc[2] == (PARTIAL, JOINT) and acc[8] == (PARTIAL, JOINT)  # tolerance band (0.5, 0.6]
    assert acc[6] == (JOINT,) and acc[4] == (PARTIAL,)  # C4 a: partial is wrong; C3 a: JOINT is wrong
    assert all(len(acc[j]) == 1 for j in range(10) if j not in (2, 8))


def test_guard_band_verdict():
    from gt.analysis.estimators import INCONCL
    from gt.analysis.screen import guard_band, hybrid_verdict_screen

    rc = np.array([[1, 0.55, 0.1], [0.55, 1, 0.65], [0.1, 0.65, 1]])
    assert guard_band(rc, 0) and not guard_band(rc, 2)
    judges = [{"calibrated": True, "c": (0.6, 0.55, 0.7), "joint": None}] * 2
    g = (0.6, 0.55, 0.65)
    assert hybrid_verdict_screen(g, None, None, judges, guard=True) == (INCONCL, "joint possible (guard band)")
    assert hybrid_verdict_screen(g, None, None, judges, guard=False)[0] == PARTIAL
    pair = {"c": (0.9, 0.85, 0.95), "w": [0.7, 0.7]}
    assert hybrid_verdict_screen(g, pair, (0.85, 0.8, 0.9), judges, guard=True)[0] == JOINT
    assert hybrid_verdict_screen((0.8, 0.77, 0.83), None, None, judges, guard=True)[0] == IDENT
    weak = {"c": (0.76, 0.73, 0.79), "w": [0.7, 0.7]}  # screened cluster, combination not certified but may be
    assert hybrid_verdict_screen(g, weak, None, judges, guard=False) == (INCONCL, "joint possible")
    low = {"c": (0.5, 0.45, 0.55), "w": [0.7, 0.7]}  # combination clearly below 0.75: marginal verdict
    assert hybrid_verdict_screen(g, low, None, judges, guard=False)[0] == PARTIAL


def test_truth_changes_only_b4():
    """The screened truths equal D-151's except P10 B4 a. `verdict_screen` reuses the D-151 truths for round 3, so
    this holds only if no round-3 variable has an exact partner |corr| in (0.5, 0.8] with a joint-only screened truth.
    Checked per problem below: one-variable problems have no partner; P1, P5, P6 have independent posteriors; P2,
    P7, P11 are > 0.8; P8's two pairs in (0.5, 0.8] involve identifiable variables or a conditional c < 0.75."""
    import p0_e0b0_estimator_validation as EV

    for p in list(EV.problems("round3")) + [VJ.JointRegimes(), VJ.NarrowPartner()]:
        if p.categorical:
            continue
        old = [VS.acceptable_d151(p, j) for j in range(len(p.var_names))]
        new = [VS.acceptable(p, j) for j in range(len(p.var_names))]
        diff = [i for i in range(len(old)) if old[i] != new[i]]
        if p.name == "P10":
            assert diff == [6] and new[6] == (JOINT,) and new[7] == (NOT_IDENT,)
            assert all(abs(r) > 0.8 or abs(r) < 0.5 or i in (6, 7) for i, r in enumerate(p.truth["corr"]))
        else:
            assert diff == [], p.name
        if p.name == "P1":  # Q orthogonal: Aᵀ A diagonal, so the posterior covariance is diagonal
            S = np.linalg.inv(np.eye(3) + p.A.T @ p.A)
            assert np.allclose(S - np.diag(np.diag(S)), 0, atol=1e-12)
        if p.name in ("P7", "P11"):
            assert abs(p.truth["corr"]) > 0.8
        if p.name == "P8":  # round-3 exact |corr| in (0.5, 0.8]: log m–log μ_s (both identifiable) and log μ_s–log μ_T
            r = np.abs(p.truth["corr3"])  # 0.572 (μ_T: c 0.067; log μ_T | y, μ_s still needs log m: c < 0.75)
            assert 0.6 < r[0, 1] <= 0.8 and 0.5 < r[1, 2] < 0.6 and r[0, 2] < 0.5
            assert len(p.var_names) == 12 and (np.abs(p.truth["c"][5:]) < 0.05).all()  # nulls: no partners
            assert p.truth["verdict"][:2] == [IDENT, IDENT]
        if p.name in ("P4", "P9"):  # one variable: no partner
            assert len(p.var_names) == 1
        if p.name == "P2":  # s = a + b observed to 0.05 on wide uniform priors: |corr| ≈ 1, combination 0.998
            assert p.truth["c_comb"] > 0.99 and (np.asarray(p.truth["c"]) < 0.75).all()
        if p.name in ("P5", "P6"):  # one θ per feature with independent priors: the posterior factorises
            assert p.name != "P5" or "Each informative feature depends on one θ" in type(p).__doc__
            assert p.name != "P6" or ("y1 = 9.81·m1" in p.description and "y2 = 9.81·m2" in p.description)


def test_recluster_reproduces_parent_and_extends():
    p, T, Y = _data()
    n = 3000
    g8 = G.GuessTest(p.prior_var, *p.bounds, seed=3).fit(Y[:n], T[:n]).score(Y[n:], T[n:], seed=3)
    sg = ScreenedGuess(p.prior_var, *p.bounds, seed=3).fit(Y[:n], T[:n])
    s8 = sg.score(Y[n:], T[n:], seed=3)
    assert [x.tolist() if hasattr(x, "tolist") else x for x in s8.c] == [
        x.tolist() if hasattr(x, "tolist") else x for x in g8.c
    ]
    assert [None if q is None else q["c"] for q in s8.pairs] == [None if q is None else q["c"] for q in g8.pairs]
    assert sg.resid_corr.shape == (10, 10)
    s6 = sg.recluster(SCREEN).score(Y[n:], T[n:], seed=3)
    assert [x for x in s6.c] == [x for x in s8.c]  # marginal guesses unaffected
    # C1 (|ρ| 0.70) forms at the screen, not at 0.8
    assert s8.pairs[0] is None and s6.pairs[0] is not None and s6.pairs[0]["members"] == [0, 1]
    assert abs(sg.resid_corr[0, 1]) == pytest.approx(0.70, abs=0.08)


def test_screen_monotone():
    """Lowering the cut-off only adds members, so the combination's c cannot fall."""
    p, T, Y = _data(seed=1)
    n = 3000
    sg = ScreenedGuess(p.prior_var, *p.bounds, seed=1).fit(Y[:n], T[:n])
    hi = sg.recluster(0.8).score(Y[n:], T[n:], seed=1).pairs
    lo = sg.recluster(0.3).score(Y[n:], T[n:], seed=1).pairs
    for a, b in zip(hi, lo, strict=True):
        if a is not None:
            assert b is not None and set(a["members"]) <= set(b["members"])
            assert b["c"][0] >= a["c"][0] - 1e-9


def test_block_weights_roundtrip():
    wa, wb = VS.block_weights(0.7, 0.65)
    s = VS.SIGMA**2 + wa**2 + wb**2
    rho = (wa * wb / s) / math.sqrt((1 - wa**2 / s) * (1 - wb**2 / s))
    assert rho == pytest.approx(0.7)


def test_reanalysis_maps_member_indices_to_names():
    """Deviation 2 regression: frozen files store pair members as names, the screen code as indices."""
    import p0_joint_screen_reanalyse as RA

    names = ["log_m", "log_mu_s", "zeta"]
    assert RA._members_as_names({"members": [0, 1], "c": [0.9, 0.8, 0.95]}, names)["members"] == names[:2]
    assert RA._members_as_names({"members": ["log_m", "zeta"]}, names)["members"] == ["log_m", "zeta"]
    assert RA._members_as_names(None, names) is None
