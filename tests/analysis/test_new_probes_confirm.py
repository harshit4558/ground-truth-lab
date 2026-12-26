"""Verdict logic of the E0c-N confirmatory analysis (pre-registration §1.4), on synthetic scores."""

import sys
from pathlib import Path

import numpy as np
import pytest

from gt.analysis import e0b

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
import p0_new_probes_confirm as C  # noqa: E402


def _verdict(*changes):
    """All-good results, then changes (shape, set, key, value); key is a property or 'gate'."""
    rng, R = np.random.default_rng(0), {}
    for sh in e0b.SHAPES:
        names = [v.name for v in e0b.variables(sh, "G")]
        for s in C.SETS:
            if sh == "box" and "rock" in s:
                continue
            g = {n: [0.9, 0.85, 0.95] for n in names}
            if s in ("own", "own+torque"):
                g["log_mu_T"] = [0.03, -0.03, 0.09]
            se = {n: rng.exponential(0.05 if "rock" in s else 0.1, 600) for n in names}
            R[sh, s] = {"shape": sh, "set": s, "gate": True, "g": g, "se": se}
    for sh, s, key, val in changes:
        if key == "gate":
            R[sh, s]["gate"] = val
        else:
            R[sh, s]["g"][key] = val
    return C.verdicts(list(R.values()))


def test_all_good_passes():
    v = _verdict()
    assert v["primary"] == {"outcome": "PASS", "not_shown": []} and v["control_ok"]
    assert all(h["shown"] for h in v["headline"].values()) and v["rock"]["sphere | log_mu_r"]["helps"]


@pytest.mark.parametrize("gate", [True, False])
def test_a_leak_voids_the_study_even_if_the_gate_failed(gate):
    v = _verdict(("box", "own", "log_mu_T", [0.2, 0.1, 0.3]), ("box", "own", "gate", gate))
    assert v["primary"]["outcome"] == "VOID" and not v["control_ok"]


def test_gate_and_bar():
    v = _verdict(("cylinder", "own", "gate", False))
    assert v["primary"] == {"outcome": "FAIL", "not_shown": ["C3 rolling | cylinder | log_mu_r"]}
    assert not v["control_ok"] and not v["rock"]["cylinder | log_mu_r"]["helps"]
    assert _verdict(("sphere", "own+puck", "log_g", [0.8, 0.74, 0.85]))["primary"]["outcome"] == "FAIL"
    v = _verdict(("sphere", "own+puck", "log_g", [0.8, 0.76, 0.85]))
    assert v["primary"]["outcome"] == "PASS" and v["claims"]["C1 puck | sphere | log_g"]["near_bar"]


def test_headline_is_separate_from_the_primary_outcome():
    v = _verdict(("box", "full", "zeta", [0.7, 0.6, 0.8]))
    assert v["primary"]["outcome"] == "PASS" and not v["headline"]["box"]["shown"]
