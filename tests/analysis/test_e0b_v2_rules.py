"""E0b v2 verdict additions: the 0.65 margin on hybrid "partial" and the sentinel canary (pre-registration §1.2-1.3)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import p0_e0b_v2_analyse as V2  # noqa: E402

from gt.analysis import estimators as E  # noqa: E402


def _g(lo, est=None, hi=None):
    return {"g": [est if est is not None else lo + 0.03, lo, hi if hi is not None else lo + 0.06], "pair": None}


def _j(u, cal=True):
    return {"calibrated_effective": cal, "c": [u - 0.1, u - 0.2, u], "joint": None}


def test_partial_needs_u_below_065():
    assert V2.hybrid(_g(0.4), [_j(0.6)])[0] == E.PARTIAL
    assert V2.hybrid(_g(0.4), [_j(0.7)]) == (E.INCONCL, "near-threshold")  # would be partial in round 3
    assert V2.hybrid(_g(0.4), [_j(0.6), _j(0.66, cal=False)]) == (E.INCONCL, "near-threshold")  # all judges count


def test_identifiable_unaffected_by_margin():
    assert V2.hybrid(_g(0.8), [_j(0.99, cal=False)])[0] == E.IDENT


def test_sentinel_canary():
    ok = {
        "s_pos": (_g(0.85), [_j(0.99)]),
        "s_null": (_g(-0.05, hi=0.03), [_j(0.1)]),
        "s_unull": (_g(-0.05, hi=0.03), [_j(0.1)]),
        "s_mid": (_g(0.7), [_j(0.9)]),  # inconclusive is fine
    }

    def run(entries):
        by = {"GUESS": {"vars": {n: e[0] for n, e in entries.items()}}}
        return V2.fit_sentinel_ok(by, lambda n: entries[n][1])

    assert run(ok)
    bad = dict(ok, s_mid=(_g(0.5), [_j(0.6)]))  # wrong definite "partial" on a c = 0.803 sentinel
    assert not run(bad)


def test_sentinel_definitions():
    assert set(V2.SENT) == {"s_pos", "s_null", "s_unull", "s_mid"}
    assert abs(V2.SENT["s_mid"]["c"] - 0.803) < 1e-9 and V2.SENT["s_mid"]["verdict"] == E.IDENT
    assert V2.LIFT_FZ == 12


def _fake_stratum(path, n=40, w=20):
    """A synthetic A-K box file: every summary is noise except lift F column 12 = −m·g (the formula's input)."""
    from gt.analysis import e0b

    rng = np.random.default_rng(0)
    names = [v.name for v in e0b.variables("box", "K")]
    T = np.c_[[[v.sample(rng) for v in e0b.variables("box", "K")] for _ in range(n)]]
    d = {"T": T, "T_names": np.array(names)}
    for p in e0b.PRIMS:
        d[f"{p}/aborted"] = np.zeros(n, bool)
        for lev in ("optimistic", "expected", "pessimistic"):
            for s in e0b.SENSORS:
                X = rng.normal(size=(n, w))
                if p == "lift" and s == "F":
                    X[:, V2.LIFT_FZ] = -np.exp(T[:, 0]) * V2.G0
                d[f"{p}/{lev}/{s}"] = X
    np.savez(path / "A-K_box.npz", **d)
    return T


def test_data_for_columns_and_formula(tmp_path, monkeypatch):
    T = _fake_stratum(tmp_path)
    monkeypatch.setattr(V2.A, "WORK", tmp_path)
    monkeypatch.setattr(V2.A, "_CACHE", {})
    monkeypatch.setattr(V2, "N_TEST", 10)
    monkeypatch.setattr(V2.A, "N_TEST", 10)
    base = dict(part="A", cond="K", shape="box", level="expected", summary="primary")
    for c in (dict(base, row="lift", sensor="F"), dict(base, part="P", row="push+lift", sensor="F"),
              dict(base, part="P", row="lift+drop", sensor="F")):  # fmt: skip
        Y, Tf, vars_, fm = V2.data_for(c)
        names = [v.name for v in vars_]
        assert names[-4:] == ["s_pos", "s_null", "s_unull", "s_mid"]
        np.testing.assert_allclose(Tf[:, : T.shape[1]], T)
        jm = names.index("log_m")
        np.testing.assert_allclose(fm[jm](Y), T[:, 0], atol=1e-9)  # formula reads the right column, right sign
        assert np.corrcoef(Y[:, -2], Tf[:, -4])[0, 1] > 0.9 and np.corrcoef(Y[:, -1], Tf[:, -1])[0, 1] > 0.8
        np.testing.assert_allclose(fm[len(names) - 4](Y), Y[:, -2])
    Y, _, _, fm = V2.data_for(dict(base, row="push", sensor="F"))
    assert set(fm) == {len(V2.e0b.variables("box", "K")) + 0}  # only the s_pos read-off without lift


def test_relation_abc_counts_in_u_but_cannot_support():
    cfg = dict(part="R", cond="K", shape="mixed", row="push", sensor="F", level="expected", summary="primary",
               var="z_pin")  # fmt: skip
    k = V2.A.key(cfg)
    mdn = {"z_pin": {"c": [0.5, 0.4, 0.6], "calibrated": True, "calibrated_effective": True, "joint": None,
                     "verdict": E.PARTIAL}}  # fmt: skip
    abc_hi = {"z_pin": {"c": [0.6, 0.5, 0.7], "calibrated": True, "calibrated_effective": True, "joint": None,
                        "verdict": E.PARTIAL}}  # fmt: skip
    g = {"z_pin": {"g": [0.45, 0.35, 0.55], "chosen": "mlp", "pair": None, "formula": None}}
    res = [{"key": k, "method": "MDN", "vars": mdn, "sentinels_ok": True},
           {"key": k, "method": "ABC-reg", "vars": abc_hi, "sentinels_ok": True},
           {"key": k, "method": "GUESS", "vars": g}]  # fmt: skip
    cell = V2.combine_all([cfg], res)[0]
    assert (cell["verdict"], cell["reason"]) == (E.INCONCL, "near-threshold")  # ABC's u = 0.70 still counts
    mdn_off = {"z_pin": dict(mdn["z_pin"], calibrated=False, calibrated_effective=False)}
    abc_lo = {"z_pin": dict(abc_hi["z_pin"], c=[0.5, 0.4, 0.6])}
    res2 = [dict(res[0], vars=mdn_off), dict(res[1], vars=abc_lo), res[2]]
    assert V2.combine_all([cfg], res2)[0]["reason"] == "calibration"  # ABC alone cannot support
