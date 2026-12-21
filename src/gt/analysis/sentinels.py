"""Sample-ideal sentinel targets for the guess-level sentinel gate (D-149, E0b-G2).

The E0b v2 sentinels are drawn per fit: s_pos ~ N(0, 1) observed as y = s_pos + σ·ε; s_null ~ N(0, 1) and
s_unull ~ U(−1, 1) unobserved; s_mid ~ U(−1, 1) observed as y = s_mid + σ·ε (σ = 0.30). Their *population* c are
0.917, 0, 0, 0.803. On a finite test set the best achievable score differs: e.g. for s_null the Bayes predictor is 0,
so its c on the test rows is 1 − mean(s²), which has SD ≈ √(2 / n_test) ≈ 0.03 at n_test = 2,000. A gate against the
population value therefore fails healthy fits whose test draw happens to be wide (F-42). The gate here compares the
guess with the c that the Bayes posterior mean reaches **on the same test rows**.
"""

from __future__ import annotations

import numpy as np

_GRID = np.linspace(-1.0, 1.0, 2001)
SENTINELS = ("s_pos", "s_null", "s_unull", "s_mid")
GATE_LO_TOL = 0.05  # guess may fall at most this far below the sample-ideal c (set on E0b v2 data, E0b-G2 §1)
GATE_HI_TOL = 0.03  # and exceed it by at most this (a lower bound cannot exceed it beyond sampling noise)


def _uniform_post_mean(y: np.ndarray, sigma: float) -> np.ndarray:
    """E[u | y] for u ~ U(−1, 1), y = u + σ·ε, on a 2,001-point grid."""
    out = np.empty(len(y))
    for k in range(0, len(y), 2000):  # chunks: 2,000 × 2,001 floats at a time
        w = np.exp(-0.5 * ((y[k : k + 2000, None] - _GRID[None]) / sigma) ** 2)
        out[k : k + 2000] = (w @ _GRID) / w.sum(1)
    return out


def ideal_c(s: dict[str, np.ndarray], y_pos: np.ndarray, y_mid: np.ndarray, sigma: float) -> dict[str, float]:
    """c reached by the Bayes posterior mean on these rows (prior variance: normal 1, uniform 1/3)."""
    return {
        "s_pos": float(1 - np.mean((s["s_pos"] - y_pos / (1 + sigma**2)) ** 2)),
        "s_null": float(1 - np.mean(s["s_null"] ** 2)),
        "s_unull": float(1 - np.mean(s["s_unull"] ** 2) / (1 / 3)),
        "s_mid": float(1 - np.mean((s["s_mid"] - _uniform_post_mean(y_mid, sigma)) ** 2) / (1 / 3)),
    }


def sentinels_ok(g_est: dict[str, float], ideal: dict[str, float], lo_tol=GATE_LO_TOL, hi_tol=GATE_HI_TOL) -> bool:
    """Every sentinel's guess lies in [ideal − lo_tol, ideal + hi_tol]."""
    return all(ideal[n] - lo_tol <= g_est[n] <= ideal[n] + hi_tol for n in SENTINELS)


def worst_gap(g_est: dict[str, float], ideal: dict[str, float]) -> float:
    """Most negative guess − ideal over the four sentinels."""
    return min(g_est[n] - ideal[n] for n in SENTINELS)
