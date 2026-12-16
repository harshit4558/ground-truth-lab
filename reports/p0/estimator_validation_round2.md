### Round `round2` (2026-12-16 19:14, wall clock 7.8 min, R = 10, M = 5000 + 1000)

| Problem | Variable | Estimator | c true | c mean ± sd | V1 verdict ok /10 | V2 calibrated /10 | V3 CI covers /10 | V4 bias ≤ .05 | Verdicts seen | MI true / est | Pass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 | θ1 strong | MDN | 0.950 | 0.940 ± 0.003 | 8 | 8 | 10 | yes | identifiable ×8, inconclusive ×2 | 1.50 / 1.42 | FAIL |
| P1 | θ2 weak | MDN | 0.500 | 0.496 ± 0.020 | 9 | 9 | 10 | yes | partial ×9, inconclusive ×1 | 0.35 / 0.33 | PASS |
| P1 | θ3 absent | MDN | 0.000 | -0.007 ± 0.026 | 10 | 10 | 10 | yes | not identifiable ×10 | -0.00 / -0.02 | PASS |
| P1 | θ1 strong | ABC-reg | 0.950 | 0.949 ± 0.001 | 9 | 9 | 10 | yes | identifiable ×9, inconclusive ×1 | 1.50 / 0.78 | PASS |
| P1 | θ2 weak | ABC-reg | 0.500 | 0.500 ± 0.011 | 10 | 10 | 10 | yes | partial ×10 | 0.35 / 0.21 | PASS |
| P1 | θ3 absent | ABC-reg | 0.000 | -0.002 ± 0.018 | 10 | 10 | 10 | yes | not identifiable ×10 | -0.00 / 0.00 | PASS |
| P2 | log m | MDN | 0.499 | 0.496 ± 0.018 | 8 | 8 | 10 | yes | joint only ×8, inconclusive ×2 | – / 0.31 | FAIL |
| P2 | log μ | MDN | 0.499 | 0.500 ± 0.014 | 8 | 8 | 10 | yes | joint only ×8, inconclusive ×2 | – / 0.32 | FAIL |
| P2 | log m | ABC-reg | 0.499 | 0.461 ± 0.011 | 6 | 6 | 10 | yes | joint only ×6, inconclusive ×4 | – / 0.32 | FAIL |
| P2 | log μ | ABC-reg | 0.499 | 0.461 ± 0.010 | 6 | 6 | 10 | yes | joint only ×6, inconclusive ×4 | – / 0.32 | FAIL |
| P3a | z | MDN | 0.980 | 0.977 ± 0.005 | 10 | 10 | 10 | yes | identifiable ×10 | 1.01 / 1.00 | PASS |
| P3a | z | ABC-reg | 0.980 | 0.962 ± 0.008 | 10 | 10 | 10 | yes | identifiable ×10 | 1.01 / 1.00 | PASS |
| P3b | z | MDN | 0.521 | 0.529 ± 0.012 | 10 | 10 | 10 | yes | partial ×10 | 0.55 / 0.55 | PASS |
| P3b | z | ABC-reg | 0.521 | 0.471 ± 0.011 | 10 | 10 | 10 | yes | partial ×10 | 0.55 / 0.51 | PASS |
| P4 | μ | MDN | 0.476 | 0.476 ± 0.018 | 9 | 9 | 10 | yes | partial ×9, inconclusive ×1 | 0.66 / 0.58 | PASS |
| P4 | μ | ABC-reg | 0.476 | 0.448 ± 0.017 | 10 | 10 | 10 | yes | partial ×10 | 0.66 / 0.41 | PASS |

**Overall (S1):** MDN: FAIL; ABC-reg: FAIL

Best-combination contraction (mean over replicates):

- P1 MDN: c = 0.940, |direction| ≈ [1.0, 0.0, 0.0]
- P1 ABC-reg: c = 0.949, |direction| ≈ [1.0, 0.0, 0.0]
- P2 MDN: c = 0.985, |direction| ≈ [0.71, 0.71]
- P2 ABC-reg: c = 0.998, |direction| ≈ [0.71, 0.71]

