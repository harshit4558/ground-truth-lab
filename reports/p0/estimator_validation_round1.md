### Round `round1` (2026-12-16 19:04, wall clock 6.1 min, R = 10, M = 5000 + 1000)

| Problem | Variable | Estimator | c true | c mean ± sd | V1 verdict ok /10 | V2 calibrated /10 | V3 CI covers /10 | V4 bias ≤ .05 | Verdicts seen | MI true / est | Pass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 | θ1 strong | MDN | 0.950 | 0.940 ± 0.002 | 8 | 8 | 0 | yes | identifiable ×8, inconclusive ×2 | 1.50 / 1.40 | FAIL |
| P1 | θ2 weak | MDN | 0.500 | 0.482 ± 0.012 | 9 | 9 | 2 | yes | partial ×9, inconclusive ×1 | 0.35 / 0.31 | FAIL |
| P1 | θ3 absent | MDN | 0.000 | 0.002 ± 0.021 | 9 | 9 | 3 | yes | not identifiable ×9, inconclusive ×1 | -0.00 / -0.03 | FAIL |
| P1 | θ1 strong | ABC-reg | 0.950 | 0.953 ± 0.001 | 4 | 4 | 0 | yes | inconclusive ×6, identifiable ×4 | 1.50 / 0.77 | FAIL |
| P1 | θ2 weak | ABC-reg | 0.500 | 0.531 ± 0.010 | 2 | 2 | 0 | yes | inconclusive ×8, partial ×2 | 0.35 / 0.21 | FAIL |
| P1 | θ3 absent | ABC-reg | 0.000 | 0.055 ± 0.016 | 2 | 2 | 0 | NO | inconclusive ×8, not identifiable ×2 | -0.00 / 0.00 | FAIL |
| P2 | log m | MDN | 0.499 | 0.500 ± 0.017 | 9 | 9 | 7 | yes | joint only ×9, inconclusive ×1 | – / 0.32 | FAIL |
| P2 | log μ | MDN | 0.499 | 0.494 ± 0.016 | 8 | 8 | 7 | yes | joint only ×8, inconclusive ×2 | – / 0.32 | FAIL |
| P2 | log m | ABC-reg | 0.499 | 0.472 ± 0.010 | 9 | 9 | 1 | yes | joint only ×9, inconclusive ×1 | – / 0.32 | FAIL |
| P2 | log μ | ABC-reg | 0.499 | 0.472 ± 0.010 | 9 | 9 | 1 | yes | joint only ×9, inconclusive ×1 | – / 0.32 | FAIL |
| P3a | z | MDN | 0.980 | 0.977 ± 0.004 | 10 | 10 | 7 | yes | identifiable ×10 | 1.01 / 1.00 | FAIL |
| P3a | z | ABC-reg | 0.980 | 0.929 ± 0.007 | 10 | 10 | 0 | NO | identifiable ×10 | 1.01 / 0.99 | FAIL |
| P3b | z | MDN | 0.521 | 0.526 ± 0.009 | 10 | 10 | 9 | yes | partial ×10 | 0.55 / 0.53 | PASS |
| P3b | z | ABC-reg | 0.521 | 0.426 ± 0.006 | 10 | 10 | 0 | NO | partial ×10 | 0.55 / 0.52 | FAIL |
| P4 | μ | MDN | 0.476 | 0.482 ± 0.024 | 6 | 6 | 4 | yes | partial ×6, inconclusive ×4 | 0.66 / 0.60 | FAIL |
| P4 | μ | ABC-reg | 0.476 | 0.479 ± 0.012 | 9 | 9 | 7 | yes | partial ×9, inconclusive ×1 | 0.66 / 0.42 | FAIL |

**Overall (S1):** MDN: FAIL; ABC-reg: FAIL

Best-combination contraction (mean over replicates):

- P1 MDN: c = 0.940, |direction| ≈ [1.0, 0.0, 0.0]
- P1 ABC-reg: c = 0.953, |direction| ≈ [1.0, 0.0, 0.0]
- P2 MDN: c = 0.986, |direction| ≈ [0.71, 0.71]
- P2 ABC-reg: c = 0.998, |direction| ≈ [0.71, 0.71]

