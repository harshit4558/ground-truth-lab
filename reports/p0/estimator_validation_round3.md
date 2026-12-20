### Round `round3` (2026-12-20 03:23, wall clock 13.6 min, R = 10, M = 5000 + 1000)

| Problem | Variable | Estimator | c true | c mean ± sd | V1 verdict ok /10 | V2 calibrated /10 | V3 CI covers /10 | V4 bias ≤ .05 | Verdicts seen | MI true / est | Pass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 | θ1 strong | MDN | 0.950 | 0.939 ± 0.005 | 7 | 7 | 10 | yes | identifiable ×7, inconclusive ×3 | 1.50 / 1.40 | FAIL |
| P1 | θ2 weak | MDN | 0.500 | 0.491 ± 0.019 | 10 | 10 | 10 | yes | partial ×10 | 0.35 / 0.32 | PASS |
| P1 | θ3 absent | MDN | 0.000 | -0.016 ± 0.035 | 10 | 10 | 9 | yes | not identifiable ×10 | -0.00 / -0.02 | PASS |
| P1 | θ1 strong | ABC-reg | 0.950 | 0.949 ± 0.002 | 10 | 10 | 10 | yes | identifiable ×10 | 1.50 / 0.77 | PASS |
| P1 | θ2 weak | ABC-reg | 0.500 | 0.495 ± 0.006 | 10 | 10 | 10 | yes | partial ×10 | 0.35 / 0.21 | PASS |
| P1 | θ3 absent | ABC-reg | 0.000 | -0.017 ± 0.024 | 10 | 10 | 9 | yes | not identifiable ×10 | -0.00 / 0.00 | PASS |
| P2 | log m | MDN | 0.499 | 0.498 ± 0.017 | 10 | 10 | 10 | yes | joint only ×10 | – / 0.31 | PASS |
| P2 | log μ | MDN | 0.499 | 0.501 ± 0.017 | 8 | 8 | 10 | yes | joint only ×8, inconclusive ×2 | – / 0.31 | FAIL |
| P2 | log m | ABC-reg | 0.499 | 0.498 ± 0.013 | 10 | 10 | 10 | yes | joint only ×10 | – / 0.32 | PASS |
| P2 | log μ | ABC-reg | 0.499 | 0.498 ± 0.012 | 9 | 9 | 10 | yes | joint only ×9, inconclusive ×1 | – / 0.33 | PASS |
| P3a | z | MDN | 0.980 | 0.981 ± 0.003 | 10 | 10 | 10 | yes | identifiable ×10 | 1.01 / 1.01 | PASS |
| P3a | z | ABC-reg | 0.980 | 0.968 ± 0.006 | 10 | 10 | 10 | yes | identifiable ×10 | 1.01 / 1.00 | PASS |
| P3b | z | MDN | 0.521 | 0.532 ± 0.016 | 10 | 10 | 10 | yes | partial ×10 | 0.55 / 0.54 | PASS |
| P3b | z | ABC-reg | 0.521 | 0.467 ± 0.025 | 10 | 10 | 9 | NO | partial ×10 | 0.55 / 0.52 | FAIL |
| P4 | μ | MDN | 0.476 | 0.479 ± 0.023 | 9 | 9 | 10 | yes | partial ×9, inconclusive ×1 | 0.66 / 0.62 | PASS |
| P4 | μ | ABC-reg | 0.476 | 0.472 ± 0.014 | 10 | 10 | 10 | yes | partial ×10 | 0.66 / 0.41 | PASS |
| P5 | u strong | MDN | 0.986 | 0.931 ± 0.012 | 9 | 9 | 3 | NO | identifiable ×9, inconclusive ×1 | 2.00 / 1.40 | FAIL |
| P5 | u partial | MDN | 0.494 | 0.451 ± 0.018 | 10 | 10 | 9 | yes | partial ×10 | 0.33 / 0.29 | PASS |
| P5 | u nonlinear | MDN | 0.957 | 0.832 ± 0.012 | 9 | 9 | 0 | NO | identifiable ×9, inconclusive ×1 | 1.87 / 0.90 | FAIL |
| P5 | u null0 | MDN | 0.000 | 0.039 ± 0.010 | 10 | 10 | 10 | yes | not identifiable ×10 | 0.00 / -0.02 | PASS |
| P5 | u null1 | MDN | 0.000 | 0.044 ± 0.018 | 10 | 10 | 7 | yes | not identifiable ×10 | 0.00 / -0.02 | FAIL |
| P5 | u null2 | MDN | 0.000 | 0.038 ± 0.008 | 9 | 9 | 10 | yes | not identifiable ×9, inconclusive ×1 | 0.00 / -0.02 | PASS |
| P5 | u null3 | MDN | 0.000 | 0.037 ± 0.021 | 10 | 10 | 7 | yes | not identifiable ×10 | 0.00 / -0.02 | FAIL |
| P5 | u null4 | MDN | 0.000 | 0.037 ± 0.011 | 8 | 8 | 10 | yes | not identifiable ×8, inconclusive ×2 | 0.00 / -0.02 | FAIL |
| P5 | g observed | MDN | 0.891 | 0.863 ± 0.008 | 9 | 9 | 10 | yes | identifiable ×9, inconclusive ×1 | 1.11 / 0.99 | PASS |
| P5 | g null | MDN | 0.000 | -0.001 ± 0.022 | 10 | 10 | 10 | yes | not identifiable ×10 | 0.00 / -0.02 | PASS |
| P5 | u null5 | MDN | 0.000 | 0.038 ± 0.012 | 10 | 10 | 10 | yes | not identifiable ×10 | 0.00 / -0.02 | PASS |
| P5 | u null6 | MDN | 0.000 | 0.040 ± 0.012 | 10 | 10 | 10 | yes | not identifiable ×10 | 0.00 / -0.02 | PASS |
| P5 | u strong | ABC-reg | 0.986 | 0.979 ± 0.001 | 4 | 4 | 10 | yes | inconclusive ×6, identifiable ×4 | 2.00 / 0.18 | FAIL |
| P5 | u partial | ABC-reg | 0.494 | 0.448 ± 0.016 | 10 | 10 | 9 | yes | partial ×10 | 0.33 / 0.06 | PASS |
| P5 | u nonlinear | ABC-reg | 0.957 | 0.896 ± 0.003 | 8 | 8 | 0 | NO | identifiable ×8, inconclusive ×2 | 1.87 / 0.19 | FAIL |
| P5 | u null0 | ABC-reg | 0.000 | 0.029 ± 0.011 | 10 | 10 | 10 | yes | not identifiable ×10 | 0.00 / 0.01 | PASS |
| P5 | u null1 | ABC-reg | 0.000 | 0.038 ± 0.015 | 8 | 8 | 9 | yes | not identifiable ×8, inconclusive ×2 | 0.00 / 0.00 | FAIL |
| P5 | u null2 | ABC-reg | 0.000 | 0.031 ± 0.015 | 7 | 7 | 10 | yes | not identifiable ×7, inconclusive ×3 | 0.00 / -0.00 | FAIL |
| P5 | u null3 | ABC-reg | 0.000 | 0.031 ± 0.018 | 9 | 9 | 9 | yes | not identifiable ×9, inconclusive ×1 | 0.00 / -0.00 | PASS |
| P5 | u null4 | ABC-reg | 0.000 | 0.027 ± 0.016 | 8 | 8 | 9 | yes | not identifiable ×8, inconclusive ×2 | 0.00 / 0.00 | FAIL |
| P5 | g observed | ABC-reg | 0.891 | 0.885 ± 0.002 | 9 | 9 | 10 | yes | identifiable ×9, inconclusive ×1 | 1.11 / 0.13 | PASS |
| P5 | g null | ABC-reg | 0.000 | -0.012 ± 0.024 | 9 | 9 | 10 | yes | not identifiable ×9, inconclusive ×1 | 0.00 / 0.00 | PASS |
| P5 | u null5 | ABC-reg | 0.000 | 0.027 ± 0.012 | 9 | 9 | 10 | yes | not identifiable ×9, inconclusive ×1 | 0.00 / -0.00 | PASS |
| P5 | u null6 | ABC-reg | 0.000 | 0.030 ± 0.012 | 9 | 9 | 10 | yes | not identifiable ×9, inconclusive ×1 | 0.00 / -0.00 | PASS |
| P6 | log m strong | MDN | 0.984 | 0.975 ± 0.002 | 7 | 7 | 10 | yes | identifiable ×7, inconclusive ×3 | 2.42 / 1.95 | FAIL |
| P6 | log m weak | MDN | 0.551 | 0.561 ± 0.024 | 5 | 5 | 10 | yes | partial ×5, inconclusive ×5 | 0.45 / 0.34 | FAIL |
| P6 | log m strong | ABC-reg | 0.984 | 0.974 ± 0.002 | 9 | 9 | 10 | yes | identifiable ×9, inconclusive ×1 | 2.42 / 0.17 | PASS |
| P6 | log m weak | ABC-reg | 0.551 | 0.527 ± 0.016 | 10 | 10 | 10 | yes | partial ×10 | 0.45 / 0.10 | PASS |
| P7 | log a (wide) | MDN | 0.979 | 0.977 ± 0.002 | 8 | 8 | 10 | yes | identifiable ×8, inconclusive ×2 | – / 1.72 | FAIL |
| P7 | log b (narrow) | MDN | 0.058 | 0.047 ± 0.026 | 9 | 9 | 9 | yes | not identifiable ×9, inconclusive ×1 | – / -0.01 | PASS |
| P7 | log a (wide) | ABC-reg | 0.979 | 0.978 ± 0.000 | 10 | 10 | 10 | yes | identifiable ×10 | – / 1.09 | PASS |
| P7 | log b (narrow) | ABC-reg | 0.058 | 0.054 ± 0.013 | 10 | 10 | 10 | yes | not identifiable ×10 | – / 0.01 | PASS |
| P8 | log m | MDN | 0.985 | 0.954 ± 0.005 | 2 | 2 | 10 | yes | inconclusive ×8, identifiable ×2 | – / 1.91 | FAIL |
| P8 | log μ_s | MDN | 0.910 | 0.809 ± 0.010 | 5 | 10 | 0 | NO | inconclusive ×5, identifiable ×5 | – / 0.89 | FAIL |
| P8 | log μ_T (narrow) | MDN | 0.067 | 0.082 ± 0.017 | 8 | 8 | 10 | yes | not identifiable ×8, inconclusive ×2 | – / -0.01 | FAIL |
| P8 | p (masked by abort) | MDN | 0.499 | 0.458 ± 0.018 | 9 | 9 | 9 | yes | partial ×9, inconclusive ×1 | – / 0.34 | PASS |
| P8 | r (stress, c≈0.67) | MDN | 0.673 | 0.616 ± 0.013 | 10 | 10 | 4 | NO | partial ×10 | – / 0.45 | FAIL |
| P8 | u null0 | MDN | 0.000 | 0.042 ± 0.012 | 9 | 9 | 9 | yes | not identifiable ×9, inconclusive ×1 | – / -0.02 | PASS |
| P8 | u null1 | MDN | 0.000 | 0.038 ± 0.017 | 8 | 8 | 9 | yes | not identifiable ×8, inconclusive ×2 | – / -0.02 | FAIL |
| P8 | u null2 | MDN | 0.000 | 0.034 ± 0.018 | 10 | 10 | 9 | yes | not identifiable ×10 | – / -0.02 | PASS |
| P8 | u null3 | MDN | 0.000 | 0.039 ± 0.019 | 9 | 9 | 8 | yes | not identifiable ×9, inconclusive ×1 | – / -0.02 | PASS |
| P8 | u null4 | MDN | 0.000 | 0.035 ± 0.008 | 10 | 10 | 10 | yes | not identifiable ×10 | – / -0.02 | PASS |
| P8 | u null5 | MDN | 0.000 | 0.037 ± 0.028 | 8 | 8 | 7 | yes | not identifiable ×8, inconclusive ×2 | – / -0.02 | FAIL |
| P8 | g null | MDN | 0.000 | 0.004 ± 0.026 | 10 | 10 | 10 | yes | not identifiable ×10 | – / -0.01 | PASS |
| P8 | log m | ABC-reg | 0.985 | 0.947 ± 0.002 | 6 | 6 | 10 | yes | identifiable ×6, inconclusive ×4 | – / 0.32 | FAIL |
| P8 | log μ_s | ABC-reg | 0.910 | 0.820 ± 0.008 | 9 | 9 | 0 | NO | identifiable ×9, inconclusive ×1 | – / 0.04 | FAIL |
| P8 | log μ_T (narrow) | ABC-reg | 0.067 | 0.067 ± 0.019 | 8 | 8 | 10 | yes | not identifiable ×8, inconclusive ×2 | – / 0.01 | FAIL |
| P8 | p (masked by abort) | ABC-reg | 0.499 | 0.466 ± 0.019 | 10 | 10 | 10 | yes | partial ×10 | – / 0.03 | PASS |
| P8 | r (stress, c≈0.67) | ABC-reg | 0.673 | 0.628 ± 0.012 | 10 | 10 | 8 | yes | partial ×10 | – / 0.04 | PASS |
| P8 | u null0 | ABC-reg | 0.000 | 0.030 ± 0.011 | 8 | 8 | 10 | yes | not identifiable ×8, inconclusive ×2 | – / 0.00 | FAIL |
| P8 | u null1 | ABC-reg | 0.000 | 0.026 ± 0.011 | 8 | 8 | 10 | yes | not identifiable ×8, inconclusive ×2 | – / 0.00 | FAIL |
| P8 | u null2 | ABC-reg | 0.000 | 0.025 ± 0.013 | 9 | 9 | 10 | yes | not identifiable ×9, inconclusive ×1 | – / 0.00 | PASS |
| P8 | u null3 | ABC-reg | 0.000 | 0.024 ± 0.018 | 8 | 8 | 9 | yes | not identifiable ×8, inconclusive ×2 | – / 0.00 | FAIL |
| P8 | u null4 | ABC-reg | 0.000 | 0.028 ± 0.014 | 7 | 7 | 10 | yes | not identifiable ×7, inconclusive ×3 | – / 0.00 | FAIL |
| P8 | u null5 | ABC-reg | 0.000 | 0.029 ± 0.021 | 8 | 8 | 10 | yes | not identifiable ×8, inconclusive ×2 | – / 0.00 | FAIL |
| P8 | g null | ABC-reg | 0.000 | -0.010 ± 0.032 | 10 | 10 | 9 | yes | not identifiable ×10 | – / -0.00 | PASS |
| P9 | z (target) | MDN | 0.558 | 0.518 ± 0.026 | 9 | 9 | 9 | yes | partial ×9, inconclusive ×1 | 0.35 / 0.28 | PASS |
| P9 | z (target) | ABC-reg | 0.558 | 0.275 ± 0.024 | 1 | 2 | 0 | NO | inconclusive ×9, partial ×1 | 0.35 / 0.23 | FAIL |

**Overall (S1):** MDN: FAIL; ABC-reg: FAIL

**D-139 combined rule (C1: no wrong definite verdict; C2: definite in ≥ 60% of non-null, non-stress variable-replicates):**

| Cells | Variable-replicates | Definite | Wrong definite | 95% upper bound, wrong rate |
|---|---|---|---|---|
| all | 370 | 286 | 0 | 0.008 |
| non-null | 190 | 135 | 0 | 0.016 |
| non-null excl. stress | 180 | 125 | 0 | 0.017 |

Null cells: definite in 151/180. Replicates with ≥ 1 wrong definite verdict: 0/10. Non-null cells below the 5/10 floor: P5 u strong, P8 log m, P8 log μ_s, P9 z (target).

C1: PASS; C2: FAIL (a ok, b ok, c FAIL)

| Problem | Variable | Null | Definite /10 | Wrong definite |
|---|---|---|---|---|
| P1 | θ1 strong |  | 7 | 0 |
| P1 | θ2 weak |  | 10 | 0 |
| P1 | θ3 absent | yes | 10 | 0 |
| P2 | log m |  | 10 | 0 |
| P2 | log μ |  | 7 | 0 |
| P3a | z |  | 10 | 0 |
| P3b | z |  | 10 | 0 |
| P4 | μ |  | 9 | 0 |
| P5 | u strong |  | 3 | 0 |
| P5 | u partial |  | 10 | 0 |
| P5 | u nonlinear |  | 8 | 0 |
| P5 | u null0 | yes | 10 | 0 |
| P5 | u null1 | yes | 8 | 0 |
| P5 | u null2 | yes | 7 | 0 |
| P5 | u null3 | yes | 9 | 0 |
| P5 | u null4 | yes | 7 | 0 |
| P5 | g observed |  | 8 | 0 |
| P5 | g null | yes | 9 | 0 |
| P5 | u null5 | yes | 9 | 0 |
| P5 | u null6 | yes | 9 | 0 |
| P6 | log m strong |  | 6 | 0 |
| P6 | log m weak |  | 5 | 0 |
| P7 | log a (wide) |  | 8 | 0 |
| P7 | log b (narrow) | yes | 9 | 0 |
| P8 | log m |  | 0 | 0 |
| P8 | log μ_s |  | 4 | 0 |
| P8 | log μ_T (narrow) | yes | 7 | 0 |
| P8 | p (masked by abort) |  | 9 | 0 |
| P8 | r (stress, c≈0.67) (stress, not in S1) |  | 10 | 0 |
| P8 | u null0 | yes | 8 | 0 |
| P8 | u null1 | yes | 7 | 0 |
| P8 | u null2 | yes | 9 | 0 |
| P8 | u null3 | yes | 8 | 0 |
| P8 | u null4 | yes | 7 | 0 |
| P8 | u null5 | yes | 8 | 0 |
| P8 | g null | yes | 10 | 0 |
| P9 | z (target) |  | 1 | 0 |

#### Guessing test (D-142): validity H1 (mean over replicates ≤ true c + 0.01 + 3·SE)

| Problem | Variable | c true | guess mean ± sd | lower CI ≤ truth /10 | H1 | formula mean | chosen | hybrid verdicts |
|---|---|---|---|---|---|---|---|---|
| P1 | θ1 strong | 0.950 | 0.950 ± 0.002 | 10 | yes | – | ridge2 | identifiable ×10 |
| P1 | θ2 weak | 0.500 | 0.502 ± 0.022 | 10 | yes | – | mlp/ridge2 | partial ×10 |
| P1 | θ3 absent | 0.000 | -0.016 ± 0.036 | 10 | yes | – | mlp/ridge2 | not identifiable ×10 |
| P2 | log m | 0.499 | 0.503 ± 0.022 | 10 | yes | – | mlp/ridge2 | joint only ×10 |
| P2 | log μ | 0.499 | 0.504 ± 0.023 | 9 | yes | – | mlp/ridge2 | joint only ×10 |
| P3a | z | 0.980 | 0.980 ± 0.007 | 10 | yes | – | mlp | identifiable ×10 |
| P3b | z | 0.521 | 0.518 ± 0.017 | 10 | yes | – | mlp | partial ×10 |
| P4 | μ | 0.476 | 0.474 ± 0.020 | 10 | yes | – | mlp | partial ×10 |
| P5 | u strong | 0.986 | 0.986 ± 0.001 | 10 | yes | 0.986 | formula0/ridge2 | identifiable ×10 |
| P5 | u partial | 0.494 | 0.478 ± 0.024 | 10 | yes | 0.275 | mlp/ridge2 | partial ×10 |
| P5 | u nonlinear | 0.957 | 0.923 ± 0.004 | 10 | yes | 0.923 | formula2/ridge2 | identifiable ×10 |
| P5 | u null0 | 0.000 | -0.005 ± 0.025 | 10 | yes | – | mlp/ridge2 | not identifiable ×10 |
| P5 | u null1 | 0.000 | -0.023 ± 0.023 | 10 | yes | – | mlp/ridge2 | not identifiable ×10 |
| P5 | u null2 | 0.000 | -0.044 ± 0.025 | 10 | yes | – | mlp/ridge2 | not identifiable ×9, inconclusive ×1 |
| P5 | u null3 | 0.000 | -0.037 ± 0.022 | 10 | yes | – | mlp/ridge2 | not identifiable ×10 |
| P5 | u null4 | 0.000 | 0.004 ± 0.024 | 10 | yes | – | mlp/ridge2 | not identifiable ×9, inconclusive ×1 |
| P5 | g observed | 0.891 | 0.891 ± 0.003 | 10 | yes | 0.878 | ridge2 | identifiable ×10 |
| P5 | g null | 0.000 | -0.021 ± 0.033 | 10 | yes | – | mlp/ridge2 | not identifiable ×10 |
| P5 | u null5 | 0.000 | -0.006 ± 0.030 | 10 | yes | – | mlp/ridge2 | not identifiable ×10 |
| P5 | u null6 | 0.000 | -0.030 ± 0.029 | 10 | yes | – | mlp/ridge2 | not identifiable ×10 |
| P6 | log m strong | 0.984 | 0.981 ± 0.001 | 10 | yes | 0.981 | formula0 | identifiable ×10 |
| P6 | log m weak | 0.551 | 0.528 ± 0.023 | 10 | yes | 0.215 | mlp/ridge2 | partial ×10 |
| P7 | log a (wide) | 0.979 | 0.978 ± 0.001 | 10 | yes | 0.978 | formula0/ridge2 | identifiable ×10 |
| P7 | log b (narrow) | 0.058 | 0.008 ± 0.019 | 10 | yes | – | mlp/ridge2 | inconclusive ×10 |
| P8 | log m | 0.985 | 0.958 ± 0.006 | 10 | yes | – | mlp/ridge2 | identifiable ×10 |
| P8 | log μ_s | 0.910 | 0.821 ± 0.020 | 10 | yes | – | mlp/ridge2 | identifiable ×10 |
| P8 | log μ_T (narrow) | 0.067 | 0.020 ± 0.023 | 10 | yes | – | mlp/ridge2 | not identifiable ×9, inconclusive ×1 |
| P8 | p (masked by abort) | 0.499 | 0.477 ± 0.019 | 10 | yes | – | ridge2 | partial ×10 |
| P8 | r (stress, c≈0.67) | 0.673 | 0.650 ± 0.015 | 10 | yes | – | ridge2 | partial ×10 |
| P8 | u null0 | 0.000 | -0.013 ± 0.031 | 10 | yes | – | mlp/ridge2 | not identifiable ×9, inconclusive ×1 |
| P8 | u null1 | 0.000 | -0.014 ± 0.033 | 10 | yes | – | mlp/ridge2 | not identifiable ×9, inconclusive ×1 |
| P8 | u null2 | 0.000 | -0.023 ± 0.031 | 10 | yes | – | mlp/ridge2 | not identifiable ×10 |
| P8 | u null3 | 0.000 | -0.024 ± 0.034 | 10 | yes | – | mlp/ridge2 | not identifiable ×9, inconclusive ×1 |
| P8 | u null4 | 0.000 | -0.028 ± 0.023 | 10 | yes | – | mlp/ridge2 | not identifiable ×10 |
| P8 | u null5 | 0.000 | -0.035 ± 0.031 | 10 | yes | – | mlp/ridge2 | not identifiable ×8, inconclusive ×2 |
| P8 | g null | 0.000 | -0.007 ± 0.039 | 10 | yes | – | mlp/ridge2 | not identifiable ×10 |
| P9 | z (target) | 0.558 | 0.464 ± 0.028 | 10 | yes | – | mlp/ridge2 | partial ×9, inconclusive ×1 |

**H1 overall:** PASS

#### Hybrid rule (D-142): C1-H and C2-H

| Cells | Variable-replicates | Definite | Wrong definite | 95% upper bound, wrong rate |
|---|---|---|---|---|
| all | 370 | 351 | 0 | 0.008 |
| non-null | 190 | 189 | 0 | 0.016 |
| non-null excl. stress | 180 | 179 | 0 | 0.017 |

Null cells: definite in 162/180. Replicates with ≥ 1 wrong definite verdict: 0/10. Non-null cells below the 5/10 floor: none.

C1-H: PASS; C2-H: PASS (a ok, b ok, c ok)

