# E0b-G: robust guessing test, results

> **Scope (S4).** These results describe what is identifiable **in principle**, in the simulator, from the stated summaries and noise model. They are not evidence that any learned model will learn them.

Generated 2026-12-21 04:53 (wall clock 15.8 min). Pre-registration: `guess_robustness.md` §1 (SHA-256 `db1696512bc7f0c8…`).

## Outcome: **FAIL** (failed: G3b)

| Criterion | Result | Pass |
|---|---|---|
| G1a (H1, 37 round-3 cells) | 37/37 at R = 10; rechecks: none needed | PASS |
| G1b (H1, Part H heavy tails) | θ 0.553 vs c 0.571; null -0.013 | PASS |
| G2 (C1-H, C2-H) | wrong definite 0/370; C2 a/b/c True/True/True; below floor: none | PASS |
| G3a (≥ 15 of the 17 default-failing fits repaired) | 15 | PASS |
| G3b (no default-passing fit fails with worst sentinel error grown > 0.02) | 1 broken; 0 newly outside the band within tolerance | FAIL |
| G4 (Δ ≥ −0.02 in ≥ 98%; no certificate lost) | 100.0% of 1920; 0 lost of 351 guess-side certificates (IDENT or JOINT) | PASS |

**Without the two fits inspected before the freeze (§1.1, descriptive):** G3a 13/15 repaired (PASS); G3b 1 broken; G4 100.0%, 0 lost (PASS).

## Integrity

- robust=False re-run vs frozen E0b-T: 0 mismatching variable-fits .
- Part V judges vs round 3: 0 mismatching fits. Guess vs round 3: 328/370 cell-replicates changed, Δ in [-0.0019, +0.0013].
- Pipeline verdicts (frozen judges + default guess, `combine_all`) vs frozen E0b-T cells: 0 mismatching cells .

## Part H: heavy-tailed known answer

| Cell | c true | mean ± sd | H1 |
|---|---|---|---|
| theta robust | 0.571 | 0.553 ± 0.027 | True |
| theta default | 0.571 | 0.553 ± 0.028 | True |
| null robust | 0.000 | -0.013 ± 0.056 | True |
| null default | 0.000 | -0.017 ± 0.052 | True |

Gap to the truth (descriptive): θ robust -0.018, default -0.018; θ₀ robust -0.013, default -0.017.

## Part V: round-3 guess rows

| Problem | Variable | c true | guess mean ± sd | H1 | chosen |
|---|---|---|---|---|---|
| P1 | θ1 strong | 0.950 | 0.950 ± 0.002 | yes | ridge2 |
| P1 | θ2 weak | 0.500 | 0.502 ± 0.022 | yes | mlp, ridge2 |
| P1 | θ3 absent | 0.000 | -0.016 ± 0.036 | yes | mlp, ridge2 |
| P2 | log m | 0.499 | 0.503 ± 0.022 | yes | mlp, ridge2 |
| P2 | log μ | 0.499 | 0.504 ± 0.023 | yes | mlp, ridge2 |
| P3a | z | 0.980 | 0.980 ± 0.007 | yes | mlp |
| P3b | z | 0.521 | 0.518 ± 0.017 | yes | mlp |
| P4 | μ | 0.476 | 0.474 ± 0.020 | yes | mlp |
| P5 | u strong | 0.986 | 0.986 ± 0.001 | yes | formula0, ridge2 |
| P5 | u partial | 0.494 | 0.478 ± 0.024 | yes | mlp, ridge2 |
| P5 | u nonlinear | 0.957 | 0.923 ± 0.004 | yes | formula2, ridge2 |
| P5 | u null0 | 0.000 | -0.005 ± 0.025 | yes | mlp, ridge2 |
| P5 | u null1 | 0.000 | -0.023 ± 0.024 | yes | mlp, ridge2 |
| P5 | u null2 | 0.000 | -0.044 ± 0.025 | yes | mlp, ridge2 |
| P5 | u null3 | 0.000 | -0.037 ± 0.022 | yes | mlp, ridge2 |
| P5 | u null4 | 0.000 | 0.004 ± 0.024 | yes | mlp, ridge2 |
| P5 | g observed | 0.891 | 0.890 ± 0.003 | yes | ridge2 |
| P5 | g null | 0.000 | -0.021 ± 0.033 | yes | mlp, ridge2 |
| P5 | u null5 | 0.000 | -0.006 ± 0.030 | yes | mlp, ridge2 |
| P5 | u null6 | 0.000 | -0.030 ± 0.029 | yes | mlp, ridge2 |
| P6 | log m strong | 0.984 | 0.981 ± 0.001 | yes | formula0 |
| P6 | log m weak | 0.551 | 0.528 ± 0.023 | yes | mlp, ridge2 |
| P7 | log a (wide) | 0.979 | 0.978 ± 0.001 | yes | formula0, ridge2 |
| P7 | log b (narrow) | 0.058 | 0.008 ± 0.019 | yes | mlp, ridge2 |
| P8 | log m | 0.985 | 0.958 ± 0.006 | yes | mlp, ridge2 |
| P8 | log μ_s | 0.910 | 0.821 ± 0.020 | yes | mlp, ridge2 |
| P8 | log μ_T (narrow) | 0.067 | 0.021 ± 0.022 | yes | mlp, ridge2 |
| P8 | p (masked by abort) | 0.499 | 0.476 ± 0.019 | yes | ridge2 |
| P8 | r (stress, c≈0.67) | 0.673 | 0.650 ± 0.015 | yes | ridge2 |
| P8 | u null0 | 0.000 | -0.013 ± 0.031 | yes | mlp, ridge2 |
| P8 | u null1 | 0.000 | -0.014 ± 0.033 | yes | mlp, ridge2 |
| P8 | u null2 | 0.000 | -0.023 ± 0.031 | yes | mlp, ridge2 |
| P8 | u null3 | 0.000 | -0.024 ± 0.034 | yes | mlp, ridge2 |
| P8 | u null4 | 0.000 | -0.028 ± 0.023 | yes | mlp, ridge2 |
| P8 | u null5 | 0.000 | -0.035 ± 0.031 | yes | mlp, ridge2 |
| P8 | g null | 0.000 | -0.007 ± 0.039 | yes | mlp, ridge2 |
| P9 | z (target) | 0.558 | 0.464 ± 0.028 | yes | mlp, ridge2 |

## Part E: E0b-T guess fits re-scored

### Fits failing the guess-sentinel check (either way)

| Condition | Fit | test rows outside training range | default s_pos / s_null / s_unull / s_mid | robust | default ok | robust ok |
|---|---|---|---|---|---|---|
| T0 | A|K|box|drop|V|expected|primary| | 9 | 0.90 / -0.35 / -0.01 / 0.81 | 0.91 / -0.09 / -0.01 / 0.81 | False | True |
| T0 | P|K|box|push+drop|F|expected|primary| | 12 | 0.91 / -0.10 / -0.05 / 0.78 | 0.92 / -0.03 / -0.05 / 0.78 | False | True |
| T0 | P|K|box|strike+drop|F|expected|primary| | 22 | 0.88 / -0.10 / 0.02 / 0.81 | 0.91 / -0.09 / 0.02 / 0.81 | False | True |
| T0n | A|K|box|drop|V|expected|primary| | 6 | 0.89 / -0.13 / -0.01 / 0.81 | 0.91 / -0.08 / -0.01 / 0.81 | False | True |
| T0n | A|K|box|drop|F|expected|primary| | 6 | 0.88 / -0.86 / 0.00 / 0.79 | 0.92 / 0.02 / 0.01 / 0.79 | False | True |
| T0n | P|K|box|push+drop|F|expected|primary| | 10 | 0.82 / -0.50 / -0.05 / 0.78 | 0.91 / -0.03 / -0.05 / 0.78 | False | True |
| T0n | P|K|box|strike+drop|F|expected|primary| | 21 | 0.81 / -0.09 / 0.02 / 0.81 | 0.91 / -0.09 / 0.02 / 0.81 | False | True |
| T0n | P|K|box|drop+press|F|expected|primary| | 10 | 0.90 / -0.46 / 0.02 / 0.79 | 0.92 / -0.06 / 0.02 / 0.79 | False | True |
| T1 | A|K|box|drop|V|expected|primary| | 7 | 0.90 / -0.50 / -0.01 / 0.81 | 0.91 / -0.11 / -0.01 / 0.81 | False | False |
| T1 | A|K|box|drop|F|expected|primary| | 7 | 0.69 / -1.40 / 0.00 / 0.79 | 0.90 / 0.01 / 0.01 / 0.79 | False | True |
| T1 | P|K|box|push+drop|F|expected|primary| | 11 | 0.88 / -0.84 / -0.05 / 0.78 | 0.91 / -0.04 / -0.05 / 0.78 | False | True |
| T1 | P|K|box|strike+drop|F|expected|primary| | 23 | 0.91 / -0.10 / 0.01 / 0.81 | 0.91 / -0.12 / 0.01 / 0.81 | True | False |
| T1 | P|K|box|drop+press|F|expected|primary| | 10 | 0.88 / -0.36 / 0.02 / 0.79 | 0.91 / -0.07 / 0.02 / 0.79 | False | True |
| T2 | A|K|box|drop|V|expected|primary| | 6 | 0.91 / -2.23 / -0.01 / 0.81 | 0.91 / -0.09 / -0.01 / 0.81 | False | True |
| T2 | A|K|box|drop|F|expected|primary| | 5 | 0.48 / 0.03 / 0.00 / 0.79 | 0.88 / 0.03 / 0.00 / 0.79 | False | True |
| T2 | P|K|box|push+drop|F|expected|primary| | 11 | 0.89 / -1.32 / -0.05 / 0.78 | 0.91 / -0.05 / -0.05 / 0.78 | False | True |
| T2 | P|K|box|strike+drop|F|expected|primary| | 19 | 0.77 / -0.10 / 0.02 / 0.81 | 0.90 / -0.10 / 0.02 / 0.81 | False | False |
| T2 | P|K|box|drop+press|F|expected|primary| | 9 | 0.24 / -2.56 / 0.02 / 0.79 | 0.90 / -0.07 / 0.02 / 0.79 | False | True |

Clamp activity (approximate: test rows with any summary outside the full training range; the predictors clamp to their 90% split, and selection rows and output clipping are not counted), per fit: median 8, max 24; fits with none: 1/240.


### Certificates lost (G4)

| Condition | Fit | Variable | default | robust | Δ | chosen |
|---|---|---|---|---|---|---|

### All certificate flips down (descriptive)

| Condition | Fit | Variable | default | robust | Δ | chosen |
|---|---|---|---|---|---|---|

### Certificate flips up

| Condition | Fit | Variable | default | robust | Δ | chosen |
|---|---|---|---|---|---|---|

### Largest decreases

| Condition | Fit | Variable | default | robust | Δ | chosen |
|---|---|---|---|---|---|---|
| T0n | A|K|box|push|F|expected|primary| | log_tau | 0.035 [-0.004, 0.073] | 0.017 [-0.023, 0.054] | -0.018 | mlp → ridge2 |
| T0 | P|K|box|lift+drop|F|expected|primary| | log_mu_T | 0.007 [-0.032, 0.047] | 0.001 [-0.041, 0.042] | -0.006 | ridge2 → ridge2 |
| T1 | P|K|box|lift+drop|F|expected|primary| | log_mu_T | 0.009 [-0.030, 0.049] | 0.004 [-0.037, 0.046] | -0.006 | ridge2 → ridge2 |
| T0n | P|K|box|lift+drop|F|expected|primary| | log_mu_T | 0.009 [-0.030, 0.049] | 0.004 [-0.037, 0.045] | -0.005 | ridge2 → ridge2 |
| T1 | P|K|box|lift+drop|F|expected|primary| | c_z | 0.009 [-0.034, 0.051] | 0.004 [-0.040, 0.048] | -0.005 | ridge2 → ridge2 |
| T0 | P|K|box|lift+drop|F|expected|primary| | c_z | 0.012 [-0.030, 0.054] | 0.010 [-0.032, 0.052] | -0.002 | ridge2 → ridge2 |
| T0 | A|K|cylinder|push|V|expected|primary| | log_mu_T | 0.004 [-0.035, 0.041] | 0.003 [-0.036, 0.040] | -0.001 | mlp → ridge2 |
| T2 | P|K|box|lift+drop|F|expected|primary| | zeta | 0.012 [-0.032, 0.053] | 0.011 [-0.034, 0.051] | -0.001 | ridge2 → ridge2 |
| T0 | A|K|box|drop|V|expected|primary| | log_mu_T | 0.009 [-0.028, 0.048] | 0.008 [-0.029, 0.046] | -0.001 | ridge2 → ridge2 |
| T2 | P|K|box|lift+drop|F|expected|primary| | log_mu_s | 0.030 [-0.009, 0.069] | 0.029 [-0.009, 0.068] | -0.001 | mlp → mlp |
| T0n | P|K|box|strike+drop|F|expected|primary| | log_mu_T | 0.009 [-0.031, 0.050] | 0.008 [-0.032, 0.049] | -0.001 | mlp → mlp |
| T1 | P|K|box|lift+drop|F|expected|primary| | zeta | 0.023 [-0.019, 0.067] | 0.022 [-0.020, 0.066] | -0.001 | ridge2 → ridge2 |
| T0 | P|K|box|drop+press|F|expected|primary| | log_mu_T | 0.001 [-0.037, 0.040] | 0.000 [-0.038, 0.040] | -0.001 | ridge2 → ridge2 |
| T1 | P|K|box|lift+drop|F|expected|primary| | log_mu_s | 0.038 [-0.003, 0.077] | 0.037 [-0.004, 0.077] | -0.001 | mlp → mlp |
| T0n | P|K|box|lift+drop|F|expected|primary| | zeta | 0.028 [-0.015, 0.067] | 0.027 [-0.015, 0.066] | -0.001 | ridge2 → ridge2 |

### Largest increases

| Condition | Fit | Variable | default | robust | Δ | chosen |
|---|---|---|---|---|---|---|
| T1 | A|K|cylinder|press|F|expected|primary| | log_mu_s | -0.039 [-0.086, 0.006] | -0.020 [-0.066, 0.024] | +0.019 | mlp → ridge2 |
| T0n | A|K|cylinder|press|F|expected|primary| | log_mu_s | -0.038 [-0.085, 0.007] | -0.021 [-0.066, 0.023] | +0.018 | mlp → ridge2 |
| T0 | P|K|sphere|push+lift|F|expected|primary| | log_mu_T | 0.029 [-0.013, 0.069] | 0.042 [0.001, 0.079] | +0.014 | mlp → ridge2 |
| T0 | A|K|cylinder|press|F|expected|primary| | log_mu_s | -0.032 [-0.075, 0.014] | -0.020 [-0.064, 0.024] | +0.012 | mlp → ridge2 |
| T0n | A|K|box|drop|F|expected|primary| | log_tau | 0.222 [0.183, 0.257] | 0.234 [0.199, 0.267] | +0.012 | ridge2 → ridge2 |
| T0n | A|K|box|drop|V|expected|primary| | log_tau | 0.195 [0.156, 0.234] | 0.207 [0.172, 0.241] | +0.012 | ridge2 → ridge2 |
| T0 | P|K|box|push+drop|F|expected|primary| | log_tau | 0.223 [0.184, 0.258] | 0.234 [0.200, 0.269] | +0.012 | ridge2 → ridge2 |
| T0n | P|K|box|push+drop|F|expected|primary| | log_tau | 0.214 [0.178, 0.252] | 0.226 [0.194, 0.260] | +0.012 | ridge2 → ridge2 |
| T0 | A|K|box|drop|V|expected|primary| | log_tau | 0.203 [0.165, 0.238] | 0.214 [0.180, 0.249] | +0.012 | ridge2 → ridge2 |
| T0 | A|K|box|drop|F|expected|primary| | log_tau | 0.230 [0.192, 0.265] | 0.241 [0.209, 0.273] | +0.012 | ridge2 → ridge2 |
| T0n | A|K|box|drop|F|expected|primary| | log_mu_T | -0.003 [-0.044, 0.038] | 0.005 [-0.035, 0.046] | +0.009 | ridge2 → ridge2 |
| T0n | P|K|box|drop+press|F|expected|primary| | log_tau | 0.923 [0.910, 0.933] | 0.931 [0.926, 0.935] | +0.008 | ridge2 → ridge2 |
| T0 | A|K|box|drop|F|expected|primary| | log_mu_T | -0.001 [-0.042, 0.040] | 0.006 [-0.033, 0.045] | +0.007 | ridge2 → ridge2 |
| T0 | A|K|box|drop|V|expected|primary| | c_z | -0.016 [-0.055, 0.025] | -0.009 [-0.049, 0.032] | +0.006 | ridge2 → ridge2 |
| T0n | A|K|box|drop|V|expected|primary| | c_z | -0.018 [-0.059, 0.024] | -0.012 [-0.051, 0.031] | +0.006 | ridge2 → ridge2 |

### E0b-T verdicts that would change with the robust guess (pipeline incl. sentinel demotion; descriptive)

| Condition | Cell | default | robust |
|---|---|---|---|

Fits that the proposed guess-sentinel gate would also demote under robust: T1 A|K|box|drop|V|expected|primary|, T1 P|K|box|strike+drop|F|expected|primary|, T2 P|K|box|strike+drop|F|expected|primary|.
