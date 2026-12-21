# E0b-J: D-151 joint-only rule and robust re-test, results

> **Scope (S4).** These results describe what is identifiable **in principle**, in the simulator, from the stated summaries and noise model. They are not evidence that any learned model will learn them.

Generated 2026-12-21 09:08 (wall clock 20.3 min). Pre-registration `joint_rule.md` §1 (SHA-256 `f08128ff9fc2b8fe…`).

## Outcome: **rule ADOPT; robust ADOPT**

| Check | Result | Pass |
|---|---|---|
| Integrity: round-3 guess re-run | 0 mismatches | True |
| Integrity: frozen cells reproduced (v2, M12, E0b-T) | 0 mismatches | True |
| Integrity: original sentinels (default = E0b-T, robust = E0b-G) | 0 mismatches | True |
| J1 validity (conditional guess ≤ exact + 0.01 + 3·SE) | 14/14 | True |
| J2 no wrong definite verdict (round-3 suite + P10 + P11) | 0 wrong | True |
| J3 power (≥ 9/10 each) | {'P2 log m': 10, 'P2 log μ': 10, 'P10 B1 a': 10, 'P10 B2 a': 10, 'P10 B1 b': 10, 'P10 B2 b': 10, 'P10 B3 b': 10, 'P11 log a': 10} | True |
| J4 round-3 C1 and C2 under D-151 | C1 True, C2 True | True |
| K1 positive control (≥ 2 configurations catastrophic, default) | 5 (10 fits) | True |
| K2 repair (robust: 0 catastrophic; ≤ 1 configuration failing the gate) | 0; 0 | True |
| K3 no harm (Δ ≥ −0.02 in ≥ 98%; no D-151 certificate lost) | 100.00% of 1920; 0 lost of 343 | True |

## Part K: conditional guess validity (exact partners)

| Problem | Variable | exact c(j given partners) | mean ± sd | lower ≤ truth + 0.01 (/10) | J1 |
|---|---|---|---|---|---|
| P2 | log m | 0.997 | 0.997 ± 0.000 | 10 | True |
| P2 | log μ | 0.997 | 0.997 ± 0.000 | 10 | True |
| P7 | log a (wide) | 0.995 | 0.994 ± 0.000 | 10 | True |
| P7 | log b (narrow) | 0.769 | 0.754 ± 0.015 | 10 | True |
| P10 | B1 knife-edge: a | 0.900 | 0.900 ± 0.006 | 10 | True |
| P10 | B1 knife-edge: b | 0.989 | 0.989 ± 0.001 | 10 | True |
| P10 | B2 low loading: a | 0.900 | 0.896 ± 0.004 | 10 | True |
| P10 | B2 low loading: b | 0.997 | 0.997 ± 0.000 | 10 | True |
| P10 | B3 cond 0.70: a | 0.700 | 0.693 ± 0.018 | 10 | True |
| P10 | B3 cond 0.70: b | 0.950 | 0.949 ± 0.002 | 10 | True |
| P10 | B4 corr 0.80: a | 0.900 | 0.900 ± 0.005 | 10 | True |
| P10 | B4 corr 0.80: b | 0.711 | 0.707 ± 0.015 | 10 | True |
| P11 | log a (wide) | 0.992 | 0.992 ± 0.000 | 10 | True |
| P11 | log b (narrow) | 0.696 | 0.684 ± 0.012 | 10 | True |

## Part K: hybrid verdicts (D-151 vs loading rule)

| Problem | Variable | known (D-151) | D-151 verdicts | loading-rule verdicts | wrong | cluster formed |
|---|---|---|---|---|---|---|
| P2 | log m | joint only | {'joint only': 10} | {'joint only': 10} | 0 | 10/10 |
| P2 | log μ | joint only | {'joint only': 10} | {'joint only': 10} | 0 | 10/10 |
| P7 | log a (wide) | identifiable | {'identifiable': 10} | {'identifiable': 10} | 0 | 10/10 |
| P7 | log b (narrow) | joint only | {'inconclusive': 8, 'joint only': 2} | {'inconclusive': 10} | 0 | 10/10 |
| P8 | log m | identifiable | {'identifiable': 10} | {'identifiable': 10} | 0 | 0/10 |
| P8 | log μ_s | identifiable | {'identifiable': 10} | {'identifiable': 10} | 0 | 0/10 |
| P8 | log μ_T (narrow) | not identifiable | {'not identifiable': 9, 'inconclusive': 1} | {'not identifiable': 9, 'inconclusive': 1} | 0 | 0/10 |
| P8 | p (masked by abort) | partial | {'partial': 10} | {'partial': 10} | 0 | 0/10 |
| P8 | r (stress, c≈0.67) | partial | {'partial': 10} | {'partial': 10} | 0 | 0/10 |
| P8 | u null0 | not identifiable | {'not identifiable': 9, 'inconclusive': 1} | {'not identifiable': 9, 'inconclusive': 1} | 0 | 0/10 |
| P8 | u null1 | not identifiable | {'not identifiable': 9, 'inconclusive': 1} | {'not identifiable': 9, 'inconclusive': 1} | 0 | 0/10 |
| P8 | u null2 | not identifiable | {'not identifiable': 10} | {'not identifiable': 10} | 0 | 0/10 |
| P8 | u null3 | not identifiable | {'not identifiable': 9, 'inconclusive': 1} | {'not identifiable': 9, 'inconclusive': 1} | 0 | 0/10 |
| P8 | u null4 | not identifiable | {'not identifiable': 10} | {'not identifiable': 10} | 0 | 0/10 |
| P8 | u null5 | not identifiable | {'not identifiable': 8, 'inconclusive': 2} | {'not identifiable': 8, 'inconclusive': 2} | 0 | 0/10 |
| P8 | g null | not identifiable | {'not identifiable': 10} | {'not identifiable': 10} | 0 | 0/10 |
| P10 | B1 knife-edge: a | joint only | {'joint only': 10} | {'joint only': 7, 'inconclusive': 3} | 0 | 10/10 |
| P10 | B1 knife-edge: b | identifiable | {'identifiable': 10} | {'identifiable': 10} | 0 | 10/10 |
| P10 | B2 low loading: a | joint only | {'joint only': 10} | {'inconclusive': 10} | 0 | 10/10 |
| P10 | B2 low loading: b | identifiable | {'identifiable': 10} | {'identifiable': 10} | 0 | 10/10 |
| P10 | B3 cond 0.70: a | not identifiable | {'inconclusive': 10} | {'joint only': 9, 'inconclusive': 1} | 0 | 9/10 |
| P10 | B3 cond 0.70: b | identifiable | {'identifiable': 10} | {'identifiable': 10} | 0 | 9/10 |
| P10 | B4 corr 0.80: a | joint only/partial | {'joint only': 6, 'inconclusive': 4} | {'joint only': 6, 'inconclusive': 4} | 0 | 6/10 |
| P10 | B4 corr 0.80: b | not identifiable | {'inconclusive': 10} | {'joint only': 6, 'inconclusive': 4} | 0 | 6/10 |
| P11 | log a (wide) | identifiable | {'identifiable': 10} | {'identifiable': 10} | 0 | 9/10 |
| P11 | log b (narrow) | not identifiable | {'inconclusive': 10} | {'inconclusive': 6, 'not identifiable': 4} | 0 | 9/10 |

## Part E: frozen studies re-scored with D-151 (descriptive)

### v2: 3 changed cells of 2340

| Cond | Fit | Variable | frozen | D-151 | reason | pair c | loadings |
|---|---|---|---|---|---|---|---|
|  | A|K|cylinder|press|F|expected|primary|zeta | zeta | joint only | inconclusive | joint possible | 0.957 [0.952, 0.962] | [0.35011904618699297, 0.9367052116312317] |
|  | A|G|cylinder|press|F|expected|primary|zeta | zeta | joint only | inconclusive | joint possible | 0.961 [0.957, 0.965] | [0.33671057108907426, 0.9416081941640426] |
|  | P|G|box|strike+lift|F|expected|primary|log_g | log_g | not identifiable | inconclusive | joint possible | 0.993 [0.993, 0.994] | [0.11749001663305578, 0.9930740636989591] |

### m12: 2 changed cells of 173

| Cond | Fit | Variable | frozen | D-151 | reason | pair c | loadings |
|---|---|---|---|---|---|---|---|
|  | A|G|box|lift|F|expected|primary|log_g | log_g | inconclusive | joint only |  | 0.994 [0.993, 0.994] | [0.11889649825318102, 0.9929066535697763] |
|  | A|G|cylinder|lift|F|expected|primary|log_g | log_g | inconclusive | joint only |  | 0.994 [0.994, 0.995] | [0.11993377354460184, 0.9927818944578675] |

### T: 1 changed cells of 1920

| Cond | Fit | Variable | frozen | D-151 | reason | pair c | loadings |
|---|---|---|---|---|---|---|---|
| T0 | P|K|cylinder|drop+press|F|expected|primary|zeta | zeta | inconclusive | joint only |  | 0.972 [0.967, 0.976] | [0.29499026410268253, 0.955500258547652] |

M12 HP0-2 (merged; re-run selection fixed from the frozen first run):

- frozen rule, rule i: {'n_definite': 164, 'n_cells': 188, 'a_pass': True, 'b_pass': False, 'b_lenient': {'m': True, 'mu_s': True, 'mu_r': False, 'e': True, 'k': True, 'c': True, 'mu_T': False, 'g': False, 'attached': True, 'pinned': True}, 'joint': 2}
- frozen rule, rule ii: {'n_definite': 162, 'n_cells': 188, 'a_pass': True, 'b_pass': False, 'b_lenient': {'m': True, 'mu_s': True, 'mu_r': False, 'e': True, 'k': True, 'c': True, 'mu_T': False, 'g': False, 'attached': True, 'pinned': True}, 'joint': 2}
- D-151, rule i: {'n_definite': 165, 'n_cells': 188, 'a_pass': True, 'b_pass': False, 'b_lenient': {'m': True, 'mu_s': True, 'mu_r': False, 'e': True, 'k': True, 'c': True, 'mu_T': False, 'g': True, 'attached': True, 'pinned': True}, 'joint': 3}
- D-151, rule ii: {'n_definite': 164, 'n_cells': 188, 'a_pass': True, 'b_pass': False, 'b_lenient': {'m': True, 'mu_s': True, 'mu_r': False, 'e': True, 'k': True, 'c': True, 'mu_T': False, 'g': True, 'attached': True, 'pinned': True}, 'joint': 4}

### Conditional guesses computed

| Study | Cond | Fit | Variable | c(j given partners) |
|---|---|---|---|---|
| T | T0 | A|K|box|press|F|expected|primary| | zeta | 0.861 [0.851, 0.872] |
| T | T0 | A|K|box|push|F|expected|primary| | log_mu_s | 0.904 [0.896, 0.912] |
| T | T0 | A|K|sphere|press|F|expected|primary| | zeta | 0.864 [0.851, 0.876] |
| T | T0 | P|K|box|drop+press|F|expected|primary| | zeta | 0.977 [0.972, 0.981] |
| T | T0 | P|K|box|push+press|F|expected|primary| | log_mu_s | 0.883 [0.872, 0.894] |
| T | T0 | P|K|box|push+press|F|expected|primary| | zeta | 0.903 [0.894, 0.911] |
| T | T0 | P|K|cylinder|drop+press|F|expected|primary| | zeta | 0.972 [0.966, 0.978] |
| T | T0 | P|K|cylinder|lift+press|F|expected|primary| | zeta | 0.968 [0.961, 0.973] |
| T | T0 | P|K|cylinder|push+press|F|expected|primary| | zeta | 0.877 [0.866, 0.888] |
| T | T0 | P|K|cylinder|strike+press|F|expected|primary| | zeta | 0.953 [0.947, 0.958] |
| T | T0 | P|K|sphere|drop+press|F|expected|primary| | zeta | 0.970 [0.961, 0.978] |
| T | T0 | P|K|sphere|lift+press|F|expected|primary| | zeta | 0.969 [0.961, 0.975] |
| T | T0 | P|K|sphere|push+press|F|expected|primary| | zeta | 0.901 [0.889, 0.912] |
| T | T0 | P|K|sphere|strike+press|F|expected|primary| | zeta | 0.938 [0.930, 0.945] |
| T | T0n | A|K|box|press|F|expected|primary| | zeta | 0.868 [0.857, 0.878] |
| T | T0n | A|K|box|push|F|expected|primary| | log_mu_s | 0.903 [0.895, 0.911] |
| T | T0n | A|K|sphere|press|F|expected|primary| | zeta | 0.851 [0.834, 0.866] |
| T | T0n | P|K|box|lift+press|F|expected|primary| | zeta | 0.970 [0.963, 0.976] |
| T | T0n | P|K|box|push+press|F|expected|primary| | log_mu_s | 0.883 [0.869, 0.896] |
| T | T0n | P|K|box|push+press|F|expected|primary| | zeta | 0.901 [0.893, 0.909] |
| T | T0n | P|K|box|strike+press|F|expected|primary| | zeta | 0.910 [0.901, 0.919] |
| T | T0n | P|K|cylinder|drop+press|F|expected|primary| | zeta | 0.976 [0.970, 0.981] |
| T | T0n | P|K|cylinder|lift+press|F|expected|primary| | zeta | 0.971 [0.965, 0.975] |
| T | T0n | P|K|cylinder|push+press|F|expected|primary| | zeta | 0.880 [0.870, 0.890] |
| T | T0n | P|K|cylinder|strike+press|F|expected|primary| | zeta | 0.951 [0.944, 0.958] |
| T | T0n | P|K|sphere|drop+press|F|expected|primary| | zeta | 0.967 [0.957, 0.975] |
| T | T0n | P|K|sphere|lift+press|F|expected|primary| | zeta | 0.968 [0.962, 0.973] |
| T | T0n | P|K|sphere|push+press|F|expected|primary| | zeta | 0.907 [0.895, 0.916] |
| T | T0n | P|K|sphere|strike+press|F|expected|primary| | zeta | 0.939 [0.929, 0.946] |
| T | T1 | A|K|box|press|F|expected|primary| | zeta | 0.858 [0.847, 0.868] |
| T | T1 | A|K|box|push|F|expected|primary| | log_mu_s | 0.904 [0.895, 0.911] |
| T | T1 | A|K|sphere|press|F|expected|primary| | zeta | 0.840 [0.827, 0.852] |
| T | T1 | P|K|box|drop+press|F|expected|primary| | zeta | 0.978 [0.973, 0.982] |
| T | T1 | P|K|box|lift+press|F|expected|primary| | zeta | 0.964 [0.958, 0.968] |
| T | T1 | P|K|box|push+press|F|expected|primary| | log_mu_s | 0.885 [0.873, 0.897] |
| T | T1 | P|K|box|push+press|F|expected|primary| | zeta | 0.894 [0.884, 0.902] |
| T | T1 | P|K|cylinder|drop+press|F|expected|primary| | zeta | 0.968 [0.962, 0.973] |
| T | T1 | P|K|cylinder|lift+press|F|expected|primary| | zeta | 0.963 [0.958, 0.967] |
| T | T1 | P|K|cylinder|push+press|F|expected|primary| | zeta | 0.872 [0.862, 0.882] |
| T | T1 | P|K|cylinder|strike+press|F|expected|primary| | zeta | 0.947 [0.940, 0.952] |
| T | T1 | P|K|sphere|drop+press|F|expected|primary| | zeta | 0.963 [0.956, 0.970] |
| T | T1 | P|K|sphere|lift+press|F|expected|primary| | zeta | 0.960 [0.947, 0.969] |
| T | T1 | P|K|sphere|push+press|F|expected|primary| | zeta | 0.902 [0.889, 0.911] |
| T | T1 | P|K|sphere|strike+press|F|expected|primary| | zeta | 0.933 [0.920, 0.944] |
| T | T2 | A|K|box|press|F|expected|primary| | zeta | 0.840 [0.828, 0.852] |
| T | T2 | A|K|box|push|F|expected|primary| | log_mu_s | 0.904 [0.896, 0.911] |
| T | T2 | A|K|sphere|press|F|expected|primary| | zeta | 0.821 [0.807, 0.832] |
| T | T2 | P|K|box|lift+press|F|expected|primary| | zeta | 0.973 [0.969, 0.977] |
| T | T2 | P|K|box|push+press|F|expected|primary| | log_mu_s | 0.883 [0.872, 0.895] |
| T | T2 | P|K|box|push+press|F|expected|primary| | zeta | 0.877 [0.868, 0.885] |
| T | T2 | P|K|cylinder|drop+press|F|expected|primary| | zeta | 0.978 [0.974, 0.982] |
| T | T2 | P|K|cylinder|lift+press|F|expected|primary| | zeta | 0.968 [0.963, 0.972] |
| T | T2 | P|K|cylinder|push+press|F|expected|primary| | zeta | 0.845 [0.834, 0.856] |
| T | T2 | P|K|cylinder|strike+press|F|expected|primary| | zeta | 0.932 [0.924, 0.940] |
| T | T2 | P|K|sphere|drop+press|F|expected|primary| | zeta | 0.965 [0.955, 0.973] |
| T | T2 | P|K|sphere|lift+press|F|expected|primary| | zeta | 0.969 [0.964, 0.973] |
| T | T2 | P|K|sphere|strike+press|F|expected|primary| | zeta | 0.920 [0.910, 0.928] |
| m12 | None | A|G|box|lift|F|expected|primary| | log_g | 0.856 [0.838, 0.872] |
| m12 | None | A|G|cylinder|lift|F|expected|primary| | log_g | 0.860 [0.845, 0.874] |
| m12 | None | A|K|box|press|F|expected|primary| | zeta | 0.869 [0.858, 0.879] |
| m12 | None | A|K|box|push|F|expected|primary| | log_mu_s | 0.906 [0.898, 0.914] |
| v2 | None | A|G|box|lift|F|expected|primary| | log_g | 0.755 [0.723, 0.786] |
| v2 | None | A|G|box|press|F|expected|primary| | zeta | 0.840 [0.824, 0.854] |
| v2 | None | A|G|box|press|F|optimistic|primary| | zeta | 0.954 [0.948, 0.959] |
| v2 | None | A|G|cylinder|press|F|expected|primary| | zeta | 0.762 [0.737, 0.783] |
| v2 | None | A|G|cylinder|press|F|optimistic|primary| | zeta | 0.867 [0.850, 0.883] |
| v2 | None | A|G|sphere|press|F|expected|primary| | zeta | 0.852 [0.833, 0.870] |
| v2 | None | A|G|sphere|press|F|optimistic|primary| | zeta | 0.949 [0.937, 0.958] |
| v2 | None | A|K|box|press|F|optimistic|primary| | zeta | 0.952 [0.943, 0.959] |
| v2 | None | A|K|box|push|F|optimistic|primary| | log_mu_s | 0.938 [0.932, 0.943] |
| v2 | None | A|K|cylinder|press|F|expected|primary| | zeta | 0.767 [0.741, 0.792] |
| v2 | None | A|K|sphere|press|F|optimistic|primary| | zeta | 0.954 [0.947, 0.959] |
| v2 | None | P|G|box|lift+press|F|expected|primary| | log_g | 0.696 [0.665, 0.721] |
| v2 | None | P|G|box|push+lift|F|expected|primary| | log_g | 0.703 [0.673, 0.731] |
| v2 | None | P|G|box|push+press|F|expected|primary| | zeta | 0.877 [0.865, 0.889] |
| v2 | None | P|G|box|strike+lift|F|expected|primary| | log_g | 0.698 [0.668, 0.729] |
| v2 | None | P|G|box|strike+press|F|expected|primary| | zeta | 0.873 [0.856, 0.889] |
| v2 | None | P|G|cylinder|drop+press|F|expected|primary| | zeta | 0.955 [0.947, 0.962] |
| v2 | None | P|G|cylinder|lift+press|F|expected|primary| | zeta | 0.939 [0.929, 0.948] |
| v2 | None | P|G|cylinder|push+press|F|expected|primary| | zeta | 0.849 [0.830, 0.866] |
| v2 | None | P|G|cylinder|strike+press|F|expected|primary| | zeta | 0.940 [0.932, 0.947] |
| v2 | None | P|K|box|drop+press|F|expected|primary| | zeta | 0.970 [0.959, 0.976] |
| v2 | None | P|K|box|lift+press|F|expected|primary| | zeta | 0.951 [0.943, 0.958] |
| v2 | None | P|K|cylinder|drop+press|F|expected|primary| | zeta | 0.958 [0.947, 0.967] |
| v2 | None | P|K|cylinder|lift+press|F|expected|primary| | zeta | 0.951 [0.940, 0.959] |
| v2 | None | P|K|cylinder|push+press|F|expected|primary| | zeta | 0.865 [0.852, 0.880] |
| v2 | None | P|K|cylinder|strike+press|F|expected|primary| | zeta | 0.936 [0.921, 0.948] |
| v2 | None | P|K|sphere|lift+press|F|expected|primary| | zeta | 0.957 [0.949, 0.964] |

## Part R: robust re-test on fresh sentinels (E0b-G3)

Default gate failures: 14 fits (A|K|box|drop|F|expected|primary|, A|K|box|drop|V|expected|primary|, P|K|box|drop+press|F|expected|primary|, P|K|box|lift+drop|F|expected|primary|, P|K|box|push+drop|F|expected|primary|). Robust worst gap: -0.033.

### Certificate flips

| Cond | Fit | Variable | default | robust | cond default | cond robust | chosen |
|---|---|---|---|---|---|---|---|

### Joint candidates (conditional guess computed)

| Cond | Fit | Variable | cond default | cond robust | cert default | cert robust |
|---|---|---|---|---|---|---|
| T0 | A|K|box|press|F|expected|primary| | zeta | 0.862 [0.852, 0.872] | 0.862 [0.852, 0.872] | True | True |
| T0 | A|K|sphere|press|F|expected|primary| | zeta | 0.868 [0.856, 0.879] | 0.868 [0.856, 0.879] | True | True |
| T0 | P|K|box|push+press|F|expected|primary| | log_mu_s | 0.882 [0.870, 0.893] | 0.882 [0.870, 0.893] | True | True |
| T0 | P|K|box|push+press|F|expected|primary| | zeta | 0.900 [0.890, 0.909] | 0.901 [0.891, 0.909] | True | True |
| T0 | P|K|box|lift+press|F|expected|primary| | zeta | 0.974 [0.969, 0.977] | 0.974 [0.969, 0.977] | True | True |
| T0 | P|K|box|drop+press|F|expected|primary| | zeta | 0.977 [0.974, 0.980] | 0.977 [0.974, 0.980] | True | True |
| T0 | P|K|cylinder|push+press|F|expected|primary| | zeta | 0.880 [0.871, 0.889] | 0.880 [0.871, 0.889] | True | True |
| T0 | P|K|cylinder|strike+press|F|expected|primary| | zeta | 0.954 [0.949, 0.960] | 0.955 [0.949, 0.960] | True | True |
| T0 | P|K|cylinder|lift+press|F|expected|primary| | zeta | 0.968 [0.960, 0.973] | 0.968 [0.960, 0.973] | True | True |
| T0 | P|K|cylinder|drop+press|F|expected|primary| | zeta | 0.973 [0.966, 0.978] | 0.973 [0.966, 0.978] | True | True |
| T0 | P|K|sphere|push+press|F|expected|primary| | zeta | 0.902 [0.891, 0.911] | 0.902 [0.891, 0.911] | True | True |
| T0 | P|K|sphere|strike+press|F|expected|primary| | zeta | 0.935 [0.923, 0.945] | 0.935 [0.923, 0.945] | True | True |
| T0 | P|K|sphere|lift+press|F|expected|primary| | zeta | 0.968 [0.961, 0.974] | 0.968 [0.961, 0.974] | True | True |
| T0 | P|K|sphere|drop+press|F|expected|primary| | zeta | 0.971 [0.964, 0.977] | 0.971 [0.965, 0.977] | True | True |
| T0n | A|K|box|push|F|expected|primary| | log_mu_s | 0.907 [0.899, 0.914] | 0.907 [0.899, 0.914] | True | True |
| T0n | A|K|box|press|F|expected|primary| | zeta | 0.869 [0.859, 0.878] | 0.869 [0.859, 0.878] | True | True |
| T0n | A|K|sphere|press|F|expected|primary| | zeta | 0.856 [0.841, 0.870] | 0.856 [0.840, 0.870] | True | True |
| T0n | P|K|box|push+press|F|expected|primary| | zeta | 0.898 [0.890, 0.906] | 0.898 [0.890, 0.906] | True | True |
| T0n | P|K|box|lift+press|F|expected|primary| | zeta | 0.973 [0.969, 0.977] | 0.973 [0.969, 0.977] | True | True |
| T0n | P|K|cylinder|push+press|F|expected|primary| | zeta | 0.883 [0.873, 0.893] | 0.883 [0.873, 0.893] | True | True |
| T0n | P|K|cylinder|strike+press|F|expected|primary| | zeta | 0.951 [0.942, 0.959] | 0.951 [0.942, 0.959] | True | True |
| T0n | P|K|cylinder|lift+press|F|expected|primary| | zeta | 0.968 [0.963, 0.972] | 0.968 [0.963, 0.972] | True | True |
| T0n | P|K|cylinder|drop+press|F|expected|primary| | zeta | 0.977 [0.971, 0.981] | 0.977 [0.971, 0.981] | True | True |
| T0n | P|K|sphere|push+press|F|expected|primary| | zeta | 0.909 [0.899, 0.918] | 0.909 [0.899, 0.917] | True | True |
| T0n | P|K|sphere|strike+press|F|expected|primary| | zeta | 0.936 [0.925, 0.945] | 0.935 [0.925, 0.945] | True | True |
| T0n | P|K|sphere|lift+press|F|expected|primary| | zeta | 0.969 [0.962, 0.974] | 0.969 [0.962, 0.974] | True | True |
| T0n | P|K|sphere|drop+press|F|expected|primary| | zeta | 0.967 [0.956, 0.974] | 0.967 [0.956, 0.974] | True | True |
| T1 | A|K|box|push|F|expected|primary| | log_mu_s | 0.907 [0.899, 0.914] | 0.907 [0.899, 0.914] | True | True |
| T1 | A|K|box|press|F|expected|primary| | zeta | 0.855 [0.845, 0.866] | 0.855 [0.845, 0.866] | True | True |
| T1 | A|K|sphere|press|F|expected|primary| | zeta | 0.848 [0.837, 0.859] | 0.848 [0.837, 0.859] | True | True |
| T1 | P|K|box|push+press|F|expected|primary| | zeta | 0.892 [0.883, 0.900] | 0.892 [0.883, 0.900] | True | True |
| T1 | P|K|box|lift+press|F|expected|primary| | zeta | 0.966 [0.960, 0.971] | 0.966 [0.960, 0.971] | True | True |
| T1 | P|K|cylinder|push+press|F|expected|primary| | zeta | 0.876 [0.866, 0.885] | 0.876 [0.866, 0.885] | True | True |
| T1 | P|K|cylinder|strike+press|F|expected|primary| | zeta | 0.947 [0.940, 0.953] | 0.947 [0.940, 0.953] | True | True |
| T1 | P|K|cylinder|lift+press|F|expected|primary| | zeta | 0.963 [0.958, 0.966] | 0.963 [0.958, 0.966] | True | True |
| T1 | P|K|cylinder|drop+press|F|expected|primary| | zeta | 0.967 [0.961, 0.972] | 0.967 [0.961, 0.972] | True | True |
| T1 | P|K|sphere|push+press|F|expected|primary| | zeta | 0.901 [0.889, 0.912] | 0.901 [0.889, 0.911] | True | True |
| T1 | P|K|sphere|strike+press|F|expected|primary| | zeta | 0.934 [0.923, 0.943] | 0.934 [0.923, 0.943] | True | True |
| T1 | P|K|sphere|lift+press|F|expected|primary| | zeta | 0.963 [0.952, 0.972] | 0.964 [0.952, 0.972] | True | True |
| T1 | P|K|sphere|drop+press|F|expected|primary| | zeta | 0.962 [0.951, 0.969] | 0.962 [0.951, 0.969] | True | True |
| T2 | A|K|box|push|F|expected|primary| | log_mu_s | 0.906 [0.898, 0.913] | 0.906 [0.898, 0.913] | True | True |
| T2 | A|K|box|press|F|expected|primary| | zeta | 0.843 [0.832, 0.853] | 0.843 [0.832, 0.853] | True | True |
| T2 | A|K|sphere|press|F|expected|primary| | zeta | 0.832 [0.819, 0.844] | 0.832 [0.819, 0.844] | True | True |
| T2 | P|K|box|lift+press|F|expected|primary| | zeta | 0.971 [0.964, 0.975] | 0.971 [0.964, 0.975] | True | True |
| T2 | P|K|cylinder|push+press|F|expected|primary| | zeta | 0.843 [0.832, 0.855] | 0.843 [0.832, 0.855] | True | True |
| T2 | P|K|cylinder|strike+press|F|expected|primary| | zeta | 0.932 [0.922, 0.940] | 0.932 [0.922, 0.940] | True | True |
| T2 | P|K|cylinder|lift+press|F|expected|primary| | zeta | 0.966 [0.959, 0.971] | 0.966 [0.959, 0.971] | True | True |
| T2 | P|K|cylinder|drop+press|F|expected|primary| | zeta | 0.981 [0.977, 0.985] | 0.981 [0.977, 0.985] | True | True |
| T2 | P|K|sphere|push+press|F|expected|primary| | zeta | 0.883 [0.871, 0.893] | 0.883 [0.871, 0.893] | True | True |
| T2 | P|K|sphere|strike+press|F|expected|primary| | zeta | 0.917 [0.906, 0.926] | 0.917 [0.906, 0.926] | True | True |
| T2 | P|K|sphere|lift+press|F|expected|primary| | zeta | 0.967 [0.957, 0.973] | 0.967 [0.957, 0.973] | True | True |
| T2 | P|K|sphere|drop+press|F|expected|primary| | zeta | 0.967 [0.956, 0.975] | 0.967 [0.956, 0.975] | True | True |
