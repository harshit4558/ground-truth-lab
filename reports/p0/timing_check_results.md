# E0b-T: sensor-timing check, results

> **Scope (S4).** These results describe what is learnable **in principle** in the simulator under stated noise models, and validate the environment. They are **not** evidence that the Ground Truth model can learn these properties.

Generated 2026-12-21 03:41 (wall clock 16.7 min). Script SHA-256 `4b772551d7d603c0…`. Pre-registration: `timing_check.md` §1 (SHA-256 `150247404e41f7dd…`). n_train = 10000, n_test = 2000.

## Primary outcome (§1.5)

**T1: SENSITIVE** — 15 of the 16 atlas certificates (identifiable or joint) are T0 certificates and so testable for certificate loss. T2 (descriptive): SENSITIVE.

T1 event cells: ['A sphere push V c_ecc', 'A sphere drop V log_tau']. T2: ['A cylinder press F zeta', 'A sphere push V c_ecc', 'A sphere push F c_ecc', 'A sphere strike V c_ecc', 'A sphere drop V log_tau']. T0n: none.

Atlas certificates: A box push F log_m: atlas identifiable, T0 identifiable; A box push F log_mu_s: atlas joint only, T0 joint only; A box lift F log_m: atlas identifiable, T0 identifiable; A box press F zeta: atlas joint only, T0 joint only; A box press F log_tau: atlas identifiable, T0 identifiable; A cylinder push F log_m: atlas identifiable, T0 identifiable; A cylinder strike F log_m: atlas identifiable, T0 identifiable; A cylinder lift F log_m: atlas identifiable, T0 identifiable; A cylinder press F log_tau: atlas identifiable, T0 identifiable; A sphere push V c_ecc: atlas identifiable, T0 identifiable; A sphere push F log_m: atlas identifiable, T0 identifiable; A sphere push F c_ecc: atlas identifiable, T0 identifiable; A sphere strike F log_m: atlas identifiable, T0 identifiable; A sphere strike F log_tau: atlas identifiable, T0 inconclusive; A sphere lift F log_m: atlas identifiable, T0 identifiable; A sphere press F log_tau: atlas identifiable, T0 identifiable.

Paired T0n → T1 verdict changes, in-scope cells (descriptive): {'lost': 13, 'same': 126, 'gained': 15}.

| Comparison | Tested cells | Gate-removed | Events | Certificate losses | Downgrades / contradictions ↓ | Material losses | Material gains | Upgrades / contradictions ↑ | Lost / gained (no event) |
|---|---|---|---|---|---|---|---|---|---|
| T0 → T0n | 113 | 0 | **0** | 0 | 0 | 0 | 0 | 0 | 7 / 0 |
| T0 → T1 | 113 | 0 | **2** | 1 | 0 | 1 | 0 | 0 | 4 / 0 |
| T0 → T2 | 113 | 0 | **5** | 2 | 2 | 5 | 0 | 0 | 3 / 0 |

Tested cells: in-scope HP0-2 cells definite in both the atlas and T0 (§1.4).

## Events and changes, per cell (tested cells; all comparisons)

| Fit | Variable | Atlas | T0 | T0n | T1 | T2 | Guess T0 | Guess T0n | Guess T1 | Guess T2 | Event in |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A box push V | log_m | not identifiable | not identifiable | not identifiable | inconclusive | not identifiable | 0.01 [-0.04, 0.05] | 0.01 [-0.03, 0.05] | 0.01 [-0.04, 0.05] | 0.00 [-0.04, 0.05] | — |
| A cylinder strike V | zeta | not identifiable | not identifiable | inconclusive | not identifiable | not identifiable | -0.01 [-0.04, 0.04] | -0.00 [-0.04, 0.04] | -0.00 [-0.04, 0.04] | -0.01 [-0.05, 0.03] | — |
| A cylinder strike F | log_mu_T | not identifiable | not identifiable | not identifiable | inconclusive | not identifiable | 0.03 [-0.01, 0.07] | 0.03 [-0.01, 0.07] | 0.03 [-0.01, 0.07] | 0.02 [-0.02, 0.06] | — |
| A cylinder press F | log_mu_s | not identifiable | not identifiable | inconclusive | not identifiable | not identifiable | -0.03 [-0.07, 0.01] | -0.04 [-0.08, 0.01] | -0.04 [-0.09, 0.01] | -0.02 [-0.06, 0.02] | — |
| A cylinder press F | log_mu_r | not identifiable | not identifiable | inconclusive | not identifiable | not identifiable | 0.02 [-0.02, 0.06] | 0.03 [-0.01, 0.07] | 0.03 [-0.01, 0.07] | 0.02 [-0.02, 0.06] | — |
| A cylinder press F | zeta | partial | partial | inconclusive | partial | inconclusive | 0.33 [0.30, 0.37] | 0.37 [0.34, 0.41] | 0.34 [0.31, 0.38] | 0.26 [0.22, 0.29] | T2 |
| A cylinder press F | c_x | not identifiable | not identifiable | inconclusive | not identifiable | not identifiable | -0.02 [-0.07, 0.02] | -0.03 [-0.07, 0.01] | -0.03 [-0.07, 0.01] | -0.03 [-0.07, 0.01] | — |
| A cylinder press F | c_y | not identifiable | not identifiable | inconclusive | not identifiable | not identifiable | 0.02 [-0.02, 0.06] | 0.03 [-0.01, 0.06] | 0.03 [-0.01, 0.06] | 0.03 [-0.01, 0.06] | — |
| A cylinder press F | log_mu_T | not identifiable | not identifiable | inconclusive | not identifiable | not identifiable | -0.01 [-0.06, 0.03] | -0.01 [-0.06, 0.03] | -0.01 [-0.06, 0.03] | -0.01 [-0.06, 0.02] | — |
| A sphere push V | c_ecc | identifiable | identifiable | identifiable | inconclusive | partial | 0.77 [0.75, 0.79] | 0.78 [0.76, 0.80] | 0.72 [0.70, 0.74] | 0.54 [0.51, 0.57] | T1, T2 |
| A sphere push F | c_ecc | identifiable | identifiable | identifiable | identifiable | inconclusive | 0.82 [0.80, 0.84] | 0.82 [0.81, 0.84] | 0.79 [0.78, 0.81] | 0.71 [0.69, 0.73] | T2 |
| A sphere strike V | c_ecc | partial | partial | partial | inconclusive | inconclusive | 0.34 [0.30, 0.37] | 0.35 [0.31, 0.38] | 0.29 [0.25, 0.33] | 0.24 [0.20, 0.28] | T2 |
| A sphere drop V | log_tau | partial | partial | partial | partial | not identifiable | 0.45 [0.42, 0.48] | 0.42 [0.38, 0.45] | 0.38 [0.35, 0.41] | 0.11 [0.08, 0.15] | T1, T2 |

## Untested in-scope cells (inconclusive in the atlas or under T0)

| Fit | Variable | Atlas | T0 |
|---|---|---|---|
| A box strike V | log_mu_s | inconclusive | partial |
| A box strike V | log_tau | inconclusive | inconclusive |
| A box strike F | log_m | inconclusive | inconclusive |
| A box strike F | log_mu_s | inconclusive | partial |
| A box strike F | zeta | not identifiable | inconclusive |
| A box lift F | log_mu_s | inconclusive | inconclusive |
| A box lift F | zeta | inconclusive | not identifiable |
| A box lift F | log_tau | inconclusive | not identifiable |
| A box lift F | c_x | inconclusive | inconclusive |
| A box lift F | c_y | inconclusive | inconclusive |
| A box lift F | log_mu_T | inconclusive | not identifiable |
| A box drop V | log_m | not identifiable | inconclusive |
| A box drop V | log_mu_s | not identifiable | inconclusive |
| A box drop V | zeta | not identifiable | inconclusive |
| A box drop V | log_tau | inconclusive | inconclusive |
| A box drop V | c_x | not identifiable | inconclusive |
| A box drop V | c_y | not identifiable | inconclusive |
| A box drop V | log_mu_T | not identifiable | inconclusive |
| A box press F | log_m | inconclusive | partial |
| A cylinder push V | log_mu_s | partial | inconclusive |
| A cylinder push F | log_mu_s | partial | inconclusive |
| A cylinder strike V | log_mu_s | inconclusive | inconclusive |
| A cylinder strike F | log_mu_s | inconclusive | identifiable |
| A cylinder strike F | log_tau | inconclusive | inconclusive |
| A cylinder strike F | c_x | partial | inconclusive |
| A cylinder strike F | c_y | inconclusive | inconclusive |
| A cylinder drop V | log_tau | partial | inconclusive |
| A cylinder press F | log_m | inconclusive | inconclusive |
| A sphere push V | log_mu_s | inconclusive | inconclusive |
| A sphere push V | log_mu_r | not identifiable | inconclusive |
| A sphere push F | log_mu_s | partial | inconclusive |
| A sphere strike V | log_m | inconclusive | partial |
| A sphere strike V | log_mu_s | inconclusive | inconclusive |
| A sphere strike V | log_mu_r | inconclusive | partial |
| A sphere strike F | log_tau | identifiable | inconclusive |
| A sphere lift F | log_mu_s | not identifiable | inconclusive |
| A sphere lift F | log_mu_r | not identifiable | inconclusive |
| A sphere lift F | zeta | not identifiable | inconclusive |
| A sphere lift F | log_tau | not identifiable | inconclusive |
| A sphere lift F | c_ecc | not identifiable | inconclusive |
| A sphere lift F | log_mu_T | not identifiable | inconclusive |

## HP0-2-style recount within scope (descriptive)

| Condition | definite / cells | variables identifiable or joint (lenient) |
|---|---|---|
| T0 | 122 / 154 | m, mu_s, e, k, c |
| T0n | 125 / 154 | m, mu_s, e, k, c |
| T1 | 127 / 154 | m, mu_s, e, k, c |
| T2 | 130 / 154 | m, mu_s, e, k, c |

## Replication: T0 (fresh seeds) vs the reported E0b v2 atlas (rule ii)

In-scope HP0-2 cells: {'same': 124, 'gained': 9, 'lost': 20, 'upgrade': 1}. All compared cells: {'same': 378, 'gained': 42, 'lost': 55, 'upgrade': 5}.

## Secondary (Q3): unmodelled timing (guess trained on T0, scored on T1 / T2)

Cells with T0 guess lower CI ≥ 0.75; the T0-trained guess re-scored on T0 equals the T0 GUESS cell (asserted). Fragile = lower CI under the delayed data < 0.75.

| Fit | Variable | Guess T0 | T0-trained on T1 (Δ) | T0-trained on T2 (Δ) | Fragile T1 | Fragile T2 |
|---|---|---|---|---|---|---|
| box push F | log_m | 0.77 [0.76, 0.79] | 0.78 [0.76, 0.79] (+0.00) | 0.77 [0.75, 0.78] (-0.00) |  |  |
| box lift F | log_m | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] (-0.00) | 1.00 [1.00, 1.00] (-0.00) |  |  |
| box drop F | log_m | 0.98 [0.98, 0.98] | 0.98 [0.97, 0.98] (-0.00) | 0.91 [0.91, 0.92] (-0.07) |  |  |
| box press F | log_tau | 0.87 [0.87, 0.88] | 0.87 [0.86, 0.88] (-0.00) | 0.85 [0.84, 0.86] (-0.02) |  |  |
| cylinder push F | log_m | 0.83 [0.82, 0.84] | 0.83 [0.81, 0.84] (-0.00) | 0.81 [0.80, 0.82] (-0.02) |  |  |
| cylinder strike F | log_m | 0.94 [0.93, 0.94] | 0.94 [0.93, 0.94] (+0.00) | 0.89 [0.88, 0.90] (-0.05) |  |  |
| cylinder strike F | log_mu_s | 0.77 [0.76, 0.79] | 0.75 [0.73, 0.77] (-0.02) | 0.66 [0.64, 0.68] (-0.11) | yes | yes |
| cylinder lift F | log_m | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] (-0.00) | 1.00 [1.00, 1.00] (-0.00) |  |  |
| cylinder drop F | log_m | 0.98 [0.98, 0.99] | 0.98 [0.98, 0.99] (-0.00) | 0.94 [0.93, 0.94] (-0.05) |  |  |
| cylinder press F | log_tau | 0.88 [0.87, 0.88] | 0.87 [0.87, 0.88] (-0.00) | 0.86 [0.85, 0.87] (-0.02) |  |  |
| sphere push V | c_ecc | 0.77 [0.75, 0.79] | 0.60 [0.58, 0.64] (-0.17) | 0.17 [0.12, 0.23] (-0.60) | yes | yes |
| sphere push F | log_m | 0.90 [0.89, 0.91] | 0.89 [0.88, 0.90] (-0.01) | 0.86 [0.85, 0.87] (-0.04) |  |  |
| sphere push F | c_ecc | 0.82 [0.80, 0.84] | 0.70 [0.68, 0.73] (-0.12) | 0.42 [0.38, 0.46] (-0.40) | yes | yes |
| sphere strike F | log_m | 0.96 [0.95, 0.96] | 0.94 [0.93, 0.94] (-0.02) | 0.82 [0.81, 0.83] (-0.14) |  |  |
| sphere lift F | log_m | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] (-0.00) | 1.00 [1.00, 1.00] (-0.00) |  |  |
| sphere drop F | log_m | 0.97 [0.97, 0.98] | 0.96 [0.95, 0.96] (-0.02) | 0.73 [0.70, 0.75] (-0.24) |  | yes |
| sphere press F | log_tau | 0.84 [0.83, 0.85] | 0.84 [0.83, 0.85] (+0.00) | 0.84 [0.83, 0.85] (-0.01) |  |  |

## Sentinels

| Condition | Sentinel | c true | guess mean ± sd | hybrid verdicts | MDN cal | ABC cal |
|---|---|---|---|---|---|---|
| T0 | s_pos | 0.917 | 0.916 ± 0.006 | {'identifiable': 60} | 54/60 | 52/60 |
| T0 | s_null | 0.000 | -0.014 ± 0.056 | {'not identifiable': 57, 'inconclusive': 3} | 54/60 | 50/60 |
| T0 | s_unull | 0.000 | 0.001 ± 0.018 | {'not identifiable': 60} | 59/60 | 51/60 |
| T0 | s_mid | 0.803 | 0.792 ± 0.008 | {'identifiable': 60} | 57/60 | 54/60 |
| T0n | s_pos | 0.917 | 0.912 ± 0.019 | {'identifiable': 58, 'inconclusive': 2} | 49/60 | 52/60 |
| T0n | s_null | 0.000 | -0.038 ± 0.140 | {'not identifiable': 58, 'inconclusive': 2} | 56/60 | 54/60 |
| T0n | s_unull | 0.000 | 0.001 ± 0.019 | {'not identifiable': 60} | 58/60 | 49/60 |
| T0n | s_mid | 0.803 | 0.792 ± 0.009 | {'identifiable': 60} | 56/60 | 55/60 |
| T1 | s_pos | 0.917 | 0.912 ± 0.030 | {'identifiable': 59, 'inconclusive': 1} | 50/60 | 51/60 |
| T1 | s_null | 0.000 | -0.057 ± 0.220 | {'not identifiable': 58, 'inconclusive': 2} | 57/60 | 49/60 |
| T1 | s_unull | 0.000 | 0.001 ± 0.018 | {'not identifiable': 60} | 59/60 | 50/60 |
| T1 | s_mid | 0.803 | 0.792 ± 0.009 | {'identifiable': 60} | 54/60 | 53/60 |
| T2 | s_pos | 0.917 | 0.895 ± 0.104 | {'identifiable': 57, 'inconclusive': 3} | 51/60 | 51/60 |
| T2 | s_null | 0.000 | -0.108 ± 0.458 | {'not identifiable': 59, 'inconclusive': 1} | 57/60 | 48/60 |
| T2 | s_unull | 0.000 | 0.002 ± 0.018 | {'not identifiable': 58, 'inconclusive': 2} | 58/60 | 54/60 |
| T2 | s_mid | 0.803 | 0.792 ± 0.009 | {'identifiable': 60} | 53/60 | 58/60 |

## Data checks (§1.6)

θ and abort flags equal across conditions; T0/T0n delays 0; T1/T2 delays within range (asserted). Abort rates:

- box: push 0.000, strike 0.014, lift 0.000, drop 0.000, press 0.000
- cylinder: push 0.000, strike 0.032, lift 0.000, drop 0.000, press 0.000
- sphere: push 0.000, strike 0.054, lift 0.000, drop 0.000, press 0.000
