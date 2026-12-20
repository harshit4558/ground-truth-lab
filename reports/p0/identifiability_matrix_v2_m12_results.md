# E0b v2: M = 12,000 re-run of inconclusive HP0-2 cells (D-144)

> **Scope (S4).** These results describe what is learnable **in principle** in the simulator under stated noise models, and validate the environment. They are **not** evidence that the Ground Truth model can learn these properties.

Generated 2026-12-20 22:23 (wall clock 0.7 min). Script SHA-256 `34610eec7fcc040a…`. Pre-registration: `identifiability_matrix_v2.md` §3.

Re-run fits: 26 (× 3 methods), n_train = 10000, n_test = 2000.

D-139 secondary figures are **first-run only** (§2.2); they were not re-run.

## HP0-2 after the re-run (hybrid rule)

**Decisive (§3.3: a criterion passes only under both rules):** (a) PASS; (b) FAIL; **HP0-2 overall: FAIL**.

- Rule (ii), all 114 HP0-2 cells in the re-run fits re-scored: (a) **162 / 188 = 86.2%** PASS; (b) FAIL. Inconclusive reasons: {'straddle': 12, 'calibration': 9, 'near-threshold': 5}.

Rule (i), only the first-run inconclusive cells replaced:

- (a) definite: **164 / 188 = 87.2%** (criterion ≥ 80%): **PASS**. Inconclusive reasons: {'straddle': 12, 'calibration': 8, 'near-threshold': 4}.
- (b) every variable identifiable or joint by ≥ 1 set: **FAIL**
- **HP0-2 overall: FAIL**

| Variable | Lenient | Strict | Identified by |
|---|---|---|---|
| m | yes | yes | drop F (box); drop F (cylinder); drop F (sphere); drop+press F (box); drop+press F (cylinder); drop+press F (sphere) … |
| mu_s | yes | no | push+drop F (box); push+drop F (cylinder); push+lift F (box); push+lift F (cylinder); push+strike F (cylinder); strike+drop F (cylinder) … |
| mu_r | NO | no |  |
| e | yes | yes | drop+press F (box); drop+press F (cylinder); lift+press F (box); lift+press F (cylinder); lift+press F (sphere); press F (box) … |
| k | yes | yes | drop+press F (box); drop+press F (cylinder); drop+press F (sphere); lift+press F (box); lift+press F (cylinder); lift+press F (sphere) … |
| c | yes | no | push F (sphere); push V (sphere); push+drop F (sphere); push+lift F (sphere); push+press F (sphere); push+strike F (sphere) |
| mu_T | NO | no |  |
| g | NO | no |  |
| attached | yes | yes | push F (mixed); push V (mixed) |
| pinned | yes | yes | lift F (mixed); lift V (mixed); nudge_pair F (mixed); nudge_pair V (mixed); push F (mixed); push V (mixed) … |

Re-run accounting: {'replaced': 47, 'now_definite': 23, 'hp02_adjacent_change': 3, 'hp02_same': 62, 'supp_same': 39, 'still_inconclusive': 24, 'hp02_definite_vs_inconclusive': 2, 'supp_definite_vs_inconclusive': 20, 'ii_replaced': 114}

## Re-run cells (first-run inconclusive HP0-2 cells)

| Fit | Variable | Theory | First run | Re-run | Guess first | Guess [lo, hi] | MDN [lo, hi] | ABC [lo, hi] | cal M/A |
|---|---|---|---|---|---|---|---|---|---|
| A K box push F | log_m | joint only | ? (straddle) | identifiable | 0.74 | 0.79 [0.77, 0.80] | 0.78 [0.72, 0.83] | 0.75 [0.70, 0.81] | 1/0 |
| A K box strike V | log_mu_s | identifiable | ? (straddle) | inconclusive (straddle) | 0.21 | 0.28 [0.24, 0.32] | 0.27 [0.21, 0.33] | 0.25 [0.19, 0.31] | 1/1 |
| A K box strike V | log_tau | partial | ? (straddle) | inconclusive (straddle) | 0.20 | 0.27 [0.24, 0.31] | 0.20 [0.14, 0.25] | 0.19 [0.13, 0.25] | 1/1 |
| A K box strike V | c_y | partial | ? (calibration) | not identifiable | 0.17 | 0.19 [0.15, 0.23] | 0.13 [0.07, 0.18] | 0.02 [-0.03, 0.08] | 1/1 |
| A K box strike F | log_m | identifiable | ? (near-threshold) | inconclusive (straddle) | 0.71 | 0.72 [0.69, 0.74] | 0.70 [0.64, 0.77] | 0.67 [0.61, 0.73] | 1/0 |
| A K box strike F | log_mu_s | identifiable | ? (straddle) | inconclusive (straddle) | 0.23 | 0.28 [0.24, 0.32] | 0.28 [0.22, 0.34] | 0.27 [0.21, 0.33] | 1/0 |
| A K box strike F | log_tau | partial | ? (straddle) | partial | 0.28 | 0.34 [0.30, 0.38] | 0.27 [0.20, 0.33] | 0.28 [0.22, 0.34] | 1/0 |
| A K box lift F | log_mu_s | not identifiable | ? (calibration) | inconclusive (calibration) | -0.02 | 0.03 [-0.02, 0.06] | 0.01 [-0.04, 0.07] | 0.04 [-0.01, 0.10] | 0/0 |
| A K box lift F | zeta | not identifiable | ? (calibration) | inconclusive (calibration) | -0.01 | -0.01 [-0.04, 0.03] | 0.06 [0.01, 0.11] | 0.05 [-0.00, 0.11] | 0/0 |
| A K box lift F | log_tau | not identifiable | ? (calibration) | inconclusive (calibration) | 0.01 | 0.02 [-0.03, 0.06] | 0.03 [-0.02, 0.08] | 0.04 [-0.02, 0.09] | 0/0 |
| A K box lift F | c_x | identifiable | ? (calibration) | inconclusive (calibration) | 0.65 | 0.63 [0.60, 0.65] | 0.65 [0.58, 0.71] | 0.60 [0.54, 0.66] | 0/0 |
| A K box lift F | c_y | identifiable | ? (calibration) | inconclusive (calibration) | 0.65 | 0.62 [0.59, 0.64] | 0.64 [0.58, 0.71] | 0.57 [0.51, 0.64] | 0/0 |
| A K box lift F | log_mu_T | not identifiable | ? (calibration) | inconclusive (calibration) | -0.04 | -0.01 [-0.05, 0.03] | 0.05 [-0.00, 0.11] | 0.03 [-0.03, 0.08] | 0/0 |
| A K box drop V | log_tau | joint only | ? (straddle) | inconclusive (straddle) | 0.15 | 0.19 [0.15, 0.22] | 0.19 [0.14, 0.25] | 0.22 [0.17, 0.28] | 1/1 |
| A K box press F | log_m | not identifiable | ? (straddle) | inconclusive (straddle) | 0.28 | 0.27 [0.22, 0.31] | 0.24 [0.18, 0.30] | 0.36 [0.30, 0.41] | 1/1 |
| A K box press F | zeta | partial | ? (joint possible) | joint only | 0.43 | 0.46 [0.42, 0.49] | 0.46 [0.40, 0.51] | 0.49 [0.43, 0.55] | 1/1 |
| A K cylinder strike V | log_mu_s | identifiable | ? (straddle) | inconclusive (near-threshold) | 0.69 | 0.69 [0.67, 0.72] | 0.68 [0.62, 0.74] | 0.69 [0.63, 0.74] | 0/1 |
| A K cylinder strike F | log_mu_s | identifiable | ? (straddle) | inconclusive (straddle) | 0.75 | 0.77 [0.75, 0.79] | 0.75 [0.69, 0.80] | 0.77 [0.71, 0.83] | 1/1 |
| A K cylinder strike F | log_tau | partial | ? (near-threshold) | inconclusive (near-threshold) | 0.59 | 0.62 [0.60, 0.65] | 0.59 [0.53, 0.65] | 0.61 [0.55, 0.67] | 1/1 |
| A K cylinder lift F | c_x | identifiable | ? (calibration) | partial | 0.53 | 0.52 [0.49, 0.55] | 0.53 [0.47, 0.60] | 0.49 [0.43, 0.56] | 1/1 |
| A K cylinder press F | log_m | not identifiable | ? (straddle) | inconclusive (straddle) | 0.11 | 0.23 [0.20, 0.27] | 0.06 [0.01, 0.12] | 0.26 [0.20, 0.32] | 1/1 |
| A K sphere push V | c_ecc | identifiable | ? (straddle) | identifiable | 0.76 | 0.78 [0.76, 0.80] | 0.78 [0.71, 0.84] | 0.81 [0.75, 0.87] | 1/0 |
| A K sphere strike V | log_m | not identifiable | ? (straddle) | inconclusive (straddle) | 0.28 | 0.28 [0.24, 0.31] | 0.27 [0.21, 0.33] | 0.29 [0.23, 0.35] | 1/0 |
| A K sphere strike V | log_mu_s | identifiable | ? (straddle) | inconclusive (straddle) | 0.24 | 0.24 [0.20, 0.27] | 0.22 [0.17, 0.28] | 0.26 [0.20, 0.32] | 1/0 |
| A K sphere strike V | log_mu_r | identifiable | ? (straddle) | inconclusive (calibration) | 0.20 | 0.35 [0.32, 0.39] | 0.24 [0.19, 0.30] | 0.25 [0.19, 0.31] | 0/0 |
| A K sphere strike V | c_ecc | partial | ? (straddle) | partial | 0.20 | 0.34 [0.31, 0.38] | 0.19 [0.13, 0.25] | 0.28 [0.22, 0.34] | 1/0 |
| A K sphere strike F | log_tau | partial | ? (straddle) | identifiable | 0.71 | 0.77 [0.75, 0.78] | 0.74 [0.68, 0.80] | 0.74 [0.68, 0.80] | 1/1 |
| A K sphere strike F | c_ecc | partial | ? (straddle) | partial | 0.30 | 0.42 [0.38, 0.45] | 0.36 [0.30, 0.43] | 0.36 [0.30, 0.42] | 1/1 |
| A K sphere drop V | log_m | not identifiable | ? (calibration) | not identifiable | 0.00 | 0.04 [-0.00, 0.08] | 0.06 [0.00, 0.11] | 0.02 [-0.03, 0.07] | 1/0 |
| A K sphere drop V | log_mu_s | partial | ? (calibration) | not identifiable | 0.03 | 0.01 [-0.03, 0.05] | 0.03 [-0.02, 0.09] | 0.03 [-0.03, 0.08] | 1/0 |
| A K sphere drop V | log_mu_r | not identifiable | ? (calibration) | not identifiable | -0.01 | -0.02 [-0.06, 0.03] | -0.00 [-0.06, 0.05] | -0.01 [-0.06, 0.05] | 1/0 |
| A K sphere drop V | zeta | identifiable | ? (calibration) | not identifiable | 0.06 | 0.04 [0.00, 0.08] | 0.03 [-0.02, 0.09] | 0.07 [0.01, 0.12] | 1/0 |
| A K sphere drop V | log_tau | joint only | ? (calibration) | partial | 0.42 | 0.43 [0.39, 0.46] | 0.34 [0.28, 0.39] | 0.34 [0.28, 0.40] | 1/0 |
| A K sphere drop V | c_ecc | partial | ? (calibration) | not identifiable | -0.01 | 0.02 [-0.03, 0.05] | 0.03 [-0.03, 0.08] | 0.02 [-0.04, 0.07] | 1/0 |
| A K sphere drop V | log_mu_T | not identifiable | ? (calibration) | not identifiable | -0.04 | -0.01 [-0.04, 0.04] | -0.01 [-0.07, 0.04] | 0.02 [-0.03, 0.08] | 1/0 |
| A G box lift F | log_g | joint only | ? (straddle) | inconclusive (calibration) | 0.16 | 0.23 [0.19, 0.27] | 0.22 [0.15, 0.28] | 0.22 [0.16, 0.28] | 0/0 |
| A G cylinder push F | log_g | joint only | ? (calibration) | not identifiable | -0.03 | 0.01 [-0.03, 0.05] | 0.04 [-0.01, 0.10] | 0.07 [0.01, 0.12] | 1/0 |
| A G cylinder lift F | log_g | joint only | ? (straddle) | inconclusive (straddle) | 0.17 | 0.23 [0.19, 0.27] | 0.25 [0.19, 0.32] | 0.22 [0.16, 0.28] | 0/1 |
| A G cylinder drop V | log_g | identifiable | ? (calibration) | not identifiable | 0.01 | 0.03 [-0.01, 0.07] | 0.05 [-0.01, 0.10] | 0.06 [-0.00, 0.11] | 1/0 |
| A G sphere strike V | log_g | joint only | ? (calibration) | not identifiable | -0.00 | 0.02 [-0.02, 0.05] | 0.06 [0.01, 0.12] | 0.04 [-0.02, 0.09] | 1/0 |
| A G sphere lift F | log_g | joint only | ? (straddle) | partial | 0.29 | 0.31 [0.27, 0.34] | 0.30 [0.23, 0.36] | 0.29 [0.23, 0.36] | 0/1 |
| R K mixed push V | z_att | identifiable | ? (straddle) | identifiable | 0.75 | 0.83 [0.81, 0.85] | 0.84 [0.77, 0.90] | 0.68 [0.61, 0.74] | 1/1 |
| R K mixed push F | z_att | identifiable | ? (straddle) | identifiable | 0.72 | 0.82 [0.80, 0.85] | 0.86 [0.79, 0.92] | 0.67 [0.60, 0.73] | 1/1 |
| R K mixed strike V | z_pin | identifiable | ? (straddle) | identifiable | 0.78 | 0.83 [0.81, 0.85] | 0.84 [0.78, 0.90] | 0.70 [0.63, 0.77] | 1/1 |
| R K mixed strike F | z_att | identifiable | ? (near-threshold) | inconclusive (near-threshold) | 0.45 | 0.60 [0.57, 0.63] | 0.62 [0.56, 0.69] | 0.39 [0.33, 0.46] | 1/1 |
| R K mixed lift F | z_att | identifiable | ? (calibration) | inconclusive (near-threshold) | 0.46 | 0.56 [0.53, 0.60] | 0.60 [0.53, 0.67] | 0.49 [0.42, 0.56] | 1/1 |
| R K mixed nudge_pair V | z_att | identifiable | ? (straddle) | inconclusive (straddle) | 0.71 | 0.77 [0.75, 0.79] | 0.81 [0.74, 0.87] | 0.53 [0.46, 0.60] | 1/1 |

## Sentinels in the re-run fits (continuous fits)

| Sentinel | c true | guess mean ± sd | hybrid verdicts | MDN calibrated | ABC calibrated |
|---|---|---|---|---|---|
| s_pos | 0.917 | 0.916 ± 0.002 | {'identifiable': 20} | 18/20 | 16/20 |
| s_null | 0.000 | -0.002 ± 0.037 | {'not identifiable': 20} | 20/20 | 15/20 |
| s_unull | 0.000 | -0.001 ± 0.020 | {'not identifiable': 20} | 19/20 | 19/20 |
| s_mid | 0.803 | 0.797 ± 0.007 | {'identifiable': 20} | 15/20 | 20/20 |
- MDN: sentinels passed in 17 / 20 continuous fits.
- ABC-reg: sentinels passed in 11 / 20 continuous fits.

## Data checks (§3.2)

First 6,000 rows of every 12,000-object file equal the first-run file (asserted). Abort rates, first 6,000 → new 6,000:

- A-G/box: push 0.000 → 0.000, strike 0.015 → 0.014, lift 0.000 → 0.000, drop 0.000 → 0.000, press 0.000 → 0.000
- A-G/cylinder: push 0.000 → 0.001, strike 0.035 → 0.037, lift 0.000 → 0.000, drop 0.000 → 0.000, press 0.000 → 0.000
- A-G/sphere: push 0.000 → 0.000, strike 0.051 → 0.052, lift 0.000 → 0.000, drop 0.000 → 0.000, press 0.000 → 0.000
- A-K/box: push 0.000 → 0.000, strike 0.015 → 0.012, lift 0.000 → 0.000, drop 0.000 → 0.000, press 0.000 → 0.000
- A-K/cylinder: push 0.001 → 0.000, strike 0.030 → 0.034, lift 0.000 → 0.000, drop 0.000 → 0.000, press 0.000 → 0.000
- A-K/sphere: push 0.000 → 0.000, strike 0.058 → 0.051, lift 0.000 → 0.000, drop 0.000 → 0.000, press 0.000 → 0.000
- R/mixed: push 0.275 → 0.263, strike 0.275 → 0.273, lift 0.505 → 0.501, press 0.000 → 0.000, nudge_pair 0.261 → 0.255
