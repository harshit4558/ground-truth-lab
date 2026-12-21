# E0b-G2: robust guess with a sample-ideal sentinel gate, results

> **Scope (S4).** These results describe what is identifiable **in principle**, in the simulator, from the stated summaries and noise model. They are not evidence that any learned model will learn them.

Generated 2026-12-21 05:45 (wall clock 7.7 min). Pre-registration: `guess_robustness_g2.md` §1 (SHA-256 `f44c6b7fb6e05179…`).

## Outcome: **DO NOT ADOPT**

| Criterion | Result | Pass |
|---|---|---|
| Integrity: original sentinels reproduce E0b-T (default) and E0b-G (robust) exactly | 0 mismatches in 240 fits | True |
| K1 positive control: ≥ 2 configurations with a default sentinel > 0.10 below ideal | 5 configurations (12 fits) | True |
| K2 repair: robust 0 such fits; ≤ 1 configuration with gate failures | 0 catastrophic; 0 configurations (0 fits) | True |
| K3 no harm: Δ ≥ −0.02 in ≥ 98%; no certificate lost | 99.9% of 1920; 1 lost of 347 | False |

Default gate failures: 13 of 240 fits, configurations: A|K|box|drop|F|expected|primary|, A|K|box|drop|V|expected|primary|, P|K|box|drop+press|F|expected|primary|, P|K|box|push+drop|F|expected|primary|, P|K|box|strike+drop|F|expected|primary|. Robust gate-failure configurations: none.

Healthy fits (own worst gap ≥ −0.10), worst gap over sentinels: default mean -0.0146 sd 0.0068 min -0.087; robust mean -0.0142 sd 0.0041 min -0.036.

## Fits failing the gate or catastrophic (either setting)

| Condition | Fit | default gap s_pos / s_null / s_unull / s_mid | robust gap | default ok | robust ok |
|---|---|---|---|---|---|
| T0 | A|K|box|drop|F|expected|primary| | -0.009 / -0.394 / -0.002 / -0.010 | -0.001 / -0.013 / -0.005 / -0.010 | False | True |
| T0 | P|K|box|push+drop|F|expected|primary| | -0.002 / -0.119 / -0.024 / -0.021 | -0.001 / -0.010 / -0.024 / -0.018 | False | True |
| T0 | P|K|box|drop+press|F|expected|primary| | -0.001 / -0.227 / -0.001 / -0.014 | -0.000 / -0.007 / -0.006 / -0.014 | False | True |
| T0n | A|K|box|drop|V|expected|primary| | -0.221 / -0.651 / -0.001 / -0.007 | -0.012 / -0.019 / +0.003 / -0.007 | False | True |
| T0n | A|K|box|drop|F|expected|primary| | -0.501 / -0.124 / -0.012 / -0.018 | -0.009 / -0.017 / -0.006 / -0.012 | False | True |
| T0n | P|K|box|push+drop|F|expected|primary| | -0.004 / -0.614 / -0.016 / -0.021 | -0.002 / -0.020 / -0.016 / -0.018 | False | True |
| T0n | P|K|box|strike+drop|F|expected|primary| | -0.102 / -0.141 / -0.012 / -0.017 | -0.006 / -0.013 / -0.010 / -0.010 | False | True |
| T1 | A|K|box|drop|V|expected|primary| | -0.331 / -0.335 / -0.002 / -0.009 | -0.017 / -0.020 / +0.002 / -0.008 | False | True |
| T1 | P|K|box|push+drop|F|expected|primary| | -0.001 / -0.087 / -0.016 / -0.021 | -0.001 / -0.021 / -0.017 / -0.021 | False | True |
| T2 | A|K|box|drop|V|expected|primary| | -0.211 / -0.496 / -0.001 / -0.010 | -0.021 / -0.027 / -0.002 / -0.010 | False | True |
| T2 | A|K|box|drop|F|expected|primary| | -0.008 / -1.792 / -0.014 / -0.011 | -0.008 / -0.036 / -0.014 / -0.012 | False | True |
| T2 | P|K|box|push+drop|F|expected|primary| | -0.002 / -1.417 / -0.008 / -0.027 | -0.001 / -0.031 / -0.009 / -0.027 | False | True |
| T2 | P|K|box|strike+drop|F|expected|primary| | -0.113 / -1.240 / -0.017 / -0.015 | -0.019 / -0.024 / -0.016 / -0.011 | False | True |

### Certificates lost (K3)

| Condition | Fit | Variable | default | robust | Δ | chosen |
|---|---|---|---|---|---|---|
| T1 | P|K|cylinder|drop+press|F|expected|primary| | zeta | 0.271 [0.234, 0.305] | 0.291 [0.253, 0.326] | +0.020 | ridge2 → mlp |

### Certificate flips (either way)

| Condition | Fit | Variable | default | robust | Δ | chosen |
|---|---|---|---|---|---|---|
| T1 | P|K|cylinder|drop+press|F|expected|primary| | zeta | 0.271 [0.234, 0.305] | 0.291 [0.253, 0.326] | +0.020 | ridge2 → mlp |

### Largest decreases

| Condition | Fit | Variable | default | robust | Δ | chosen |
|---|---|---|---|---|---|---|
| T1 | P|K|box|lift+drop|F|expected|primary| | log_mu_T | 0.009 [-0.030, 0.049] | -0.012 [-0.055, 0.031] | -0.021 | ridge2 → mlp |
| T0n | P|K|box|lift+drop|F|expected|primary| | log_mu_T | 0.009 [-0.030, 0.048] | 0.003 [-0.038, 0.046] | -0.005 | ridge2 → ridge2 |
| T1 | P|K|box|lift+drop|F|expected|primary| | c_z | 0.010 [-0.033, 0.050] | 0.004 [-0.039, 0.048] | -0.005 | ridge2 → ridge2 |
| T2 | P|K|sphere|drop+press|F|expected|primary| | c_ecc | -0.003 [-0.046, 0.036] | -0.006 [-0.048, 0.034] | -0.003 | mlp → ridge2 |
| T0n | A|K|cylinder|drop|V|expected|primary| | zeta | -0.010 [-0.047, 0.032] | -0.011 [-0.049, 0.030] | -0.002 | ridge2 → ridge2 |
| T0 | P|K|box|lift+drop|F|expected|primary| | c_z | 0.012 [-0.030, 0.054] | 0.010 [-0.031, 0.052] | -0.002 | ridge2 → ridge2 |
| T2 | P|K|box|lift+drop|F|expected|primary| | zeta | 0.012 [-0.032, 0.054] | 0.011 [-0.034, 0.052] | -0.001 | ridge2 → ridge2 |
| T0 | A|K|box|drop|V|expected|primary| | log_mu_T | 0.008 [-0.029, 0.047] | 0.007 [-0.030, 0.046] | -0.001 | ridge2 → ridge2 |
| T0 | P|K|box|push+drop|F|expected|primary| | log_mu_T | 0.039 [0.001, 0.079] | 0.038 [-0.001, 0.079] | -0.001 | ridge2 → ridge2 |
| T2 | P|K|cylinder|push+strike|F|expected|primary| | c_z | 0.150 [0.108, 0.187] | 0.149 [0.107, 0.186] | -0.001 | ridge2 → ridge2 |

### Largest increases

| Condition | Fit | Variable | default | robust | Δ | chosen |
|---|---|---|---|---|---|---|
| T0 | P|K|sphere|push+lift|F|expected|primary| | log_mu_T | 0.018 [-0.024, 0.059] | 0.041 [0.001, 0.079] | +0.022 | mlp → ridge2 |
| T1 | P|K|cylinder|drop+press|F|expected|primary| | zeta | 0.271 [0.234, 0.305] | 0.291 [0.253, 0.326] | +0.020 | ridge2 → mlp |
| T0n | A|K|box|drop|V|expected|primary| | log_tau | 0.195 [0.155, 0.233] | 0.207 [0.171, 0.240] | +0.012 | ridge2 → ridge2 |
| T0 | P|K|box|push+drop|F|expected|primary| | log_tau | 0.223 [0.185, 0.260] | 0.235 [0.200, 0.269] | +0.012 | ridge2 → ridge2 |
| T0n | P|K|box|push+drop|F|expected|primary| | log_tau | 0.215 [0.179, 0.253] | 0.227 [0.194, 0.262] | +0.012 | ridge2 → ridge2 |
| T0 | A|K|box|drop|V|expected|primary| | log_tau | 0.203 [0.164, 0.238] | 0.214 [0.180, 0.249] | +0.012 | ridge2 → ridge2 |
| T0 | A|K|cylinder|drop|V|expected|primary| | log_mu_T | -0.028 [-0.069, 0.016] | -0.018 [-0.060, 0.024] | +0.009 | mlp → ridge2 |
| T1 | A|K|cylinder|drop|F|expected|primary| | log_mu_s | -0.033 [-0.075, 0.010] | -0.023 [-0.065, 0.016] | +0.009 | mlp → ridge2 |
| T0n | A|K|box|drop|F|expected|primary| | log_mu_T | -0.002 [-0.043, 0.039] | 0.007 [-0.033, 0.046] | +0.009 | ridge2 → ridge2 |
| T2 | A|K|sphere|press|V|expected|primary| | log_mu_s | 0.010 [-0.031, 0.048] | 0.018 [-0.021, 0.054] | +0.008 | mlp → ridge2 |
