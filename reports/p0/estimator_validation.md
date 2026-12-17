# E0b-0: Estimator validation on known-answer problems (safeguard S1)

> **Scope (S4).** These results describe what is learnable **in principle** in the simulator under stated noise models, and validate the environment. They are **not** evidence that the Ground Truth model can learn these properties.

Owner condition S1: *validate both estimation methods against controlled problems where the correct answers are already known. Don't just assume the estimators are reliable.* **If an estimator fails validation, its verdicts are not used in E0b.**

## 1. Pre-registration (written 2026-12-16, after computing the true answers and before running any estimator on these problems)

### 1.1 Estimators under test (`src/gt/analysis/estimators.py`)
- **MDN.**
  - *Continuous:* a mixture-density network with 8 diagonal Gaussian components, 2×64 tanh layers, Adam, and early stopping on a 10% validation split.
  - *Categorical:* the same network with a softmax head.
  - Pure numpy, with gradients checked against finite differences (`tests/analysis/test_estimators.py`).
- **ABC-reg.**
  - k = 200 nearest neighbours in standardised observation space, with Epanechnikov weights.
  - Local-linear regression adjustment (Beaumont, Zhang & Balding 2002) for continuous θ; weighted class frequencies for categorical θ.

### 1.2 Problems and true answers (`src/gt/analysis/validation_problems.py`, exact or numerically exact)
| Problem | What it tests | Variable | True contraction c | True best-combination c | True MI (nats) | Known verdict |
|---|---|---|---|---|---|---|
| P1 linear-Gaussian (8-D y, signal spread by a rotation) | basic recovery at 3 levels | θ1 | 0.950 | 0.950 | 1.498 | identifiable |
| | | θ2 | 0.500 | | 0.347 | partial |
| | | θ3 (absent) | 0.000 | | 0.000 | not identifiable |
| P2 product, y ∝ log m + log μ | non-identifiable product, joint identifiability | log m | 0.499 | **0.998** | not computed | joint only |
| | | log μ | 0.499 | | not computed | joint only |
| P3a categorical, well separated | categorical identifiable | z | 0.980 | – | 1.007 | identifiable |
| P3b categorical, classes 1/2 overlap | categorical partial | z | 0.521 | – | 0.548 | partial |
| P4 non-smooth threshold (slides only if μ < 0.3) | stick/slip-type non-smoothness | μ | 0.476 | – | 0.655 | partial |

### 1.3 Protocol
- **R = 10 independent replicates** per problem and estimator: fresh simulated data, fresh training seed.
- Each replicate: **M = 5,000** training simulations and **1,000** held-out simulations.
- On the held-out set, per variable:
  - contraction with a 95% bootstrap CI (1,000 resamples over held-out observations);
  - calibration;
  - best linear combination (continuous);
  - MI estimate: MDN Barber–Agakov lower bound; KSG (k = 5) for ABC-reg; plug-in for categorical;
  - the verdict, by the rule in §1.4.

**Calibration**
- *Continuous:* SBC with 99 posterior draws and 20 rank bins. Calibrated if χ² uniformity p ≥ 0.01 **and** 90% central-interval coverage ∈ [0.86, 0.94].
- *Categorical:* expected calibration error ≤ 0.05.

### 1.4 Deviation from `18_…` §3.3, made before running: the joint-only rule
P2's exact answer shows that a **perfect product ambiguity under uniform priors gives marginal contraction 0.50**, not ≤ 0.25. The planned rule ("marginal not identifiable, combination ≥ 0.75") could therefore never fire for the canonical m·μ case.

**Revised rule:**
- **Joint only** = all of the following:
  - the marginal lower CI < 0.75;
  - the best linear combination's lower CI ≥ 0.75;
  - the variable loads on that combination (|loading| ≥ 0.3) together with at least one other variable;
  - the mean posterior |correlation| with another variable is > 0.8.

**Order of checks:** calibration (fail → inconclusive) → identifiable → joint only → not identifiable → partial → inconclusive.

### 1.5 Pass criteria (per estimator, per problem variable)
| # | Criterion |
|---|---|
| V1 | Verdict equals the known verdict in **≥ 9 of 10** replicates |
| V2 | Calibrated in **≥ 8 of 10** replicates |
| V3 | The 95% CI for c contains the true c in **≥ 8 of 10** replicates |
| V4 | Mean estimated c across replicates within **±0.05** of the true c |

- An estimator **passes S1** only if every variable of every problem passes V1–V4.
- MI estimates are reported against the truth, but they are **not** a pass criterion. They are not used for verdicts.
- **One revision round is allowed** if an estimator fails, with the change and its reason logged here before re-running. Results from both rounds are reported.

## 2. Round 1 results: both estimators FAIL S1
(Generated table below; full data in `estimator_validation_round1.json`.)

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

### 2.1 Diagnosis of the round-1 failures (before any change)
1. **The coverage check itself was wrong (my test-design bug).** The 90% interval was taken from the 5th/95th percentiles of only 99 posterior draws. Even for a perfect posterior, such an interval covers ≈ 87%, not 90%, because the new value is exchangeable with the 99 draws. The [0.86, 0.94] window was centred on the wrong value. Observed coverage was 0.85–0.87 for both estimators.
2. **The bootstrap CIs don't include the estimator's own error.** Resampling held-out observations gives CIs only 0.001–0.03 wide, while estimator approximation bias is 0.01–0.10. The CI therefore almost never contained the true c (V3: 0–7 of 10). **The method as written in `18_…` §3.2 would have produced overconfident verdicts.** This is the most important finding of E0b-0.
3. **ABC-reg posteriors are too narrow** (U-shaped rank histograms, chi² failures in 2–4 of 10). The local-linear adjustment fits 1 + dim(y) parameters on about 120 effective neighbours, which shrinks residual variance by about (1 − p/n_eff), without correction.
4. **ABC-reg over-smooths categorical posteriors at k = 200**, so contraction is too low: P3a 0.929 vs 0.980, P3b 0.426 vs 0.521.
5. **MI:** the KSG estimate is strongly biased low in 9-D (P1 θ1: 0.77 vs 1.50 nats), as expected for kNN MI in higher dimensions. The MDN bound is closer (1.40). MI is reported only and remains not a criterion.

### 2.2 Round-2 revisions (logged before re-running; one round, as pre-registered)
| ID | Change | Reason |
|---|---|---|
| R2-a | Coverage computed from **SBC ranks**: the fraction of true values whose rank falls in the central 90 of the 100 possible ranks (expected exactly 0.90 under calibration). Window [0.86, 0.94] unchanged | fixes test-design bug 1 |
| R2-b | **Reported interval = bootstrap CI widened by δ = 0.05 on each side.** δ is the systematic-error bound that V4 validates. Verdicts use the widened interval, so "identifiable" now needs bootstrap lower bound ≥ 0.80 | fixes 2; makes verdicts deliberately conservative |
| R2-c | ABC-reg: residuals after regression adjustment are scaled by √(n_eff / (n_eff − p)), with n_eff = 1/Σw² and p = 1 + dim(y) | standard degrees-of-freedom correction for 3 |
| R2-d | ABC-reg: k chosen from {25, 50, 100, 200} by held-out predictive log score on a 10% split of the training data (same rule for continuous and categorical) | addresses 4 without hand-tuning k per problem |

Round 2 uses **fresh random seeds**. Problems, true answers, criteria V1–V4 and thresholds are unchanged.

## 3. Round 2 results (final; no further rounds per pre-registration)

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

### 3.1 Conclusion
- **Strict S1 outcome: both estimators FAIL** (MDN passes 5 of 8 variable cells, ABC-reg 6 of 8). Per S1, **neither estimator's verdicts may be used in E0b as things stand.**
- **The fixes worked where they were aimed.** CI coverage (V3) is now 10/10 in every cell, every bias is within ±0.05 (V4), and ABC-reg categorical bias fell from −0.05/−0.10 to −0.02/−0.05.
- **Every remaining failure is calibration (V2), and every wrong verdict is "inconclusive" because of it** (V1 count = V2 count in every failing cell). No replicate produced a *wrong* definite verdict.
  - MDN: P1 θ1 (8/10), P2 (8/10).
  - ABC-reg: P2 (6/10). It is slightly too narrow on the correlated product posterior.
- **These calibration misses are not chance.** Under perfect calibration, the SBC test (p ≥ 0.01) fails in about 1% of replicates, and the coverage window (±4 binomial SDs at N = 1,000) almost never. Observing 2/10 (MDN) and 4/10 (ABC-reg) misses therefore indicates **real but mild miscalibration**, concentrated in the strongly identified (P1 θ1) and strongly correlated (P2) posteriors. Likely causes: diagonal MDN components approximate a correlated posterior poorly, and ABC-reg is too narrow there. *(Corrected 2026-12-16: an earlier version of this paragraph wrongly attributed the misses to chance, at about 1 in 10.)*
- **Open for the owner (do not decide unilaterally):** (a) accept the estimators with the documented limitation, i.e. inconclusive cells are reported as inconclusive; (b) authorise a further revision round, e.g. full-covariance MDN components and an ABC-reg correlation fix, with new pre-registration; or (c) use only cells where both agree and are calibrated (already the E0b rule).

### 3.2 Owner decision (2026-12-17): option (c), with (a)'s documentation (D-139)
- **Both estimators are used in E0b, under a per-cell rule.** A cell gets a definite verdict only if **both** estimators are calibrated **in that cell** and give the **same** verdict. Otherwise the cell is reported as **inconclusive** (`18_…` §3.3, revised).
- **This is an owner-approved exception to strict S1** ("if an estimator fails validation, its verdicts are not used in E0b").
  - *Reason:* every round-2 failure was a calibration miss that became "inconclusive". No replicate gave a wrong definite verdict, so the per-cell rule already contains the failure mode.
  - *Cost:* statistical power, not correctness.
- **Documented limitation, stated in every E0b report:**
  - **Inconclusive rates will be higher in some cells.** Posteriors that are strongly identified (c ≈ 0.95) or strongly correlated (|corr| > 0.8, e.g. m·μ) are mildly miscalibrated. In E0b-0 such cells came out inconclusive in 2/10 replicates (MDN) and 4/10 (ABC-reg). An inconclusive verdict in such a cell is **not** evidence of non-identifiability.
  - **ABC-reg contraction runs low** by 0.03–0.05 on correlated and categorical posteriors. This is still within the validated ±0.05.
  - **E0b reports give the inconclusive count for every cell**, with its reason: calibration, estimator disagreement, or CI straddling a threshold.
- **The estimator configuration is frozen as in round 2** (R2-a..d, δ = 0.05). Any change needs a new pre-registered validation round.
- **Option (b) stays in reserve:** full-covariance MDN components and an ABC-reg correlation fix. It would be a new owner decision, taken only if key E0b cells (e.g. m·μ joint-only) are inconclusive too often to answer the HP0 hypotheses.
