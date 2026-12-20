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

## 4. Round 3 (D-140): pre-registration (written 2026-12-20, before any round-3 validation run)

> **S4 scope statement.** These results describe whether the statistical instruments can be trusted on problems with known answers. They say nothing about whether any model can learn physical properties.

### 4.1 Why round 3
- **E0b failed HP0-2 because the instrument failed** (`identifiability_matrix.md` §2; F-19 to F-22).
  - **The MDN fails SBC on uniform-prior coordinates that the data barely inform** (F-20). The Gaussian mixture spills past the prior bounds.
  - **ABC-reg is overconfident on strongly identified coordinates** in E0b's dimensions, up to 12 θ and 33 y (F-21).
- **Neither regime was covered by P1–P4.** Their only uninformed coordinate has a Gaussian prior, and their size is at most 3 θ / 9 y.
- **Round 3 therefore changes the estimators *and* the test suite.** The owner approved this (D-140, 2026-12-20). This is one round, as in §1.5.

### 4.2 Development record (before this pre-registration; disclosed in full)
**What was used to choose the fixes.** They were chosen on dev problems: seeds 70,000,000+, script `scripts/p0_e0b0_r3_dev.py`, raw outputs in `reports/p0/_work/e0b0_r3_dev_batch{1,2,3,4}.json` (gitignored).
- *e0b_like:* 12 θ / 28 y.
  - a mass-type force observation, heteroscedastic in log space;
  - a μ·μ_T product;
  - a partial and a tanh-nonlinear coordinate;
  - 5 uninformed uniform coordinates;
  - 2 Gaussian coordinates.
- *small:* 3 θ / 9 y.
- **The dev problems and P5–P6 belong to the same families with different constants.** They are *not* different functional forms: P6 is the dev mass feature with σ and range changed, and P5 follows the e0b_like layout. Choosing among seven variants on dev problems therefore carries some optimism into P5–P6. P8 and P9 were written after all development and differ in structure (mixing, abort masking, nuisances, context, a 3-way product).

Only calibration and contraction were inspected. Calibrated means SBC p ≥ 0.01 and coverage90 in [0.86, 0.94].

| Dev batch | Variant | Outcome on e0b_like (calibrated reps) | Decision |
|---|---|---|---|
| 1 (3 reps) | MDN, as in round 2 | uninformed uniform 0/3 each; reproduces F-20 | baseline |
| 1 | ABC-reg, as in round 2 | 0/3 on almost every coordinate; reproduces F-21 | baseline |
| 1 | ABC + probit, no projection | uninformed coordinates **inflated to +0.10/+0.11** (truth 0), 0/3 calibrated | eliminated: probit alone does not fix ABC and adds false contraction |
| 1 | ABC + heteroscedastic adjustment (Blum & François 2010), with and without projection | uninformed contraction **inflated to 0.12–0.42** (truth 0) | **eliminated**: false identifiability; code removed, so batch 1 is not reproducible from the current script |
| 2 (5 reps) | MDN + probit | uninformed 0/5 → 4–5/5; product, partial and nonlinear 5/5. **Trade-off: probit caused a mass regression**, from 4/5 (no probit) to **0/5** (2/3 → 0/3 in batch 1); Gaussian null **5/5 → 3/5** | **chosen (R3-a)**; the mass regression is disclosed and predicted (§4.8 item 2) |
| 2 | MDN + probit, lr 1e-3 / 5-member ensemble | no better (mass 1/5 and 0/5; the ensemble was worse on the nonlinear coordinate) | eliminated |
| 2 | ABC + probit + projection, standardised | uninformed 3–5/5, mass 0/5 | eliminated |
| 2 | ABC + probit + projection in θ units (fitted in-sample) | uninformed 4–5/5, the others 4–5/5, mass 3/5 | chosen, then changed after review (batch 4) |
| 3 (5 reps) | MDN + probit + weight decay 0 to 3e-2 | no effect (mass 0/5 in every setting; best epoch 20–26) | eliminated (the undertraining hypothesis is refuted) |
| 4 (5 reps, after review) | ABC + probit + projection in θ units, **fitted on a 20% pilot split, centred squares** | uninformed 4–5/5 with lower bias (+0.02 to +0.03); the others 4–5/5; **mass 1/5** (in-sample fit: 3/5) | **chosen (R3-b)** |

- **Why the pilot split was kept although mass fell from 3/5 to 1/5:** the in-sample projection is a known source of overconfidence, which is the very failure F-21 is about. Keeping the leaky variant because it scored better would be tuning to results.
- **Diagnostic, no tuning:** MDN + probit's mass miss sits on **heavy objects**. Their posterior is too wide (coverage 0.954) and biased low (mean rank 0.55). These are strongly identified values close to the upper prior bound, where the probit map stretches most.

**Timeline (2026-12-20).**
1. Batch 1.
2. Batch 2 launched; while it ran, P5–P7 were written (before batch 2's results were seen).
3. Batches 3 and the diagnostic, on dev problems only.
4. First draft of this section.
5. The independent review (§4.9).
6. Batch 4; P8 and P9 written; this revision.

**Smoke runs.** No validation problem was used to choose anything. Two engineering smoke tests ran the round-3 code path on P1–P9 with throwaway seeds (offset 9,000,000), only to check that it runs. Their outputs were not inspected beyond "ran".

### 4.3 Round-3 estimator configuration (frozen when §4.10 is filled)

| ID | Change | Applies to |
|---|---|---|
| R3-a | **Probit coordinates for bounded priors.** A coordinate uniform on [lo, hi] is fitted and queried as z = Φ⁻¹((θ − lo)/(hi − lo)). **L = 199** posterior samples are mapped back. Mean, covariance and contraction come from the back-mapped samples, in original units. MI gets the log-Jacobian. Gaussian-prior coordinates pass through unchanged, but their moments are now sample-based too (`E.Bounded`) | MDN and ABC-reg, **every continuous problem, P1 included** |
| R3-b | **ABC-reg projection** (semi-automatic ABC, Fearnhead & Prangle 2012). A ridge regression of z on [1, y, y² − 1] (standardised y, penalty 10⁻³·n on non-intercept terms). It is fitted on a **disjoint 20% pilot split** of the training rows; the reference table is the other 80%. Neighbours and the local-linear adjustment then work in the projected summary, kept in z units (`projection='quad_raw'`) | ABC-reg, continuous |
| R3-c | **Joint-only evidence uses the E0b cluster rule** (`identifiability_matrix.md` §1.6), the rule E0b applies | verdicts |
| R3-d | **The guessing test (D-142, approved 2026-12-20)** (`src/gt/analysis/guess.py`). Contraction c = Var(E[θ\|y])/Var(θ) (law of total variance), and the posterior mean minimises squared error. So any predictor's held-out score 1 − MSE/Var_prior is a **lower bound on c** that needs no calibration; categorical uses 1 − Brier/Gini_prior. Predictors: ridge on [1, y, y² − 1], a 2×64 tanh MLP, and **physics/measurement formulas** with no fitted parameters where the problem has one (P5: read-off and inverse-tanh; P6: log m = log(F/g); P7: log a = log(ab) − mid log b). Predictions are clipped to the prior support. **Selection** (predictor per coordinate; cluster S_j = {j} ∪ {k : \|residual corr\| > 0.8}; combination direction) uses a 10% validation split of the training rows, **never test rows**. The score is on the same 1,000 test rows as the judges; CI = 95% bootstrap over test rows, **not widened** (a lower bound needs no bias margin on its lower side). Formula-only scores are reported separately for explanation | new third method, every problem |
| R3-e | **Hybrid verdict rule** (`guess.hybrid_verdict`). **Identifiable:** guess lower CI ≥ 0.75. **Joint only:** cluster combination lower CI ≥ 0.75, j loads ≥ 0.3 with ≥ 1 other member. Otherwise at least one judge must be calibrated. **If any judge, calibrated or not, has a cluster combination with upper CI ≥ 0.75, inconclusive**, because a joint-only truth is possible. u = the largest δ-widened upper CI over **all** judges. **Not identifiable:** guess upper CI ≤ 0.25 **and** u ≤ 0.25. **Partial:** guess lower CI > 0.25 **and** u < 0.75. Otherwise inconclusive. **Stated plainly:** hybrid "not identifiable" and "partial" can rest on **one** calibrated judge, which is weaker than D-139's two judges in agreement. The guess adds no upper-side evidence, since its upper CI is that of a lower bound. C1-H tests this weakness empirically | verdicts, alongside the D-139 rule |

- **Unchanged from round 2:**
  - MDN architecture and training;
  - ABC k by CV from {25, 50, 100, 200};
  - the dof correction;
  - δ = 0.05;
  - calibration thresholds;
  - categorical estimators (P3a, P3b and P9 test unchanged categorical code).
- **"Unchanged" is not quite true for P1.** Its MDN moments and SBC ranks now come from 199 samples instead of analytic moments and 99 samples. **E0b v2 must use the same L = 199.**
- **Code.** `src/gt/analysis/estimators.py`. With the new options off, the estimators reproduce round 2 exactly. This is **tested against the round-2 code itself** (`git show 31f4d98:src/gt/analysis/estimators.py`, `tests/analysis/test_estimators.py::test_defaults_match_round2_code`). `MDN(weight_decay=…)` and `Ensemble` exist from development but are **not** used.

### 4.4 Problems and true answers
P1–P4 as in §1.2, rerun with fresh seeds. New problems in `validation_problems.py`.
- **How the truths are computed:** exact by 1-D/2-D grids, the sufficient statistic, or enumeration.
- **How they are checked:** against independent approximations in `tests/analysis/test_validation_problems_r3.py`. The reviewer also recomputed P5–P7 independently (§4.9).

| Problem | What it tests | Variable | True c | Known verdict |
|---|---|---|---|---|
| P5 bounded mix, 12 θ / 28 y | uniform priors at every information level, high dimension | u strong, θ + N(0, .07²) | 0.986 | identifiable |
| | | u partial, θ + N(0, .6²) | 0.494 | partial |
| | | u nonlinear, tanh(3(θ − 1)) + N(0, .06²) | 0.957 | identifiable |
| | | u null0–6, 7 uniform, unobserved | 0 | not identifiable |
| | | g observed, θ + N(0, .35²) | 0.891 | identifiable |
| | | g null, Gaussian, unobserved | 0 | not identifiable |
| P6 heteroscedastic, 2 θ / 20 y | weight-type force; log-scale error ∝ 1/m | log m strong, σ = 0.3 N | 0.984 | identifiable |
| | | log m weak, σ = 4 N | 0.551 | partial |
| P7 asymmetric product, 2 θ / 4 y | log a + log b, prior widths 2.30 vs 0.30 | log a (wide) | 0.979 | identifiable |
| | | log b (narrow) | 0.058 | not identifiable (loads 0.13 on the best combination; corr −0.86, so the cluster forms and the 0.3-loading guard is exercised) |
| **P8 E0b-scale, 12 θ / 33 y** | heteroscedastic mass observed as κ·g·m with observed context κ ~ U[.6, 1.4]; 3-way product log m + log μ_s + log μ_T (μ_T narrow); abort = 1[g·m + N(0,1) > 8] (30%) masking p; marginalised nuisance η; 31 continuous features mixed by a random invertible matrix (cond ≈ 4), so features load on several θ and the noise is correlated | log m | 0.985 | identifiable |
| | | log μ_s | 0.910 | identifiable |
| | | log μ_T (narrow) | 0.067 | not identifiable |
| | | p (masked by abort; η/2 nuisance) | 0.499 | partial |
| | | **r (stress, θ + N(0, .42²))** | **0.673** | partial: **near the 0.75 threshold by design; reported, not in strict S1** |
| | | u null0–5, g null | 0 | not identifiable |
| **P9 binary relation, 33 y** (E0b-R type) | target z masked by nuisance relation z2; abort ~ Bern(P(z, z2)); context-modulated signal 3.5κ·z·(1 − z2); continuous nuisance u confounding 1.5z + u; 31 continuous features mixed | z | 0.558 | partial |

Every true c except P8's stress coordinate is at least 0.15 from 0.25 and at least 0.12 from 0.75.

**Precision of the truths.** Monte Carlo error is about ±0.004 for P8 (n = 6,000 truth draws). The second review got 0.4958 for p and 0.6711 for r, against the registered 0.499 and 0.673. This is negligible against V4's ±0.05.

**Not covered, stated plainly:**
- a joint-only truth where the guesser is weak. Residual correlation can then fall below 0.8 even when the posterior correlation is above it. The hybrid guards against this through the judges' joint evidence (R3-e), but round 3 does not exercise the case (review 3);
- formula guessers at E0b scale: P8 and P9 have none, so the formula path is never validated with mixing, context (κ) or abort. In E0b v2, formulas will read unmixed physical features;
- joint-only verdicts in high dimension: P8's posterior correlations are −0.72, −0.57 and −0.06, so no cluster forms, and only P2 and P7 exercise the joint-only rule;
- continuous nuisances with a non-additive effect (P8's η is additive);
- more than one abort-type switch;
- non-monotone, multimodal posteriors.

### 4.5 Protocol
- As in §1.3, with these differences:
  - R = 10;
  - M = 5,000 + 1,000;
  - seed offset 2,000,000 (fresh; disjoint from rounds 1–2, development (70M+), the smoke tests (9M) and the truth seeds (777–784));
  - joint rule per R3-c.
- Script: `scripts/p0_e0b0_estimator_validation.py round3 7`.

### 4.6 Pass criteria
- **Strict S1, unchanged.**
  - V1–V4 as in §1.5, per estimator and per problem variable.
  - 36 cells per estimator: 33 continuous (P1, P2, P4–P8, excluding P8's stress cell) and 3 categorical (P3a, P3b, P9).
  - An estimator passes strict S1 only if every cell passes.
- **C1 (safety of the D-139 combined rule).** Under the combined rule (definite only if both estimators are calibrated in that replicate and agree), there must be **0 wrong definite verdicts** across all variable-replicates, **stress cell included**.
  - Reported for all cells and for non-null cells (true c > 0.1).
  - Each comes with a Clopper–Pearson 95% upper bound on the wrong-definite rate.
- **C2 (power of the combined rule, new after review).** All three parts must hold:
  - (a) a definite verdict in **≥ 60%** of non-null, non-stress variable-replicates;
  - (b) **≥ 60% of null variable-replicates** (definite "not identifiable" on nulls is where F-20 happened);
  - (c) a **per-cell floor**: every non-null, non-stress cell is definite in **≥ 5 of 10** replicates.
  - Cells below the floor are listed, and in E0b v2 that coordinate type is treated as uninterpretable, so an "inconclusive" there is not read as evidence.
  - Without C2, C1 could be met by being uninformative. C1 and C2 together decide whether the combined rule is fit for E0b v2.
- **H1 (validity of the guessing test, D-142).** For every cell (all 37: 36 plus P8's stress cell), the mean guess score over the 10 replicates must be **≤ true c + 0.01 + 3·SE** (SE = sd/√10).
  - This is a one-sided test of "it is a lower bound".
  - **Chance failure (corrected after review 3):** the SE is estimated from 10 replicates, so the statistic is t with 9 degrees of freedom.
    - With no margin and an exactly tight bound: P(t₉ > 3) ≈ 0.75% per cell, ≈ 24% over 37 cells.
    - The 0.01 margin is ≈ 1.2–1.9 SE (reviewer's per-replicate SDs 0.016–0.054). That gives ≈ 0.01–0.07% per cell and ≲ 2% over 37 cells.
    - The bound is rarely exactly tight, so the true rate is lower still.
  - **Pre-specified response to an H1 failure:** rerun only the failing cell(s) with **30 fresh replicates** (seed offset 3,000,000).
    - H1 holds for that cell if the 30-replicate mean ≤ true c + 0.01 + 3·SE.
    - Otherwise the guessing test is **not used**, and the owner decides.
    - No other explanation ("chance") is accepted.
  - The 0.01 absorbs the truths' Monte Carlo error (≤ ±0.004).
  - A failure means a bug or selection leakage, and the guessing test is **not used** until it is explained.
  - **Reported descriptively (not criteria):**
    - per-replicate "lower CI ≤ truth" counts;
    - tightness (truth − mean);
    - the chosen predictor;
    - formula-only scores, with `formula_H1` (formula mean ≤ c + 0.02) as a descriptive flag.
  - **Assumption:** the cluster score assumes **independent priors** across coordinates. Review 3 checked this holds for every round-3 problem. E0b v2 must check it too; `E.best_combination` makes the same assumption.
- **C1-H and C2-H (the hybrid rule).** C1 and C2 as above, applied to the hybrid verdicts (R3-e) on the same variable-replicates.
- **Caveat on the Clopper–Pearson bound:** it treats variable-replicates as independent. Cells in one replicate share a fit, so the bound is optimistic. A per-replicate count (replicates with ≥ 1 wrong definite verdict, out of 10) is reported alongside.

### 4.7 What happens after round 3 (decided now)
- **No further estimator rounds without a new owner decision.**
- **If both estimators pass strict S1, C1 and C2:** E0b v2 uses them under the D-139 rule.
- **If C1 and C2 pass but strict S1 fails:** the owner is asked whether to proceed under the per-cell rule. That was the D-139 precedent; the failing cells are listed.
- **If C1 fails:** the combined rule is unsafe. This is the serious case, and E0b v2 does not proceed without a new owner decision.
- **Hybrid rule (D-142), decided separately:**
  - **H1, C1-H and C2-H all pass:** E0b v2 uses the hybrid rule as its primary verdicts and reports the D-139 rule alongside.
  - **H1 and C1-H pass, C2-H fails.** The consequence depends on the failing part:
    - **(c) per-cell floor:** the hybrid is used, and cells below the floor are treated as uninterpretable in E0b v2.
    - **(a) non-null power:** the hybrid is used, but E0b v2 "inconclusive" verdicts are reported as "no power", not as evidence. The owner is told that HP0-2-style coverage targets are unlikely to be met.
    - **(b) null power:** "not identifiable" verdicts in E0b v2 are reported as **unestablished** for coordinate types like the failing null cells. The owner decides whether E0b v2 proceeds. This is the F-20 failure mode.
  - **H1 or C1-H fails:** the hybrid rule is not used, and the owner decides.

### 4.8 Predictions stated in advance (from the development record)
1. **Chance alone:** a perfectly calibrated estimator fails strict S1 with probability ≈ 15% over 36 cells.
   - Per replicate, SBC fails ≈ 1% of the time.
   - Per cell, V1 (≥ 9/10) then fails ≈ 0.4% of the time, and V2 (≥ 8/10) ≈ 0.01%.
2. **MDN-r3 is likely to fail "log m strong" in P6 and "log m" in P8.** Dev: 0/5 on the mass-type coordinate. This is a regression *caused by R3-a*; without probit it was 4/5.
3. **ABC-r3 is also likely to fail the mass cells** (dev batch 4: 1/5).
4. **P5 and P8 uninformed uniform coordinates are at risk on V1/V2 for both estimators.**
   - In dev they were calibrated in only 3–5 of 5 replicates, and V1 needs 9/10 on each of 13 null cells.
   - V4 is also at risk: dev bias was +0.02 to +0.06 against the ±0.05 allowed.
5. **MDN-r3 is at risk on P5 "g null"** (dev: 3/5).
6. **MDN on P1 θ1** (round 2: 8/10) may fail again.
7. **Expected outcome: both estimators most likely fail strict S1,** for predictable reasons (items 2–5).
8. **C1 is expected to hold.** Miscalibration in development produced inconclusive verdicts, not wrong definite ones, apart from the eliminated heteroscedastic variant. P8's stress cell is the real test of this.
9. **C2 is uncertain.** It depends on how often the mass-type and null cells are calibrated in both estimators at once.

10. **Guessing test, H1 is expected to pass.** It is a mathematical lower bound. The risks are a selection leak (guarded against by design) and chance (≲ 2%, see §4.6).
11. **Tightness** (descriptive, not a criterion; written before review 3's runs and left unchanged).
    - On strong coordinates, the guess should be within ≈ 0.03 of the truth. Dev: mass-type 0.955 against the MDN's 0.915.
    - On nulls, the score scatters around 0, slightly negative (ridge overfitting).
    - On P2 and P7 marginals, it may be loose (nonlinear posterior means).
12. **C2-H is expected to beat C2 on the mass-type cells** (P6 strong, P8 log m), because "identifiable" no longer needs calibration.
    - On nulls, C2-H depends on at least one calibrated judge, a weaker requirement than both agreeing under D-139.
    - C2-H(b) should therefore be ≥ C2(b).
13. **P9 and P3b (categorical):** the Brier bound may be loose, and the partial verdicts then depend on the judges. This is descriptive and not falsifiable as worded. It is left as written.

**Uniform s_null sentinel:** deferred to the E0b v2 pre-registration. Round 3 validates what it would check: the estimators on uniform, unobserved coordinates (P5, P8 nulls).

### 4.9 Independent pre-freeze review (`CLAUDE.md` checkpoint 1), 2026-12-20
A fresh agent reviewed the files only. It did not run the round-3 validation or any estimator on P5–P7, and it modified nothing. It independently recomputed the true answers:

| Problem | Coordinate | Reviewer's value | Registered |
|---|---|---|---|
| P5 | strong | 0.986 | 0.986 |
| P5 | partial | 0.491 | 0.494 |
| P5 | nonlinear | 0.957 | 0.957 |
| P6 | strong | 0.9841 | 0.984 |
| P6 | weak | 0.5504 | 0.551 |
| P7 | log a | 0.9789 | 0.979 |
| P7 | log b | 0.0576 | 0.058 |

All known verdicts were confirmed. It also confirmed the probit map, the Jacobian, SBC invariance, unbiased covariance, train/test separation, disjoint seeds, the cluster rule, V1–V4 and the combined rule.

| # | Finding (severity) | How it was handled |
|---|---|---|
| 1 | **Blocker:** the heteroscedastic case at E0b scale (12 θ, ~33 y, mixed features, products, abort) was never tested; P6/P7 are low-dimensional and P5 factorises | **P8 added** with exactly those features, plus context and a marginalised nuisance |
| 2 | The dev record was incomplete and inaccurate: "different functional forms"; batch 3 not saved; ABC+probit inflation, the het+proj variant and the Gaussian-null regression not disclosed; no timeline | All disclosed in §4.2. Batch 3 rerun with raw output saved (same results). Timeline added |
| 3 | Predictions incomplete: P5 null V1/V2 risk, "g null", the chance failure rate | Added (§4.8 items 1, 4, 5) |
| 4 | C1 can be passed by being uninformative; no near-threshold cell | **C2 added** (≥ 60% definite on non-null cells); C1 split by null/non-null with a Clopper–Pearson bound; **stress cell added** (P8 r, c = 0.673) |
| 5 | E0b-R regime (binary, abort, nuisances, context) and marginalised nuisances not covered | **P9 added**; P8 has a marginalised nuisance and observed context; remaining gaps stated in §4.4 |
| 6 | The uniform s_null sentinel was missing | Deferred to the E0b v2 pre-registration, with the reason (§4.8) |
| 7 | ABC projection fitted in-sample (slightly overconfident) | Fitted on a disjoint 20% pilot split; dev batch 4 run and disclosed, including that mass got worse |
| 8 | P1 is not unchanged code; L = 199 | Stated in §4.3, including that E0b v2 must use L = 199 |
| 9 | No test for the Jacobian or SBC invariance; stale docstring; uncentred squares | Tests added (`test_estimators.py`); docstring fixed; squares centred |

### 4.9b Second review of the revisions, 2026-12-20
A second fresh agent reviewed the revisions under the same rules: no round-3 run, no estimator on P1–P9, no file changes. **It found no blockers.**

It independently recomputed the new truths with its own simulators and a 3-D brute-force grid:

| Problem | Coordinate | Reviewer's value | Registered |
|---|---|---|---|
| P8 | log m | 0.9841 | 0.985 |
| P8 | log μ_s | 0.907 | 0.910 |
| P8 | log μ_T | 0.063 | 0.067 |
| P8 | p | 0.4958 | 0.499 |
| P8 | r | 0.6711 | 0.673 |
| P9 | z | 0.5579 | 0.558 |

It confirmed the verdicts, the mixing, the pilot split (no leakage), the cell count, C1, the seeds and the dev-log claims.

| # | Finding (severity) | How it was handled |
|---|---|---|
| 1 | **The probit regression on mass was not disclosed** as caused by R3-a: MDN mass 4/5 → 0/5 (should-fix) | Stated in the §4.2 table and §4.8 item 2 |
| 2 | **C2 too weak, and it ignored nulls** (should-fix) | C2 now has three parts: (a) ≥ 60% non-null, (b) ≥ 60% null, (c) a per-cell floor of ≥ 5/10. Cells below the floor are treated as uninterpretable in E0b v2 |
| 3 | **"Defaults reproduce round 2 (tested)" was overstated** (should-fix) | New test against the round-2 code itself, via `git show 31f4d98` |
| 4 | P8 truth precision ±0.004 (minor) | Stated in §4.4 |
| 5 | P8 never triggers the cluster rule (minor) | Stated under "Not covered" |
| 6 | The Clopper–Pearson bound assumes independence (minor) | Caveat stated; a per-replicate count is added |
| 7 | Stale docstrings (minor) | Fixed |
| 8 | ABC k-CV sub-estimators ignore the seed (minor) | Seed passed through |

### 4.9c Third review: the guessing test (D-142), 2026-12-20
A fresh agent reviewed the D-142 addition. **It found no blockers.**

It confirmed:
- the lower-bound argument as implemented (continuous, categorical Brier/Gini, clipping, cluster combination);
- no leakage;
- that the formula guessers are correct;
- that prior independence holds in every problem;
- the 37-cell count and the categorical gradient.

**Disclosure:** the reviewer ran `GuessTest` on the validation problems with seeds ≥ 50,000,000 (6 replicates, plus 100 ridge-only on P2). It saw:
- no mean above the truth beyond noise;
- tightness gaps: P8 log μ_s −0.09, P8 log m −0.031, P5 nonlinear −0.034, P9 −0.066.

These runs informed **no change** to criteria or predictions. Predictions 11 and 13 are left as written and labelled descriptive. The H1 change below corrects an arithmetic error, not the criterion.

| # | Finding (severity) | How it was handled |
|---|---|---|
| 1 | **A joint-only truth could end as definite "partial" or "not identifiable"** when the guess's residual cluster fails to form (should-fix) | `hybrid_verdict` returns inconclusive if any judge's cluster combination has upper CI ≥ 0.75. Test added; listed under "Not covered" |
| 2 | **H1 chance figure used the normal distribution, not t₉;** the response to a failure was open to post-hoc reasoning (should-fix) | Chance figure recomputed; a 30-replicate recheck procedure pre-specified |
| 3 | **u ignored uncalibrated judges;** the weakness of the one-judge verdicts was not stated (should-fix) | u is now the maximum over all judges. Weakness stated in R3-e |
| 4 | **§4.7 silent on C2-H (a) and (b) failures** (should-fix) | Consequence stated for each part |
| 5 | Prediction 11 likely to fail; 13 unfalsifiable (minor) | Labelled descriptive; not reworded (no informed revision) |
| 6 | No formula guesser on P8 or P9 (minor) | Added to "Not covered" |
| 7 | `formula_H1` not registered (minor) | Registered as descriptive |
| 8 | Prior-independence assumption (minor) | Stated, with an E0b v2 check |
| 9 | `_clip_col` assumed symmetric finiteness (minor) | Assert added |

### 4.10 Freeze
Frozen 2026-12-20, before any round-3 run on registered seeds. SHA-256 of the frozen code is in `reports/p0/_work/e0b0_r3_freeze.txt`. That file also records the hash of this report *up to and including this paragraph*, i.e. everything above the results section.

Run command: `PYTHONPATH=src .venv/bin/python scripts/p0_e0b0_estimator_validation.py round3 7`.

Nothing above this line changes after the run; deviations are logged in §5.

## 5. Round 3 results (run 2026-12-20 03:09–03:23, 13.6 min, R = 10, M = 5000 + 1000)

> **Scope (S4).** These results describe how well our *estimators* measure identifiability on known-answer problems. They are not evidence that any model can learn these properties.

**Run facts.**
- Frozen code hashes verified unchanged after the run (`reports/p0/_work/e0b0_r3_freeze.txt`: estimators, guess, validation problems, script all OK).
- 0 errors. Full tables: `estimator_validation_round3.md` / `.json`.
- **Deviations from the protocol:** one labelling deviation. The descriptive "lower CI ≤ truth" count used a +0.01 tolerance not stated in §4.6 (§5.1, H1 row). No criterion was affected.

### 5.1 Outcome against the pre-registered criteria (§4.6)

| Criterion | Result | Detail |
|---|---|---|
| Strict S1, MDN | **FAIL** | 21 of 36 cells pass. Failing: P1 θ1; P2 log μ (8/10); P5 strong, nonlinear (V3, V4) and 3 nulls; P6 strong (7/10) and weak (5/10); P7 log a (8/10); P8 log m (2/10), log μ_s (V3, V4), log μ_T and 2 nulls |
| Strict S1, ABC-reg | **FAIL** | 21 of 36 cells pass. Failing: P3b (V4); P5 strong (4/10), nonlinear (V3, V4) and 3 nulls; P8 log m (6/10), log μ_s (V3, V4), log μ_T and 5 nulls; **P9 (c 0.275 vs truth 0.558; 1/10)** |
| C1, D-139 rule (safety) | **PASS** | 0 wrong of 286 definite. CP 95% upper bound on the wrong rate: 0.8% per variable-replicate (n = 370), **1.0% per definite verdict**, 2.2% per non-null definite. 0/10 replicates with any wrong |
| C2, D-139 rule (power) | **FAIL (c)** | (a) 125/180 = 69% ok; (b) nulls 151/180 = 84% ok. **(c) floor fails on 4 cells:** P5 u strong 3/10, P8 log m 0/10, P8 log μ_s 4/10, P9 z 1/10 |
| **H1, guessing test validity** | **PASS** | 37/37 cells: no mean above truth + 0.01 + 3·SE (smallest margin +0.011, P5 u strong). Descriptive: lower CI ≤ truth + 0.01 in 10/10 replicates in 36 cells and 9/10 in P2 log μ. **Strictly (no tolerance)**, the lower CI exceeded the truth in 1/10 replicates in four cells: P1 θ2, P2 log m, P2 log μ and P5 u strong (by 0.003, 0.009, 0.014 and 0.0001). Deviation: the code's descriptive count used a +0.01 tolerance the text did not state |
| **C1-H, hybrid rule (safety)** | **PASS** | **0 wrong of 351 definite.** CP upper: 0.8% per variable-replicate, **0.85% per definite**, 1.6% per non-null definite. 34 of the 241 definite "partial" or "not identifiable" verdicts rested on **one** calibrated judge: 0/34 wrong, **CP upper 8.4%** |
| **C2-H, hybrid rule (power)** | **PASS** | (a) **179/180 = 99%**; (b) nulls **162/180 = 90%**; (c) no cell below the floor |

**Pre-registered consequence (§4.7):** H1, C1-H and C2-H all pass, so **E0b v2 uses the hybrid rule (D-142) as its primary verdicts and reports the D-139 rule alongside.** Strict S1 fails for both judges, which is expected (§4.8 item 7). Under D-142 the judges are used only for upper-side evidence ("not identifiable" and "partial"). C1-H checked that use **on the cells tested**, where one-judge cases were 34.

**Exception to strict S1, made explicit for the owner:** the hybrid feeds judges that **fail strict S1** into its "partial" and "not identifiable" verdicts. §4.7 permits this, but it goes further than D-139's per-cell exception, and the owner should know that.

**D-139 rule, C2(c) failure, consequence (§4.6):** in the D-139 column of E0b v2, strongly identified uniform coordinates, mass-type and μ_s-type coordinates, and categorical-relation targets are **uninterpretable**: an inconclusive there is no evidence. §4.7 has no explicit branch for "C1 passes, C2 fails, strict S1 fails" for D-139. The owner is informed; since D-139 is now only the secondary column, nothing else follows.

### 5.2 Predictions (§4.8) checked

| # | Prediction | Outcome |
|---|---|---|
| 2 | MDN fails P6 strong and P8 log m | **Correct:** 7/10 and 2/10 |
| 3 | ABC fails the mass cells | **Half right:** P8 log m 6/10 failed; P6 strong 9/10 *passed* |
| 4 | P5/P8 nulls at risk on V1/V2 | **Partly correct.** Nulls failed: 3 MDN and 3 ABC in P5; 2 MDN and 5 ABC in P8. But 2 of the 3 MDN P5 failures (null1, null3) were on **V3** (CI coverage 7/10) with V1/V2 at 10/10, which was not predicted. V4 held on every null (uniform-null bias +0.024 to +0.044) |
| 5 | MDN P5 "g null" at risk | **Wrong:** 10/10 |
| 6 | MDN P1 θ1 may fail | **Correct:** 7/10 |
| 1 | Chance failure of strict S1 ≈ 15% | Not separately testable; the failures here are far beyond chance |
| 7 | Both judges fail strict S1 | **Correct in outcome, partly for unpredicted reasons:** MDN P2 log μ, P6 weak, P7 log a, P5 nonlinear and P8 log μ_s (V3/V4); ABC P3b (V4) and P9 (badly) |
| 8 | C1 holds | **Correct** (stress cell: 10/10 definite "partial", correct) |
| 9 | C2 uncertain | **Failed** on the per-cell floor (c) |
| 10 | H1 passes | **Correct** |
| 11 | Tightness within ≈ 0.03 on strong coordinates (descriptive) | **Mostly:** P1 0.000, P5 strong 0.000, P6 −0.003, P7 −0.001, P8 log m −0.027. **Missed:** P5 nonlinear −0.034, P8 log μ_s −0.089. Nulls scatter slightly negative (−0.044 to +0.004), as predicted |
| 12 | C2-H beats C2 on the mass cells; C2-H(b) ≥ C2(b) | **Correct:** P8 log m definite 10/10 vs 0/10; nulls 162 vs 151 |
| 13 | Categorical Brier bound may be loose (descriptive) | P3a and P3b tight (0.000, −0.003). **P9 loose (−0.094)**, yet hybrid "partial" 9/10 |

### 5.3 Observations (not criteria)
1. **The formula guessers did what was hoped** (means; per replicate, P5 strong once reached 0.9874 against 0.9862, which is noise).
   - P5 strong: the read-off formula gives 0.986 (= truth).
   - P6 strong: log(F/g) gives 0.981 against a truth of 0.984. It was chosen over the fitted guessers in 10/10 replicates.
   - P7 log a: 0.978 against 0.979.
   - Formula-only scores never exceeded the truth. They are weaker where the truth needs combining information: P5 partial 0.275 and P6 weak 0.215. The plain read-off ignores the prior and the other features, which the fitted guessers use.
2. **Strong coordinates are often underestimated, by the judges and sometimes by the guess too.**

   | Coordinate (truth) | MDN | ABC | Guess |
   |---|---|---|---|
   | P5 strong (0.986) | 0.931 | 0.979 | **0.986** |
   | P5 nonlinear (0.957) | 0.832 | 0.896 | **0.923** |
   | P8 log μ_s (0.910) | 0.809 | 0.820 | 0.821 |

   - The guess matches the truth on P5 strong and is closest on P5 nonlinear. **On P8 log μ_s it is as low as the judges (−0.089).**
   - **New finding: SBC-calibrated is not the same as accurate contraction.** MDN on P8 log μ_s was SBC-calibrated in 10/10 replicates (V2), yet its CI covered the truth in 0/10 (V3). This is different from F-21, which was ABC overconfidence.
   - Verdicts on P8 log μ_s: MDN "identifiable" in 5/10, ABC in 9/10, the guess in 10/10.
3. **ABC fails on P9** (binary target masked by a binary relation): c 0.275 against 0.558, calibrated in 2/10. MDN (0.518) and the guess (0.464, partial 9/10) are fine. ABC's categorical path is unchanged from round 2, so **E0b v2 should not rely on ABC for categorical relation targets.** The hybrid tolerates this, because one calibrated judge suffices.
4. **Cost of the review-3 joint guard.**
   - P7 log b (truth "not identifiable", c 0.058) is hybrid-inconclusive in **10/10** replicates.
   - The cause: ABC's (log a, log b) cluster combination has upper CI ≈ 1.04, and the guard (§4.3 R3-e) triggers on any judge combination with upper CI ≥ 0.75, without checking that j loads on it (log b's loading is ≈ 0.13).
   - Safe, but over-cautious. A loading check (j ≥ 0.3), mirroring the joint-only branch, is a **candidate refinement for E0b v2**. It is not applied here, because the rule is frozen.
5. **Lower CI above the truth:** strictly, this happened in 1/10 replicates in four cells (see 5.1; descriptive, since H1 is on the mean). Guess means sit slightly above the truth, within noise, in P1 θ1 and θ2, both P2 cells and P5 null4. All verdicts there were correct.
6. **Untested regime: the main remaining risk of the hybrid (review 4).**
   - Hybrid "partial" needs the judges' widened upper CI u < 0.75. That is safe only if u does not fall below the truth, and at E0b scale it did:
     - P8 log μ_s: u below the truth by up to −0.042, with both judges calibrated;
     - P5 nonlinear: the calibrated judge by up to −0.059;
     - P8 stress cell: by up to −0.008.
   - Meanwhile the guess ran ≈ 0.10 low on P8 log μ_s.
   - So a coordinate whose **true c is about 0.76–0.85 at E0b scale** could get guess lower CI < 0.75 and u < 0.75: a **wrong "partial"**.
   - Round 3 has no truth between 0.673 and 0.891, so C1-H says nothing about this case. On every identifiable cell the guess lower CI stayed ≥ 0.769.

### 5.4 Conclusion
- **The hybrid rule (D-142) passed its pre-registered criteria H1, C1-H and C2-H on P1–P9 (R = 10).** It gave 0 wrong definite verdicts out of 351 (CP upper 0.85% per definite, which assumes independence; §4.6). It was definite in 99% of non-null and 90% of null variable-replicates, and no non-null cell fell below the floor.
- **Limitations, carried into E0b v2:**
  1. **Truths of 0.76–0.85 at E0b scale are untested** and could produce a wrong "partial" (§5.3 item 6). E0b v2 should add a known-answer sentinel with c ≈ 0.8 at E0b scale, or treat "partial" verdicts with guess lower CI ≥ 0.6 as unsettled. To be decided in the E0b v2 pre-registration.
  2. Only 34 one-judge verdicts were tested (CP upper 8.4%).
  3. The §4.4 gaps remain: joint-only with a weak guesser; formula guessers at E0b scale; high-dimensional joint-only.
  4. **Null power is 0/10 for a narrow product partner when a judge's cluster forms** (P7 log b). The C2-H floor covers non-null cells only, so it does not show this.
  5. The CP bounds assume independent variable-replicates.
- **The two-judge D-139 rule is also safe, but underpowered.** It never reached a verdict on E0b-like mass (P8 log m, 0/10).
- **Next:** D-140 (b), the CoM summary fix and E0b-A re-simulation, then E0b v2 pre-registration with the hybrid rule. It must carry forward:
  - L = 199;
  - the independent-prior check for cluster scores;
  - no ABC reliance for categorical relation targets;
  - the candidate loading check on the joint guard. **Adopting it would change the validated rule**, so it needs its own pre-registered check or an owner-approved, logged deviation.

### 5.5 Independent results review (`CLAUDE.md` checkpoint 2), 2026-12-20
A fresh agent recomputed everything from the JSON: hybrid verdicts with `hybrid_verdict`, an independent D-139 implementation, S1, H1 and C1/C2. **It found no blockers.**

It confirmed:
- every PASS/FAIL verdict and every count;
- that §4.7 was applied as written;
- the freeze: the report prefix through §4.10 hashes to the frozen value, and the four code hashes match.

| # | Finding (severity) | How it was handled |
|---|---|---|
| 1 | **Untested regime:** truths 0.76–0.85 at E0b scale could get a wrong "partial" (should-fix) | §5.3 item 6; limitation 1 with an E0b v2 remedy |
| 2 | **"Validated on all 37 cells" overclaims** (should-fix) | Reworded; limitations listed; the 34 one-judge cases stated |
| 3 | **CP bounds quoted per definite but computed per variable-replicate** (should-fix) | Both denominators given |
| 4 | **The D-139 C2(c) consequence was not drawn; §4.7 has a gap** (should-fix) | Stated in §5.1 |
| 5 | **The loading-check refinement would change the validated rule** (should-fix) | Stated in §5.3 and §5.4; P7 log b power cost listed |
| 6 | Lower-CI counts used an unstated +0.01 tolerance (minor) | Strict counts given; logged as a deviation |
| 7 | Prediction 4 "correct" overstated (minor) | Now "partly correct" |
| 8 | Prediction 7 partly for unpredicted reasons; prediction 1 not checked (minor) | Added |
| 9 | §5.3 item 2 wrong for P8 log μ_s; the F-21 label wrong (minor) | Rewritten; new finding "SBC-calibrated ≠ accurate contraction" |
| 10 | Formula "never exceeded" true only for means; P5 partial wording contradictory (minor) | Fixed |
| 11 | The hybrid uses strict-S1-failing judges (minor) | Made explicit for the owner in §5.1 |

