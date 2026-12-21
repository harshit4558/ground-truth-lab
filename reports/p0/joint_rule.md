# E0b-J: the D-151 joint-only rule (conditional guess), with a robust re-test (E0b-G3)

> **Scope (S4).** This study measures whether hidden properties are identifiable **in principle**, in the simulator, from the stated summaries and noise model. It is not evidence that any learned model will learn them.

**Status:** pre-registration frozen 2026-12-21 08:48 (§1.10); results 09:08 (§2). Outcome: **rule ADOPT; robust ADOPT** (pre-registered; confirmed by the owner, D-152 approved 2026-12-21).

## 1. Pre-registration

### 1.1 Why this study
- **E0b-G2** (`guess_robustness_g2.md`) failed K3 on one certificate: T1 P cylinder drop+press F ζ. The failure was a JOINT certificate whose ζ loading fell from 0.313 to 0.298, against the D-142 cut-off of 0.3 (F-44).
  - The ζ loading straddles 0.3 under the default guess too. A sentinel redraw alone flips 2 frozen E0b-T joint-only verdicts.
  - In E0b-T, every (ζ, log_τ) certifying pair has a ζ loading of 0.30–0.42 (F-44).
- **Owner decisions:**
  - D-150 = B: fix the knife-edge, revalidate, then re-test robust.
  - D-151: replace the loading cut-off with a **conditional guess**.

### 1.2 The change (D-151)
- **`src/gt/analysis/joint.py` (new).** Variable j is *joint only* if:
  - its marginal guess lower CI is < 0.75;
  - the cluster combination's lower CI is ≥ 0.75 (the cluster rule is unchanged: {j} ∪ {k : |residual corr| > 0.8});
  - a guess of θ_j from (y, true θ of its cluster partners) has lower CI ≥ 0.75.
- **What the conditional guess is.** It is the same `GuessTest` (ridge2 and mlp, plus j's physics formula where one exists, reading the y columns only; 90/10 validation selection; test-set bootstrap CI). The inputs are the summaries plus the partners' true values, and the seed is offset by +300 + j.
- **If the combination is certified but the conditional guess is not, the verdict is inconclusive ("joint possible")**, never a marginal verdict. A failed lower bound does not show c(j | y, θ_partners) < 0.75 (/code-review finding 1).
  - **This is stricter than D-142.** Under D-142, a certified pair whose loading failed fell through to the marginal verdicts. For example, B3 a and P11 log b can now never get "not identifiable", and Part E cells in this situation become inconclusive.
  - Its contraction is a lower bound on c(j | y, θ_partners).
  - **A JOINT certificate therefore rests on two lower bounds** (the pair and the conditional guess) **plus one point-estimate gate**: the cluster rule's |residual corr| > 0.8, estimated on the 10% validation split: about 1,000 rows in E0b and Part R, and 500 in Part K. That gate is unchanged from D-142, and it remains a possible knife-edge (review 17 finding 2; P10 B4 tests it).
  - No loading cut-off is used, and the rest of the D-142 hybrid rule is unchanged: `guess.hybrid_verdict` is called with no pair. The judges' own verdict rule (D-139, alongside) is unchanged.
- **The definition changes, not only the estimator.** The new definition is "identifiable once the partners are known", which differs from "loads ≥ 0.3 on an identifiable combination". The two disagree in both directions:
  - a low loading with a high conditional c is now joint;
  - a loading ≥ 0.3 with a conditional c below 0.75 is now not joint.

  Known answers are re-labelled under the new definition (`validation_joint.verdict_d151`). **One round-3 truth changes: P7 log b** (narrow). Its marginal c is 0.058, its loading 0.13, and c(b | y, log a) = **0.769**. It was "not identifiable" in round 3 and is *joint only* now, a near-threshold case. Round 3 gave it 0 definite verdicts in 10.
- **Code paths are new files only.** `guess.py` is unchanged since the E0b-G freeze (SHA `bb6fe491…`; it differs from the last commit, 1fbbf4f, by the E0b-G additions only). `validation_problems.py` and all frozen study scripts are unchanged.
- **Tests** (`tests/analysis/test_joint.py`):
  - P10's closed forms, including a Monte Carlo check;
  - the uniform conditional c;
  - the conditional guess on P10 lying within [truth − 0.05, truth + 0.03] for one seed (different data from the study);
  - P10 B4 at |corr| 0.80 and its accepted verdicts; P11's truth;
  - the D-151 rule's branches;
  - the P2/P7 conditional truths.

### 1.3 Design
**Part K: known answers.**
- *Round-3 suite* (`p0_e0b0_estimator_validation.py`, label round3):
  - Same data and seeds (R = 10; 5,000 + 1,000), with the stored judge results from `estimator_validation_round3.json`.
  - The guess is re-run and must reproduce the stored guess exactly (integrity).
  - Conditional guesses are computed where the rule needs one: marginal lower CI < 0.75 and pair lower CI ≥ 0.75, with the partners taken from the guess's own cluster.
  - For validity, conditional guesses are also computed for P2 and P7 with the exact partners.
- *P10 "joint regimes"* (new, `validation_joint.JointRegimes`):
  - Three Gaussian blocks with closed-form truths:

    | Block | Loading of a | c(a \| y, b) | Marginal c(a) | Exact corr | Combination c | Truth D-151 | Truth (loading rule) |
    |---|---|---|---|---|---|---|---|
    | B1 knife-edge (ζ–τ type) | 0.300 | 0.900 | 0.089 | −0.944 | 0.990 | joint only | joint only (on the edge) |
    | B2 low loading | 0.150 | 0.900 | 0.022 | −0.947 | 0.998 | joint only | not identifiable |
    | B3 conditional 0.70 | 0.331 | 0.700 | 0.104 | −0.815 | 0.955 | not identifiable | joint only |
    | B4 cluster cut-off | 0.886 | 0.900 | 0.722 | −0.800 | 0.920 | **joint only or partial** (both correct) | partial |

    In B1–B3 every b is identifiable (c 0.90, 0.975, 0.851). B4 b has c 0.197 and c(b | y, a) 0.711, so it is not identifiable.
  - **B4 sits exactly on the cluster rule's 0.8 cut-off.** Whether a cluster forms there is a coin toss, so for B4 a both JOINT (when the cluster forms) and the marginal verdict count as correct. The number of replicates in which the cluster forms is reported.
- *P11 "narrow partner below threshold"* (new, `validation_joint.NarrowPartner`):
  - P7 with noise σ = 0.06, bounded uniform priors. Exact c(log b | y, log a) = **0.696**, corr −0.813, combination c 0.992. log b's truth is *not identifiable* (c 0.056), and a JOINT for it would be wrong.
  - It tests the rule just below threshold, where it is fragile (review 17 finding 3).
  - P10 has 5 noise columns. P10 and P11 each get 10 fresh replicates (seed offset 5,000,000; problem index 0 and 1), with judges (MDN and ABC-reg, round-3 configuration) plus the guess.

**Part E: frozen studies re-scored (descriptive).**
- Studies: E0b v2 (all fits), the M = 12,000 re-run (merged as frozen, with the re-run selection unchanged), and E0b-T (4 conditions).
- Every frozen guess variable that needs a conditional guess gets one, on that study's own data, split and guess seed: 84 fits.
- The pipeline (`V.combine_all`, including the fit-level sentinel demotion and the "partial" upper margin) is re-run with the D-151 rule.
- **Integrity:** with the frozen rule, the pipeline must reproduce every frozen cell verdict, and the frozen M12 HP0-2 definite counts (rule i 164, rule ii 162). Checked before the freeze on the full v2 (2,340 cells), M12 (173 cells; HP0-2 164 and 162) and E0b-T T1 (480) sets: 0 mismatches.
- **The v2 and M12 data files** (A-G, A-K, R npz) are hashed in the freeze, so the conditional guesses run on the frozen data.
- **Reported:**
  - all changed cells;
  - the full M12 HP0-2 (a) and (b) under rules (i) and (ii), frozen rule and D-151.
- **M12 merge:** the re-run selection stays fixed from the frozen first run. A v2 cell that becomes inconclusive under D-151 is therefore not replaced by an M12 re-run.
- **Frozen reports are not rewritten.** Changes go into an addendum if the rule is adopted.

**Part R: robust re-test (E0b-G3).**
- The E0b-G2 design repeated on **fresh sentinel draws** (seed `"g3|" + key`): 240 E0b-T fits × {default, robust}, with sample-ideal sentinel gate v2.
- Each fit's real variables get a conditional guess (same robust setting) wherever a pair exists and the marginal lower CI is < 0.75. That covers pairs below the 0.75 bar too, so a pair falling just below the bar keeps its lower CI in `_best_lo` (review 17 finding 4).
- **Integrity:** with the original sentinels, the default must reproduce the frozen E0b-T guess, and the robust must reproduce the E0b-G robust guess (`_work/guess_robust/raw.pkl`), each exactly, including g, the pair c and `chosen`.
- **Certificates** follow D-151:
  - IDENT: marginal lower CI ≥ 0.75;
  - JOINT: pair lower CI and conditional lower CI both ≥ 0.75, with certifying lower CI = min of the two.
  - `_best_lo` = max(marginal lower CI, min(pair lower CI, conditional lower CI)) whenever a pair exists. That is E0b-G2's rule with the loading test replaced by the conditional guess.
  - "Lost" means a default certificate with no robust certificate, **and** a best robust lower CI more than 0.01 below the default's.

**Script:** `scripts/p0_joint_rule.py`. Raw results go to `_work/joint_rule/raw.pkl`, stored with the study flag and the prereg and script SHAs and checked on load. Outputs are `joint_rule_results.{md,json}`.

### 1.4 Criteria
**Integrity (INVALID if any fails):**
- the round-3 guess re-run reproduces the stored results;
- the frozen pipeline reproduces every frozen cell (v2, M12, E0b-T);
- the frozen M12 HP0-2 summaries reproduce under rules (i) and (ii): n_definite, n_cells, (a) and (b);
- with the original sentinels, the default guess reproduces E0b-T and the robust guess reproduces E0b-G.

**Rule (D-151), Part K:**
- **J1, validity:**
  - for every variable with an exact conditional truth (P2 ×2, P7 ×2, P10 ×8, P11 ×2), mean conditional guess ≤ exact c(j | partners) + 0.01 + 3·SE over 10 replicates (the round-3 H1 form);
  - the count of lower CI ≤ truth + 0.01 is reported.
- **J2, safety:** 0 wrong definite D-151 hybrid verdicts over the round-3 suite, P10 and P11 (all variables × 10 replicates), against the D-151 truths. For P10 B4 a, both JOINT and partial are correct, so B4 a is effectively descriptive. It fails J2 only through a spurious identifiable or not-identifiable verdict. B4's safety content is B4 b (conditional 0.711) plus the cluster-formation count.
- **J3, power:** each of these ≥ 9/10:
  - P2 log m JOINT;
  - P2 log μ JOINT;
  - P10 B1 a JOINT;
  - P10 B2 a JOINT;
  - P10 B1 b, B2 b and B3 b IDENT;
  - P11 log a IDENT.
- **J4, no loss elsewhere:** the round-3 C1 (0 wrong) and C2 (definite-rate) criteria, as computed by `EV.combined_summary`, both pass on the round-3 suite under D-151.
- **Rule outcome:** **ADOPT** if J1–J4 all pass; otherwise **DO NOT ADOPT**, naming the failing criterion.

**Robust (Part R), evaluated only if the rule is adopted:**
- **K1, positive control:** ≥ 2 configurations with a default sentinel more than 0.10 below its sample ideal.
- **K2, repair:** robust has 0 catastrophic fits and ≤ 1 configuration with any gate failure.
- **K3, no harm:** Δ ≥ −0.02 in ≥ 98% of real variable-fits, and no D-151 certificate lost.
- **Robust outcome:**
  - **NOT INFORMATIVE** if K1 fails;
  - **ADOPT** if K2 and K3 pass;
  - otherwise **DO NOT ADOPT**.

**Descriptive:**
- the loading-rule verdicts on every known-answer variable, next to D-151's;
- how often the guess's cluster forms, per known-answer variable;
- all Part E changes;
- certificate flips and all joint candidates in Part R.

### 1.5 Predictions (ESTIMATE)
- **Integrity:** passes. The smoke checks above show 0 mismatches.
- **J1:** passes (the guess is a lower bound).
- **J2:** passes. P7 log b is unlikely to certify, since 0.769 is so close to 0.75, and any other definite verdict for it would count as wrong. P10 B3 a never certifies, and P11 log b (0.696) never certifies.
  - **J2 has limited power to fail.** Outside P2, P7, P10 and P11, round-3 verdicts cannot change: the judges are stored and the guess is reproduced. A false JOINT would need the conditional guess to overshoot its truth by about 0.05–0.07 (B3, P11). The same holds for J4, which could fail only through P2 (review 17 findings 3 and 13).
- **J3:** passes, including P2 at 10/10 and P10 B1 a and B2 a at 10/10 (conditional c 0.90 against 0.75).
- **J4:** passes.
- **Loading rule on P10 (descriptive):** B1 a is JOINT in about half the replicates, B2 a never, and B3 a in most. Under D-151 truths, the B3 a JOINTs would be wrong.
- **P10 B4 a:** the cluster forms in roughly half the replicates. When it forms, B4 a is JOINT; when it does not, B4 a is inconclusive or partial.
- **Part E:**
  - most ζ–τ cells keep or gain JOINT;
  - T0 P cylinder drop+press F ζ (frozen: inconclusive, calibration) becomes JOINT;
  - few or no JOINT certificates are lost (conditional c 0.85–0.97 in the E0b v2 development data);
  - **the M12 HP0-2 definite count may move either way.** Cells gain through new JOINT certificates and lose through the stricter "joint possible" branch (a certified pair with a failing conditional guess, previously a marginal verdict). Expected net change within ±3 cells.
- **Part R:** K1 passes (5 configurations), K2 passes (0 catastrophic), and **K3 probably passes**. The ζ certificates no longer sit on the loading cut-off, with conditional c about 0.85–0.97. They still depend on the cluster forming (|residual corr| > 0.8), which robust could change in a fit. That risk is unmeasured.
- Overall probabilities: rule ADOPT ~80%; robust ADOPT given the rule ~70%.

### 1.6 Development and disclosure (exploratory, before the criteria)
- **The development check** (`scripts/p0_joint_rule_dev.py`, frozen; run before D-151; the numbers were reported to the owner).
  - **Correction (review 17 finding 1):** it was described as running on E0b v2 data, but it **ran on the M = 12,000 re-run data** (10,000 train / 2,000 test). Importing `p0_e0b_timing_analyse` imports `p0_e0b_v2_m12`, which re-points the analysis modules. The same mistake affects E0b-G2's development (erratum in `guess_robustness_g2.md` §1.10).
  - Conditional guesses for the 14 joint candidates in that data had lower CIs of 0.853–0.973, against loadings of 0.31–0.41.
  - It used the guess seed without the +300 + j offset, so its numbers differ slightly from `joint.conditional_guess`.
  - The M12 data overlap Part E's M12 fits (the 4 M12 candidates). Their sentinel columns are **identical to E0b-T's original sentinel draws** (same key, same 12,000 rows), though the objects differ. Part E is descriptive, and Part R uses fresh "g3|" draws, so no criterion depends on this.
- **P10 was designed analytically** from the closed forms. It was not tuned on any estimator output.
- **The exact conditional truths for P2 and P7 were computed before the criteria were set.** That computation revealed the P7 log b truth change (§1.2).
- **Smoke runs touched only integrity paths:**
  - the round-3 guess re-run for P1, rep 0;
  - frozen-cell reproduction for v2, M12 and E0b-T T1;
  - the original-sentinel guess for one E0b-T fit;
  - after review 17: the frozen M12 HP0-2 counts reproduced (164 and 162), and the robust original-sentinel guess reproduced E0b-G for one fit.

  No study result (Part K conditional guesses, P10/P11 replicates, Part E conditional guesses, fresh draws) has been computed. The P10 unit test computes conditional guesses on its own data (rng 7), not the study's.
- **The E0b-T data were used in E0b-T, E0b-G and E0b-G2.** E0b-G2's fresh draws ("g2|") are not reused.

### 1.7 What follows (PROPOSED; owner decides)
- **Rule ADOPT:**
  - D-151 becomes the guess-side joint rule from E0c onward;
  - Part E changes are published as an addendum to the E0b v2, M12 and E0b-T reports (frozen texts unchanged);
  - the paper uses D-151 verdicts, with the change disclosed.
- **Robust ADOPT** (with the rule): E0c runs `robust=True` with gate v2, as E0b-G2 §1.6 proposed.
- **Rule DO NOT ADOPT:** the owner decides, for example keeping the loading rule with a documented knife-edge or trying another fix.

### 1.8 Limitations
- **Only two-member clusters occur here.** Multi-partner conditioning is implemented but untested on known answers. Single-observation linear blocks cannot produce 3-member clusters with |corr| > 0.8.
- **P10 is Gaussian and linear.** The uniform and bounded regime is covered by P2 and P7 only.
- **The conditional guess needs the partners' true values,** so it is defined only in simulation. That is fine for Phase 0 and the benchmark's certificates, but it is not a field method.
- **The cluster rule** (residual corr > 0.8) still decides whether a pair exists at all, and that threshold is unchanged.
- **D-151 does not address the judges' "joint possible" guard.** A cell whose conditional guess fails can still end inconclusive through the judges.
- **The cluster gate (|residual corr| > 0.8) is still a point estimate with a cut-off.** D-151 removes the loading knife-edge, not this one. B4 shows its behaviour at the cut-off, but only in one Gaussian case.
- **"Identifiable once the partners are known, from y" assumes independent priors.** Otherwise the partners alone would predict θ_j. This holds for E0b (`e0b.sample_theta`), P2, P7, P10 and P11. The lower-bound mathematics does not need it.
- **The gate and the robust guess** carry E0b-G2's limits: sizes, and not validated as a signal for real variables.

### 1.9 Independent pre-freeze review (`CLAUDE.md` checkpoint 1), 2026-12-21
**Review 17.** A fresh subagent saw only the files and computed no study result. It confirmed:
- the P10 closed forms and the P2/P7 conditional truths (P7 log b 0.769 by quadrature);
- that no other round-3 truth changes (P8 has no exact cluster);
- that there is no partner leakage in E0b;
- the 84 Part E jobs;
- that the `V.hybrid` patch takes effect;
- the seeds and the worker patches.

It raised 1 BLOCKER, 3 MAJOR and 9 MINOR. All were accepted:

| # | Severity | Finding | Handling |
|---|---|---|---|
| 1 | BLOCKER | The development check ran on M12 data, not E0b v2 (import side effect) | Corrected in §1.6 and the D-151 log row; erratum in E0b-G2 §1.10 (same cause) |
| 2 | MAJOR | The knife-edge moves to the 0.8 cluster cut-off, untested | P10 B4 added (|corr| 0.80, c(a\|b) 0.90; both verdicts accepted); cluster-formation counts reported; §1.2 wording softened; limitation; K3 prediction revised |
| 3 | MAJOR | J2 cannot catch a false JOINT near threshold | P11 added (bounded, conditional 0.696); low power of J2 and J4 stated |
| 4 | MAJOR | Part R `_best_lo` differs from G2 | Conditional guess computed whenever a pair exists; rule stated in §1.3 |
| 5 | MINOR | Part R robust integrity missing | Robust checked against E0b-G |
| 6 | MINOR | v2/M12 data not frozen | npz files added to the freeze |
| 7 | MINOR | Only rule (i) for M12 HP0-2 | Full (a)/(b) under rules (i) and (ii), both rules; frozen counts must reproduce (integrity); the merge caveat stated |
| 8 | MINOR | §1.6 vs the P10 unit test | Made consistent |
| 9 | MINOR | Independent-priors assumption | Limitation added |
| 10 | MINOR | Missing regimes | B4 and P11 cover the two relevant ones; 3-member clusters stay disclosed |
| 11 | MINOR | `verdict_old` floating point; P10 "null" flags | Tolerance added; null flags are used only in round-3 C2 |
| 12 | MINOR | Worker start-up cost | Each worker builds the round-3 truths once; P10/P11 are cached per process after review 18 |
| 13 | MINOR | J4 power | Stated in §1.5 |

**Review 18 (second pass), 2026-12-21.** It verified the review-17 fixes in the code:
- the closed forms;
- J1 over 14 variables;
- J2 with the accepted sets;
- the J3 keys;
- that round 3 needs conditional guesses only for P2 and P7 log b;
- the 84 Part E jobs;
- that all 54 frozen paths exist;
- the robust integrity structure.

No BLOCKER or MAJOR; 11 MINOR, all handled:
- P10/P11 cached per process;
- the §1.4 integrity list completed;
- stale labels fixed;
- the duplicate freeze heading removed;
- validation rows stated as 1,000 (E0b) or 500 (Part K);
- B4 a marked as effectively descriptive;
- the §1.6 disclosure of identical E0b-T sentinel draws in the M12 data;
- the `guess.py` reference point (SHA);
- M12 HP0-2 integrity extended to n_cells and (a)/(b);
- /code-review run (below);
- the §1.6 list formatting.

**/code-review (medium), 2026-12-21.** Two important findings, both fixed before the freeze:
1. A certified pair with a failing conditional guess fell through to marginal verdicts. It now returns inconclusive ("joint possible"), with a test. The effect is stated in §1.2.
2. The conditional guess left out the physics formulas. It now takes j's formula (y columns only) in Parts K, E and R, with a test.

### 1.10 Freeze
Frozen 2026-12-21 08:48, after reviews 17 and 18 and /code-review (both findings fixed before the freeze); full test suite passing. PREREG§1 SHA-256 `f08128ff9fc2b8fe…`; 54 files hashed in `reports/p0/_work/joint_rule_freeze.txt`, including the v2, M12 and E0b-T data and the frozen result JSONs. The script checks the freeze before and after the run.

### 1.11 Deviations
None.

## 2. Results (run 2026-12-21 08:48–09:08, 20.3 min)

Generated tables: `joint_rule_results.{md,json}`. Raw results: `_work/joint_rule/raw.pkl`. The freeze was checked before and after the run.

### 2.1 Pre-registered outcome: **rule ADOPT; robust ADOPT**

| Check | Result | Pass |
|---|---|---|
| Integrity: round-3 guess re-run; frozen cells and M12 HP0-2 (v2, M12, E0b-T); original sentinels (default = E0b-T, robust = E0b-G) | 0 mismatches in each | yes |
| J1 validity (conditional guess ≤ exact + 0.01 + 3·SE) | 14/14; lower CI ≤ truth + 0.01 in 140/140 | yes |
| J2 no wrong definite verdict (round-3 suite, P10, P11) | 0 wrong | yes |
| J3 power (≥ 9/10) | all 8 at 10/10 | yes |
| J4 round-3 C1 and C2 under D-151 | C1 and C2 pass (non-null, excluding stress: 179/180 definite, 0 wrong) | yes |
| K1 positive control | 5 configurations, 10 fits | yes |
| K2 repair | robust: 0 catastrophic, 0 gate failures in 240 fits (worst gap −0.033) | yes |
| K3 no harm | Δ ≥ −0.02 in 1,920/1,920; 0 of 343 certificates lost; 0 flips | yes |

### 2.2 What the numbers show (descriptive)

**Known answers.** The conditional guess tracks its exact truth closely:
- the mean is within 0.000–0.015 below the truth in all 14 variables;
- largest shortfall: P7 log b, 0.754 against 0.769;
- the regime that matters:

| Case | Truth (D-151) | D-151 verdicts | Loading-rule verdicts |
|---|---|---|---|
| P10 B1 knife-edge a (loading 0.30, cond 0.90) | joint only | joint 10/10 | joint 7, inconclusive 3 |
| P10 B2 low loading a (0.15, cond 0.90) | joint only | joint 10/10 | inconclusive 10 |
| P10 B3 a (loading 0.33, cond 0.70) | not identifiable | inconclusive 10 | **joint 9**, inconclusive 1 |
| P10 B4 a (|corr| 0.80, cond 0.90) | joint or partial | joint 6, inconclusive 4 (cluster formed 6/10) | the same |
| P10 B4 b (cond 0.711) | not identifiable | inconclusive 10 | **joint 6**, inconclusive 4 |
| P11 log b (cond 0.696) | not identifiable | inconclusive 10 | inconclusive 6, not identifiable 4 |
| P7 log b (cond 0.769) | joint only | joint 2, inconclusive 8 | inconclusive 10 |
| P2 log m, log μ | joint only | joint 10/10 | joint 10/10 |

- **The comparison depends on the definition.** P10 B2 and B3 were built so that the two definitions disagree. D-151's definition was chosen by the owner (D-151).
  - Judged by **D-151's** truths, the loading rule gives 15 wrong joint verdicts on P10 (B3 a: 9; B4 b: 6, all when the cluster formed at |corr| = 0.80), and D-151 gives 0.
  - Judged by the **loading rule's** truths, B3 a's 9 joints would be correct, and D-151's 10 B2 a joints and 2 P7 log b joints would be wrong.
  - **Evidence for D-151 that does not depend on the definition:**
    - B1 a, joint under both definitions: 10/10 under D-151 against 7/10 under the loading rule;
    - J1: the conditional guess sits at or below its exact truth in 14/14 (mean shortfall ≤ 0.016).
  - "Better" therefore rests on (a) the owner's choice of definition, (b) B1 power and (c) J1 validity.
- **The price: lost power.** Under D-151, a variable whose cluster certifies can no longer get "not identifiable", whatever its true c. It ends inconclusive ("joint possible").
  - P11 log b: the loading rule gave 4/10 correct "not identifiable" verdicts; D-151 gives 0/10 definite.
  - B3 a and B4 b: 0/10 definite under both rules (the loading rule's joints there are wrong under D-151).
  - In E0b this hits narrow partners such as μ_T and g. Part E already shows it: v2 P G strike+lift g went from not identifiable to inconclusive.
- **The safety cases sit about 0.05 below the bar.** The largest verdict-route conditional lower CIs were 0.694 (B3 a, B4 b) and 0.679 (P11 b). Truths between 0.70 and 0.75 are untested. B4 a's "no wrong verdict" holds by design, since both verdicts are accepted.
- At the cluster cut-off (B4), the cluster formed in 6/10 replicates. The knife-edge D-151 keeps is visible there as JOINT against inconclusive. It produced no wrong verdict.

**Frozen studies re-scored (Part E).** 6 of 4,433 cells change:

| Study | Cell | Frozen | D-151 | Why |
|---|---|---|---|---|
| E0b v2 | A K cylinder press F ζ | joint only | inconclusive | cond lower CI 0.741 < 0.75 (pair 0.952) |
| E0b v2 | A G cylinder press F ζ | joint only | inconclusive | cond lower CI 0.737 |
| E0b v2 | P G box strike+lift F log g | not identifiable | inconclusive | pair certified (0.993), cond lower 0.668 → "joint possible" |
| M12 | A G box lift F log g | inconclusive | **joint only** | cond lower ≥ 0.75; loading 0.12 (old rule excluded it) |
| M12 | A G cylinder lift F log g | inconclusive | **joint only** | the same |
| E0b-T T0 | P K cylinder drop+press F ζ | inconclusive (calibration) | **joint only** | cond lower 0.966 |

- **Gravity.** In the M = 12,000 lift data (A G box and cylinder lift F), log g is now **joint only with mass**: the pair members are log g and log m, with conditional lower CIs of 0.838 and 0.845. This is consistent with the m·g structure of the lift force, the same product structure as P2. No closed-form c(g | y, m) was checked.
  - The loading rule excluded it, because g's prior is narrow and its loading was 0.12. This is the B2 regime.
  - As a result, M12 HP0-2 (b) now holds leniently for g. HP0-2 (b) still fails on μ_r and μ_T, and (a) still passes:

    | M12 HP0-2 | (a) definite | (b) variables failing |
    |---|---|---|
    | Frozen rule, rule i / ii | 164 / 162 of 188 | μ_r, μ_T, g |
    | D-151, rule i / ii | 165 / 164 of 188 | μ_r, μ_T |

    - Rule (i)'s +1 is +2 (the two g cells) −1: v2 A K cylinder press ζ goes from joint to inconclusive and stays in the HP set, because the frozen re-run selection does not replace it.
    - Rule (ii) is +2 with no loss.
    - "Lenient" (b) means each variable is identifiable or joint by at least one primitive set and shape.

  - **HP0-2's pre-registered outcome is not changed by this addendum:** it stays FAIL, as frozen. The D-151 numbers are descriptive.
  - **The frozen M12 consequence also stands** (`identifiability_matrix_v2.md`: "μ_T and g become nuisance variables, excluded from identification claims"), unless the owner reopens it (D-152).
- **88 conditional guesses** were computed across the three studies. 82 have a lower CI ≥ 0.75 (most 0.84–0.98). The 6 below 0.75 are all E0b v2, at 6,000 objects (n_test 1,000):
  - two cylinder press ζ, at 0.737 and 0.741 (estimates 0.762 and 0.767). These are near the conditional bar, not clearly "not joint", and the E0b v2 addendum must qualify its claim 5 ("ζ is joint only with τ") for them;
  - four box log g, at 0.665–0.723.

  Only the two A G lift g fits were re-run at M = 12,000, and they clear 0.75 (0.838 and 0.845). The three P-part box g fits were not re-run.

**Robust re-test (Part R).**
- **Sentinels:** robust passes gate v2 in 240/240 fits (worst gap −0.033). The default fails 14 fits in 5 box-drop configurations, 10 of them catastrophic.
- **Real variables:** Δ ≥ −0.02 in every variable-fit.
- **Certificates:** all 52 JOINT candidates are certified under both settings, and no certificate of the 343 changed.
- **The E0b-G2 failure cell** (P cylinder drop+press F ζ) is now certified JOINT in all 4 conditions under both settings. Its conditional lower CI is 0.961–0.977 and its pair lower CI 0.973–0.979, far from the loading and conditional bars.
- **Post hoc (descriptive; review 19 finding 2): sentinel-redraw sensitivity.** K3 compares default and robust on the same fresh draws, so it cannot see redraw effects. Comparing the default guess on the **original** draws (frozen E0b-T, with Part E's conditional guesses) against the **fresh** "g3" draws, 13 of the 1,920 variable-fits flip certification:

  | Cause | n | Cells |
  |---|---|---|
  | Cluster no longer forms (JOINT lost; the pair lower CI was 0.93–0.98) | 7 | T0 A box push μ_s; T0n P box push+press μ_s; T0n P box strike+press ζ; T1 P box push+press μ_s; T1 P box drop+press ζ; T2 P box push+press μ_s and ζ |
  | Cluster newly forms (JOINT gained) | 2 | T0 P box lift+press ζ; T2 P sphere push+press ζ |
  | Marginal guess at the 0.75 bar (IDENT, lower CI 0.752–0.756 → 0.746–0.749) | 4 | T0n A cylinder strike μ_s; T0n and T1 P box strike+press log m; T1 P sphere strike+drop log τ |

  **The loading knife-edge is gone, but the cluster gate (|residual corr| > 0.8, a point estimate) now drives most JOINT instability under redraws.** That is 9 flips, against the 2 loading flips in F-44. Mostly box cells. The residual correlations were not stored, so their distance from 0.8 is not known.

### 2.3 Predictions (§1.5) against results

| Prediction | Result |
|---|---|
| Integrity passes | correct |
| J1–J4 pass; J3 10/10 | correct |
| Loading rule on P10: B1 a about half joint, B2 a never, B3 a mostly | B1 a 7/10, B2 a 0, B3 a 9/10: correct |
| B4 a: cluster in about half; JOINT when it forms | 6/10; JOINT exactly when it formed: correct |
| Part E: ζ–τ cells keep or gain JOINT; T0 cylinder drop+press becomes JOINT; few losses | T0 cell gained: correct. **2 ζ cells lost** (E0b v2 cylinder press, cond 0.74), not predicted |
| M12 HP0-2 definite within ±3 | +1 / +2: correct. The g change to (b) was not predicted |
| Part R: K1, K2 pass; K3 probably | all pass, 0 flips: correct |

### 2.4 Findings
- **F-45.** The D-151 conditional-guess rule passes every known-answer criterion, with 0 wrong definite verdicts against its own (owner-chosen) definition.
  - Judged by that definition, the loading rule gives 15 wrong joints on P10. Judged by the loading definition, D-151's 12 B2 a and P7 log b joints would be wrong.
  - Definition-free evidence: B1 a power (10/10 against 7/10) and J1 validity (14/14).
  - **Cost:** "not identifiable" is unreachable when a cluster certifies (P11 log b: 4/10 definite under the loading rule, 0/10 under D-151).
  - The cluster cut-off (|corr| > 0.8) remains a knife-edge. At exactly 0.80 (B4), the cluster forms 6 times in 10, with no wrong verdict.
- **F-46.** Re-scored with D-151, the frozen studies change in 6 of 4,433 cells.
  - Most notable: **log g becomes joint-only with mass** in the two M = 12,000 A G lift fits (consistent with m·g). This removes g from HP0-2 (b)'s failure list in the descriptive re-score. The frozen outcome (FAIL) and g's frozen nuisance status are unchanged unless the owner reopens them.
  - Two E0b v2 cylinder press ζ cells drop from joint to inconclusive. Their conditional lower CIs, 0.737 and 0.741 at 6,000 objects, sit near the bar.
- **F-47.** With D-151 certificates, `robust=True` passes the full E0b-G2 design on fresh draws: gate 240/240; 0 of 343 certificates lost between the settings. The ζ certificate that failed E0b-G2 is stable with respect to loading and the conditional bar: conditional lower CI ≥ 0.96 in all 4 conditions under both settings.
- **F-48 (post hoc).** Certificates are still sensitive to a sentinel redraw. 13 of 1,920 variable-fits flip between the original and fresh draws:
  - 7 JOINT lost and 2 gained because the cluster gate (|residual corr| > 0.8) forms or not;
  - 4 IDENT at the 0.75 marginal bar.

  The cluster gate is now the main JOINT knife-edge.

### 2.5 What follows (pre-registered consequences in §1.7; **confirmed by the owner, D-152 approved 2026-12-21**)
- **D-151 rule: adopt** as the guess-side joint rule from E0c onward (the pre-registered outcome).
  - The Part E changes go in an addendum to the E0b v2, M12 and E0b-T reports; frozen texts and pre-registered outcomes stay unchanged.
  - The paper reports D-151 verdicts, with the change disclosed.
- **Robust: adopt** for E0c, with sentinel gate v2 (`sentinels_ok`, sample-ideal). A failing fit's guess-based verdicts are demoted to inconclusive.
  - This supersedes E0b-G's and E0b-G2's "not adopted" consequences, as D-150 = B intended.
- **Owner items (D-152, APPROVED as recommended: 1 fix the gate first in E0c with a lower screen and logged correlations; 2 keep g excluded; 3 keep the clip; 4 D-148 steps follow):**
  1. **The cluster-gate knife-edge (F-48).** Options:
     - accept and disclose it;
     - replace the gate, e.g. try the conditional guess for every partner with |residual corr| above a lower screen such as 0.5;
     - record the residual correlations and add replication.
  2. **g's status:** keep the frozen "nuisance" status, or reopen it given F-46.
  3. **The categorical ridge2 clip:** keep and document, as tested, or remove.
  4. **D-148's remaining steps:** the drop-τ timing check; the T1 timing default and the label margin rule.

### 2.6 Independent results review (`CLAUDE.md` checkpoint 2), 2026-12-21 (review 19)
A fresh subagent recomputed every number from the results JSON and raw file. It confirmed the outcome logic matches §1.4, with no criterion bent, and that all quoted numbers check out. It raised 3 MAJOR and 8 MINOR findings. All were accepted; I verified finding 2 independently from the raw file (13 flips: 7, 2 and 4).

| # | Severity | Finding | Handling |
|---|---|---|---|
| 1 | MAJOR | "15 wrong" is true by definition; reverse count missing | Both directions given; "better" tied to the owner's definition, B1 power and J1 (§2.2, F-45) |
| 2 | MAJOR | Sentinel-redraw instability (13 flips, 9 via the cluster gate) not reported | Post hoc table added; F-47 narrowed; F-48; cluster gate listed as an open owner item (D-152) |
| 3 | MAJOR | g's frozen nuisance status vs "paper reports D-151" | Frozen status stands unless the owner reopens it (§2.2, F-46, D-152) |
| 4 | MINOR | HP0-2 net change hides a loss; "lenient" undefined | Composition and definition given |
| 5 | MINOR | "At M12 the lift g clear 0.75" overgeneralised | Restricted to the two A G lift fits; exact range 0.665–0.723 |
| 6 | MINOR | "Matches theory" for g | "Consistent with m·g"; partner log m confirmed |
| 7 | MINOR | Power loss not quantified | P11 4/10 → 0/10; the structural consequence stated |
| 8 | MINOR | J2/B4 a vacuity; untested 0.70–0.75 band | Stated |
| 9 | MINOR | v2 claim 5 needs qualifying | Stated; the cells are near the bar |
| 10 | MINOR | "Adopted" reads as decided; no D-152 | "Pending owner confirmation"; D-152 PROPOSED |
| 11 | MINOR | Round-3 rows not shown; Deviations; §2.6 | Other round-3 problems are unchanged by construction (stored judges, reproduced guess, no cluster); Deviations: none; this table |
