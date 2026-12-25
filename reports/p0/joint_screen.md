# E0c-0: the screened joint rule (cluster at |residual corr| > 0.6, guard band 0.5–0.6)

> **Scope (S4).** This study measures whether hidden properties are identifiable **in principle**, in the simulator, from the stated summaries and noise model. It is not evidence that any learned model will learn them.

**Status:** frozen 2026-12-21 (§1.10); run 13:46–14:28; outcome **DO NOT ADOPT** (S1), after a check-bug deviation (§1.11).

## 1. Pre-registration

### 1.1 Why this study
- **E0b-J** (`joint_rule.md`) adopted the D-151 joint rule: JOINT if the marginal guess lower CI is < 0.75, the cluster combination's lower CI is ≥ 0.75, and the conditional guess of j given its partners' true values has lower CI ≥ 0.75.
- **F-48 (post hoc, results review 19):** the cluster is formed from partners with |residual corr| > 0.8, a point estimate on the validation split. Between the original and a fresh sentinel draw, 13 of 1,920 E0b-T certificates flipped (default setting): 7 JOINTs lost and 2 gained because the cluster formed or not, plus 4 at the 0.75 marginal bar.
- **Owner decision D-152 (2), 2026-12-21:** fix the cluster gate as the first step of E0c. Run the conditional test for every partner above a lower |corr| screen, and record the residual correlations.

### 1.2 The change (screened rule; PROPOSED D-153)
- **Cluster:** S_j = {j} ∪ {k : |residual corr| > **0.6**} instead of > 0.8.
- **Guard band (review 20, finding 3):** if j's marginal lower CI is < 0.75, no certified cluster exists, and some partner has |residual corr| in **(0.5, 0.6]**, the verdict is inconclusive ("joint possible, guard band").
  - **Why:** the judges' own "joint possible" guard (`guess.hybrid_verdict`) uses their 0.8 cluster (`EV.joint_for`). It cannot protect a joint-only truth at |ρ| just above 0.6 whose estimated correlation falls below 0.6.
  - **Margin:** the validation-split correlation has a sampling SD of about (1 − ρ²)/√n_val, roughly 0.03 at n_val = 500. So a true |ρ| > 0.6 rarely estimates below 0.5.
- **Pair guard (/code-review finding 1):** if j's marginal lower CI is < 0.75 and a screened cluster exists whose combination is not certified but has upper CI ≥ 0.75, the verdict is inconclusive ("joint possible"). Without it, a cluster at |ρ| in (0.6, 0.8) with a narrowly failed combination would fall to the judges, whose guard sees only 0.8 clusters.
- **Otherwise D-151 is unchanged** (`joint.hybrid_verdict_d151`):
  - JOINT iff marginal lower CI < 0.75, the combination's lower CI ≥ 0.75 and the conditional guess of j given θ_(S_j \ j) has lower CI ≥ 0.75;
  - a certified combination with a failing conditional guess gives inconclusive ("joint possible");
  - otherwise the D-142 marginal verdict.
- **Code:**
  - `src/gt/analysis/screen.py` (new): `ScreenedGuess` = `GuessTest` plus the validation residual-correlation matrix (stored, D-152) and `recluster(thr)`, so the same fit is scored at 0.8 (integrity) and 0.6. It also holds `guard_band` and `hybrid_verdict_screen`.
  - Marginal guesses do not depend on the cut-off; a test checks this.
  - `guess.py` and `joint.py` are not modified.
- **Why a lower screen should not create false certificates.** The conditional guess certifies, not the screen.
  - Adding partners can only raise c(j | y, θ_P). It also raises the combination's c on the validation split, where the direction is chosen as a smallest eigenvalue over a larger set; on the test split this holds only approximately.
  - The cost is power: a variable with an identifiable partner (e.g. log m) gets a certified combination easily, so a failing conditional guess ends "joint possible" instead of a marginal verdict. The guard band adds to this cost. Both are measured (Part E reason counts; Part K).
- **Why it should be stable.**
  - For a two-variable Gaussian posterior, c(j | y, θ_k) = 1 − (1 − c_j)(1 − ρ²). At |ρ| ≤ 0.6, JOINT needs c_j ≥ 0.61, so the screen's own cut-off decides only for variables already near the identifiable bar.
  - With several partners each near the screen the bound is weaker.
- **How 0.6 was chosen (in-sample; review 20, finding 1).** D-152 gave 0.5 as an example. The choice of 0.6 was made after a development probe on **6 of the 240 E0b-T configurations** (default, original draw; §1.6).
  - In those 6, the physics correlations (μ_s–m, ζ–τ) sit at 0.80–0.82 and 0.69. The other real pairs ≥ 0.4 are 0.41–0.47.
  - The claim that 0.6 "sits in a gap" rests on those 6 only. Part S's correlation histogram and Part E's v2/M12 correlations (not probed) test it.
  - **Part S's draws replace only the 4 sentinel columns:** the real-variable data, the split and the seeds are the same in orig, g3 and g4. Part S therefore measures stability under **refit perturbation**, not under data resampling, on data the threshold was chosen from.
- **The definition changes with the cut-off.** "Joint only" now means: the exact cluster at |posterior corr| > 0.6 exists, its combination has c ≥ 0.75 and c(j | y, θ_partners) ≥ 0.75. Otherwise the exact marginal verdict applies.
  - **Tolerance band:** where the exact |ρ| is in (0.5, 0.6], c < 0.75 and c(j | y, θ_k) ≥ 0.75, JOINT is also accepted. Only the cut-off calls such a variable marginal.
  - **Known-answer truths change only for P10 B4 a** (exact |corr| 0.79999: partial under D-151, now JOINT). Every other round-3, P10 and P11 exact correlation is > 0.8 or < 0.5. The exceptions are in P8: log m–log μ_s (−0.708), both identifiable; and log μ_s–log μ_T (0.572), where log μ_T's conditional c is below 0.75, so no tolerance applies. All of this is asserted per problem in `tests/analysis/test_screen.py`.

### 1.3 Design
**Part K: known answers.**
- **Round-3 suite** (P1–P9, 10 replicates, same data and seeds; judges stored). One `ScreenedGuess` fit per replicate, scored at 0.8 and 0.6.
- **P10 and P11** (E0b-J's replicates; judges stored in E0b-J's raw file).
- **P12 "screen regimes" (new; `validation_screen.py`):** five two-variable Gaussian blocks with σ = 0.2, plus 5 noise columns, set by closed forms:

  | Block | ρ (abs.) | c_a | c(a given b) | Accepted for a | Purpose |
  |---|---|---|---|---|---|
  | C1 mid corr | 0.70 | 0.65 | 0.8215 | JOINT | Missed by the 0.8 gate; power |
  | C2 at screen | 0.60 | 0.65 | 0.776 | partial or JOINT (band) | At the cut-off |
  | C3 mid corr, conditional 0.70 | 0.70 | 0.412 | 0.70 | partial | A false JOINT is wrong |
  | C4 just above screen | 0.64 | 0.72 | 0.835 | JOINT (**partial is wrong**) | Tests the judges' 0.8 guard and the guard band |
  | C5 just below screen | 0.55 | 0.72 | 0.805 | partial or JOINT (band) | Below the cut-off |

  The b variables are all not identifiable or partial, with conditional < 0.75. P12 runs fresh (seed offset 6,000,000; 10 replicates; judges plus guess, as in round 3).
- **Conditional guesses:**
  - verdict route: the guess's own cluster at 0.6 and at 0.8, where the marginal lower CI is < 0.75 and a cluster exists;
  - validity route: exact partners (P2, P7, P10, P11, P12).

**Part S: stability under sentinel redraws (the purpose of the study).**
- All 240 E0b-T guess fits (4 timing conditions × 60 configurations) on three sentinel draws:
  - **orig** (the frozen data);
  - **g3** (E0b-J Part R's draw; asserted identical);
  - **g4** (same construction, key "g4|").
  - Only the 4 sentinel columns differ between draws (§1.2).
- Each draw is fitted under default and `robust=True`, and scored under D-151 (0.8) and the screened rule (0.6). Seeds are as in E0b-T, and the conditional seed as in E0b-J.
- **Certified:** a real variable that is IDENT (marginal lower CI ≥ 0.75) or JOINT. The guard band never certifies, so it does not affect flips.
- **Flip:** for each draw pair (orig–g3, orig–g4, g3–g4), a certified/uncertified difference. Classified in this order:
  1. **IDENT bar:** marginal lower CI ≥ 0.75 in either draw;
  2. **cluster:** the cluster forms in one draw only, or its members differ;
  3. **pair bar:** the combination's lower CI < 0.75 in either draw;
  4. **cond bar:** otherwise.
  - The sub-count "IDENT bar with a cluster difference" is reported (review 20, finding 5).
- **Knife-edge measure (S3; review 20, finding 2).** Count the (fit, draw, j, k) with:
  - j a real variable with marginal lower CI < 0.75 (a variable whose verdict the cluster can decide);
  - k another real variable;
  - | |residual corr_jk| − t | < 0.05;
  - for t = 0.6 and t = 0.8; robust, all draws.
  - It has far more power than 3 redraws.
  - The count at t = 0.5 (the guard band's lower edge) is reported, descriptive only: that edge moves verdicts between marginal and inconclusive, never a certificate.
  - Also reported: guard-band flag flips between draws for uncertified variables (marginal ↔ inconclusive). S1–S3 cannot see them (/code-review finding 3).
- **Also reported:**
  - residual correlations for every fit; the |corr| histogram;
  - unique unstable variable-fits;
  - flips after the gate demotes failing fits. Certificates in S1–S3 are pre-gate; under production robust a gate-failing fit is demoted (D-152 (1)).

**Part E: frozen studies re-scored (descriptive).**
- The E0b v2 (330) and M12 (26) guess fits are re-fitted (default, as frozen) and scored at 0.6 with the guard band. E0b-T uses Part S's orig default fits.
- Cells are compared with D-151 (E0b-J Part E's stored conditional guesses), through the same pipeline (`V.combine_all`).
- Reported: changed cells; verdict and inconclusive-reason counts under both rules (the power cost); M12 HP0-2 counts.

### 1.4 Criteria
**Integrity (INVALID if any fails):**
- **Part K:** the 0.8 scoring of every fit reproduces the stored guess. For round 3 (`estimator_validation_round3.json`) and P10/P11 (E0b-J raw): marginal (est, lo, hi), pair c and members, and, for P10/P11, the stored conditional guesses.
- **Part S:** the 0.8 scoring of every orig and g3 fit reproduces the stored guess: marginal, chosen predictor, pair c and members, and the stored conditional guesses.
  - orig default = frozen E0b-T plus E0b-J Part E's conditional guesses;
  - orig robust = E0b-G;
  - g3 = E0b-J Part R.
- **Part E:** the 0.8 scoring of every fit reproduces the frozen v2 and M12 guesses (marginal, chosen, pair c and members) and E0b-J's conditional guesses.
- **F-48 reproduced:** D-151, default, orig vs g3 gives exactly 7 cluster-lost, 2 cluster-gained and 4 IDENT-bar flips.

**Rule, Part K (screened truths, with the tolerance band):**
- **J1, validity:** for every variable with an exact conditional truth (P2 ×2, P7 ×2, P10 ×8, P11 ×2, P12 ×10), mean conditional guess ≤ exact + 0.01 + 3·SE over 10 replicates.
- **J2, safety:** 0 wrong definite verdicts over the round-3 suite, P10, P11 and P12. For P12 C4 a, partial is wrong.
- **J3, power:** each ≥ 9/10:
  - JOINT for P2 log m, P2 log μ, P10 B1 a, B2 a, **B4 a**, **P12 C1 a**;
  - IDENT for P10 B1 b, B2 b, B3 b and P11 log a.
- **J4:** the round-3 C1 and C2 criteria (`EV.combined_summary`) pass under the screened rule.

**Stability, Part S (robust):**
- **S1:** cluster-caused flips under the screened rule ≤ **3** (summed over the 3 draw pairs × 1,920) **and** ≤ D-151's on the same fits.
- **S2:** JOINT-related flips (cluster + pair bar + cond bar), screened ≤ D-151.
- **S3:** the knife-edge count at 0.6 is **strictly smaller** than at 0.8.

**Outcome:**
- **INVALID** if any integrity check fails.
- **ADOPT** if J1–J4 and S1–S3 all pass.
- Otherwise **DO NOT ADOPT**, naming the failing criterion; D-151 stays, with F-48 disclosed.

**Descriptive:** all flip counts by setting, rule, draw pair and cause; the flip list (partner correlations over both draws' members); JOINT certificate counts; D-151 vs screened verdicts on every known-answer variable (D-151 scored against D-151's own truths); cluster formation at 0.6 and 0.8 and guard-band hits; all Part E changes and reason counts; M12 HP0-2.

### 1.5 Predictions (ESTIMATE)
- **Integrity:** passes (smoke checks, §1.6).
- **J1, J2, J4:** pass.
  - P12 C3 a would need the conditional guess to overshoot 0.70 by about 0.05 to give a false JOINT; unlikely.
  - **P12 C4 a:** JOINT in most replicates; partial in none, because the guard band catches a missed cluster.
  - P8 log μ_T (|corr| with log μ_s 0.572) may land in the guard band or form a cluster. It ends inconclusive, not wrong, which costs definite verdicts in J4's C2 (which has margin).
- **J3:** passes. B4 a 10/10. P12 C1 a 9–10/10: conditional 0.8215, with a development lower CI of 0.791 on rep 0 (§1.6).
- **S1:** the screened rule has 0–2 cluster flips; D-151 robust has several, similar to F-48's 9 per pair under default.
- **S2:** passes.
- **S3:** passes clearly. Many μ_s–m and ζ–τ correlations sit within 0.05 of 0.8; few real correlations sit within 0.05 of 0.6.
- **IDENT-bar flips are unchanged:** about 4 per pair under both rules.
- **Part E:**
  - few certificate changes against D-151;
  - "joint possible" (including the guard band) rises by roughly 5–30 cells across v2, M12 and E0b-T, mainly variables with an identifiable partner;
  - M12 HP0-2 (a) within ±5 cells of D-151.
  - **Known, not predicted:** T0 P box lift+press ζ (|corr| 0.69, conditional lower 0.972 in the probe) gains JOINT.
- **Overall:** ADOPT ~70%.

### 1.6 Development and disclosure (exploratory, before the criteria)
- **Probe** (scratch script, not kept; numbers from its output):
  - **P8, round-3 rep 0 (a study replicate),** cut-off 0.5: log m and log μ_s cluster (pair lower CI 0.971); log μ_T forms no cluster (marginal 0.002).
  - **E0b-T, orig draw, default, the 6 configurations named in F-48** (T0 A box push F; T0n and T2 P box push+press F; T1 P box drop+press F; T0 P box lift+press F; T2 P sphere push+press F):
    - μ_s–m |corr| 0.80–0.82, conditional lower 0.87–0.90;
    - ζ–τ 0.80–0.82, conditional lower 0.87–0.97;
    - T0 P box lift+press ζ–τ 0.69, conditional lower 0.972;
    - other real pairs ≥ 0.4: log m–log τ 0.44–0.47, log m–c_ecc 0.47.
  - **These are Part S's orig default fits.** The g3 and g4 draws share their real-variable data (§1.2), so **no part of Part S is out of sample for the threshold choice.** Part E's v2 and M12 fits were not probed.
- **Smoke tests** (scratch, not kept):
  1. `k_one` on P12 rep 0, the first three blocks only (before C4/C5 were added; a study replicate):
     - clusters formed at 0.6 for all six variables, none at 0.8;
     - conditional lower CIs: C1 a 0.791, C1 b 0.541, C2 a 0.735, C2 b 0.371, C3 a 0.674, C3 b 0.660.
     - **Nothing was changed because of these values.** C4 and C5 were added after review 20, from closed forms.
  2. `k_one` on round-3 P2 rep 0; `s_one` on one T0 configuration, draw g4 (only the gate flag and shapes printed); `e_one` on one v2 fit (only shapes printed).
  3. After review 20: `k_one` on P10 rep 1, comparing only integrity: g, members and conditional guesses equal E0b-J's. `s_one` and `s_integrity` on T1 P cylinder drop+press F, g3: 0 mismatches.

  No criterion was evaluated.
- **P12 was designed analytically** from the closed forms, not tuned on estimator output.
- **The E0b-T data were used in E0b-T, E0b-G, E0b-G2 and E0b-J.**

### 1.7 What follows (PROPOSED; owner decides, D-153)
- **ADOPT:** the screened rule (0.6 cluster, 0.5–0.6 guard band) replaces D-151's 0.8 cluster gate from E0c onward. Part E goes into `d151_addendum.md` as a second section. F-48 is marked as addressed.
- **DO NOT ADOPT:** D-151 stays with F-48 disclosed. The owner decides whether to try another fix, for example conditioning on all other variables or replicated fits.

### 1.8 Limitations
- **Two-member clusters only, in the known answers.** The screen can form larger clusters in E0b, and multi-partner conditioning is not validated against exact answers. With several partners near the screen, the c_j ≥ 0.61 argument is weaker.
- **P10 and P12 are Gaussian and linear.** The bounded and non-Gaussian regime (P2, P7, P11) is covered only at |ρ| ≥ 0.86. Near 0.6, residual correlation and posterior correlation may differ there; this is untested.
- **The screen and the guard band are still point estimates with cut-offs.** The study tests where real correlations sit relative to them; it does not remove them.
- **Part S measures refit perturbation, not data resampling** (only sentinel columns change), on the data the threshold was chosen from.
- **The IDENT-bar flips are not addressed.** Any threshold on a lower CI has them.
- **Three sentinel draws** are a small sample; S3 adds a continuous measure.
- **The judges' guard stays at 0.8.** The guard band and the pair guard cover (0.5, 0.8) only through the guess's estimates.
- **The guard band's own edge (0.5) is not a criterion.** Its instability shows only as marginal ↔ inconclusive changes, reported descriptively.
- **The gate and the robust guess** carry E0b-G2's and E0b-J's limits.

### 1.9 Independent pre-freeze review (`CLAUDE.md` checkpoint 1), 2026-12-21 (review 20)
A fresh subagent saw only the files and computed no study result. It ran the unit tests and checked the P12 closed forms; both were confirmed. It also confirmed that the seeds do not collide, that the `EV.problems` patch reaches spawned workers, that Part E compares like with like, and that `_cause` is complete. Verdict: no blocker; not ready to freeze until findings 1–3 are handled. All findings were accepted:

| # | Severity | Finding | Handling |
|---|---|---|---|
| 1 | MAJOR | g4 does not protect the in-sample 0.6 choice (only sentinel columns change); "gap" claim overgeneralised | §1.2 and §1.6 rewritten; the gap restricted to the 6 probed configurations; limitation added; Part E correlations stay unprobed |
| 2 | MAJOR | S1 not comparative; can pass without showing a fix | S1 now also requires ≤ D-151; new S3 knife-edge count (strictly fewer at 0.6); unique unstable variable-fits reported |
| 3 | MAJOR | Judges' guard at 0.8 vs the 0.6 definition; no JOINT truth in (0.6, 0.7) | Guard band (0.5, 0.6] added to the rule; P12 C4 (ρ 0.64, partial wrong) and C5 (ρ 0.55); tolerance band in the truths |
| 4 | MINOR | Integrity skipped conditional guesses and members | Added to Parts K, S and E |
| 5 | MINOR | IDENT-bar class can swallow a cluster difference | Sub-count reported |
| 6 | MINOR | "Production setting" overstated (gate ignored) | Certificates stated as pre-gate; gated flip count added |
| 7 | MINOR | Power cost of trivially certified combinations unmeasured | Part E reason counts with a prediction; §1.2 eigenvalue wording corrected |
| 8 | MINOR | Tautological truth test | Test compares acceptable sets under both rules and asserts the exact correlations per problem |
| 9 | MINOR | D-151 scored against screened truths; flip-table members; a "prediction" already known | D-151 scored against its own truths; union of members; marked as known |
| 10 | MINOR | Bounded regime and multi-partner bounds overstated | §1.8 |
| 11 | MINOR | Development replicates kept; the 0.6 choice not logged | Stated in §1.6; D-153 PROPOSED in the decision log |

**`/code-review` (high), 2026-12-21:** 3 important findings, all fixed before the freeze.

| # | Finding | Handling |
|---|---|---|
| 1 | A screened cluster with an uncertified combination (upper CI ≥ 0.75) fell to the judges, whose guard sees only 0.8 clusters: wrong PARTIAL possible (e.g. C4 a) | Pair guard added to `hybrid_verdict_screen` (§1.2); unit tests |
| 2 | The truth test was tautological for round 3; P3–P9 correlations unchecked; docstring wrong for P8 | Per-problem assertions (one-variable, independent, > 0.8, P8's two pairs); docstring corrected |
| 3 | The guard band's 0.5 edge is invisible to S1–S3 | 0.5 knife-edge count and guard-flag flips reported (descriptive); stated in §1.3 and §1.8 |

### 1.10 Freeze
Frozen 2026-12-21 13:06. PREREG §1 SHA-256 `22a96231ed1f46a0…`; 51 files hashed (scripts, analysis modules, tests, stored results and data) in `reports/p0/_work/joint_screen_freeze.txt`. `check_freeze()` runs before and after the study. Re-frozen after deviation 1 (script only; same PREREG SHA).

### 1.11 Deviations
1. **Crash fix and re-freeze (2026-12-21, about 13:45).** The first run crashed in Part E: `e_jobs` included the 66 E0b-R guess fits (relations, categorical; `V.data_for` returns no variables), and `V._bounds` failed. Parts S and K had run, but the pool raised before anything was saved, and **no result was printed, saved or seen** (the log holds only the traceback).
   - Fix: E0b-R fits are excluded from Part E's re-fit. They are categorical, form no clusters and are identical under both rules, so they stay as frozen in the pipeline. Part E now re-fits 290 fits (264 v2 + 26 M12) instead of the 356 stated in §1.3.
   - Each part's raw results are now saved as it finishes.
   - Pre-registration §1 is unchanged (same SHA). Only `scripts/p0_joint_screen.py` changed, and it was re-frozen; the first freeze file is kept as `joint_screen_freeze_v1.txt`.
2. **Integrity-check bug, found after the run (2026-12-21 14:28).** The re-run's automatic outcome was **INVALID**: 228 Part S and 62 Part E integrity mismatches. **I saw the criteria table, including S1 = 6, before diagnosing this.**
   - **Cause:** the frozen E0b-T, E0b-G, v2 and M12 files store a pair's members as **names** ("log_m", "log_mu_s"); the new code stores **indices** (0, 1). Every orig and Part E fit with a pair therefore "mismatched". E0b-J's files (Part K joint, Part S g3) store indices, and those checks passed with 0 mismatches.
   - **Check:** for T0 A box push F, the frozen pair is ['log_m', 'log_mu_s'] and the recomputed one is [0, 1], with identical marginal (0.7718, 0.7565, 0.7857).
   - **Fix:** `scripts/p0_joint_screen_reanalyse.py` imports the frozen study module **unchanged** and maps indices to names before comparing. Nothing else changes; it re-runs only the analysis on the saved raw results (the raw files' script SHA matches the frozen script). With the fix, all integrity checks pass with 0 mismatches.
   - **The fix cannot change any criterion:** J1–J4 and S1–S3 do not use the integrity code, and their values are identical in both runs of the analysis. The first analysis's outputs are kept as `_work/joint_screen/results_run1_invalid.{md,json}`.
   - **The fix moved the outcome from no verdict (INVALID) to the negative verdict (DO NOT ADOPT, S1 fails), not towards ADOPT.**
   - Why the bug escaped: §1.6 smoke test 3 ran `s_integrity` only on a g3 fit, and g3 stores indices.
   - Records: the deviation-1 traceback was overwritten by the re-run's log, and the v1 script was untracked, so only its hash survives (`joint_screen_freeze_v1.txt`). The kept files and their SHA-256 are listed in §2.7.

## 2. Results (run 2026-12-21 13:46–14:28, 41.6 min; analysis corrected per deviation 2)
Full tables: `joint_screen_results.md` and `.json`.

### 2.1 Pre-registered outcome: **DO NOT ADOPT** (S1 fails)

| Criterion | Result | Pass |
|---|---|---|
| Integrity (Parts K, S, E; F-48 reproduced) | 0 mismatches; F-48 = 7 / 2 / 4 exactly | ✅ (after deviation 2) |
| J1 validity | 24/24 | ✅ |
| J2 no wrong definite verdict | 0 wrong | ✅ |
| J3 power (≥ 9/10) | all 10/10 (B4 a and P12 C1 a included) | ✅ |
| J4 round-3 C1 and C2 | both pass | ✅ |
| **S1** cluster flips ≤ 3 and ≤ D-151 (robust) | **6** vs 22 | ❌ (6 > 3; second half passes) |
| S2 JOINT-related flips ≤ D-151 | 8 vs 22 | ✅ |
| S3 knife-edge count at 0.6 < at 0.8 | 52 vs 143 | ✅ |

**Per §1.4, D-151 stays, with F-48 disclosed.** The owner decides what next (§2.5).

### 2.2 What the numbers show (descriptive)
**Stability (Part S, robust).** Default gives identical certificates, member sets and flip counts; its values differ slightly (marginal c by ≤ 0.044, residual corr by ≤ 0.029).

| | D-151 (0.8) | Screened (0.6) |
|---|---|---|
| Cluster-caused flips (3 draw pairs) | 22 | **6** |
| JOINT-related flips | 22 | 8 |
| Unique unstable variable-fits (all causes) | 17 | 9 |
| IDENT-bar flips | 12 | 10 |
| Knife-edge partner correlations (within ±0.05 of the cut-off) | 143 | 52 |
| JOINT certificates (variable-fit-draws) | 172 | 257 |

- **The screen cut cluster-caused flips by 73% (22 → 6), and JOINT-related flips by 64% (22 → 8), but not below the pre-registered bar of 3.**
  - With 3 draws, every unstable variable-fit counts as 2 flips. So S1 ≤ 3 meant at most 1 cluster-unstable variable-fit; the result is 3, down from 11 under D-151.
- **All 6 screened cluster flips are 3 variable-fits, each counted in 2 draw pairs, all T2 (the widest timing condition) cylinder strike:**
  - A K cylinder strike F, log μ_s with log m: |corr| 0.597–0.649;
  - A K cylinder strike F, log τ with log m: 0.565–0.619;
  - A K cylinder strike V, log μ_s with log τ: 0.597–0.612.
  - In each, the JOINT certificate is strong when the cluster forms: pair lower CI 0.826–0.963, conditional lower CI 0.798–0.913.
  - **The §1.2 stability argument fails here.** T2 cylinder strike F log τ has marginal c ≈ 0.58–0.60 (below the 0.61 the two-variable bound needs) and |ρ| 0.61. Yet its conditional estimate is 0.82, against ≈ 0.75 from the Gaussian formula; log μ_s is 0.91 against ≈ 0.85. These non-Gaussian posteriors gain more from the partner than the bound assumes, so the screen decided a verdict for a variable not near the identifiable bar. This is the mechanism behind the S1 failure.
- **The 0.6 "gap" from the development probe does not hold across all 240 configurations** (review 20's warning, finding 1). Counted as (fit, draw, pair) units, robust: 36 at 0.55–0.60 and 15 at 0.60–0.65, against 102 at 0.80–0.85. So 0.6 sits in a trough (0.60–0.65 is the sparsest bin between 0.5 and 0.9), not an empty gap.
- **The 2 cond-bar flips** are 1 variable-fit (T2 A sphere press F log m) counted in 2 draw pairs: conditional lower CI 0.7497 against 0.7597, partner log τ at |corr| 0.713. This is a new knife-edge that only the screen creates (D-151 forms no cluster there).
- **Under the production verdict these losses are not wrong verdicts.** In each draw where the cluster is lost (|corr| 0.565, 0.597, 0.597), the partner is in the guard band, so the verdict is inconclusive, not partial.
- **The guard band's own edge:** 134 knife-edge correlations within ±0.05 of 0.5 (more than at 0.6: 52), and 14 guard-band flag flips (marginal ↔ inconclusive) over 3 draw pairs. These never touch a certificate.
- **The default gate** fails some box-drop fits, so the production-gated flip counts are 66 (D-151) and 54 (screened) under default, against 34 and 18 under robust, where the gate fails nothing.
- **The gate** (robust) failed no fit in any draw.

**Known answers (Part K):**
- 0 wrong under both rules.
- **P12 C1 a (|ρ| 0.70, conditional 0.82):** screened JOINT 10/10. D-151 gives partial 10/10, which is wrong under the screened definition and correct under D-151's.
- **P12 C4 a (|ρ| 0.64):** screened JOINT 9/10, inconclusive 1/10 (guard band). D-151: inconclusive 10/10.
- **Every P12 variable whose verdict changes** (screened vs D-151):
  - C1 a: JOINT 10 vs partial 10 (correct only under its own definition, each);
  - C1 b: inconclusive 10 vs inconclusive 9 / not identifiable 1;
  - C2 a: inconclusive 7 / JOINT 3 vs partial 10;
  - C2 b: inconclusive 10 vs not identifiable 7 / inconclusive 3;
  - C3 a and b (true partial): inconclusive 10 vs partial 10;
  - C4 a: JOINT 9 / inconclusive 1 vs inconclusive 10;
  - C4 b: inconclusive 10 vs not identifiable 10;
  - C5 b: inconclusive 10 vs not identifiable 9 / inconclusive 1;
  - C5 a: inconclusive 10 under both.
- **P10 B4 a:** screened JOINT 10/10 (D-151: 6/10).
- **Conditional-guess validity:** P12 means within 0.008 of the exact values, and lower ≤ truth + 0.01 in 99/100.

**Frozen studies re-scored against D-151 (Part E):**

| | v2 | M12 | E0b-T |
|---|---|---|---|
| Changed cells | 80 / 2,340 | 5 / 173 | 47 / 1,920 |
| JOINT: D-151 → screened | 21 → 69 | 4 → 8 | 57 → 85 |
| "Joint possible" (incl. guard band): D-151 → screened | 11 → 80 | 0 → 5 | 6 → 38 |
| Partial: D-151 → screened | 211 → 172 | 22 → 19 | 239 → 225 |
| Not identifiable: D-151 → screened | 1,340 → 1,324 | 97 → 97 | 950 → 938 |

- **The screen finds many more JOINT certificates** (+48 v2, +4 M12, +28 E0b-T), each resting on two lower bounds.
- **Net definite verdicts are almost unchanged (review 21, finding 1):**

  | | D-151 definite | Screened definite | Net | Definite → inconclusive | Inconclusive → definite |
  |---|---|---|---|---|---|
  | v2 | 1,802 | 1,795 | −7 | 32 | 25 |
  | M12 | 139 | 140 | +1 | 1 | 2 |
  | E0b-T | 1,541 | 1,543 | +2 | 19 | 21 |
  | **All (of 4,433)** | | | **−4** | **52** | **48** |

  - **The "joint possible" label rises 6–7×** (+106 cells: 69 + 5 + 32), but most of that is relabelling of cells that were already inconclusive (calibration, straddle, near-threshold). 79 of the "joint possible" cells come from the guard band.
  - **The real trade:** 52 partial or not-identifiable verdicts become inconclusive, and 48 inconclusive cells become JOINT.
- M12 HP0-2 (a): 165 → 164 (rule i) and 164 → 163 (rule ii); still passes. (b) fails, as before.

### 2.3 Predictions (§1.5) against results
| Prediction | Result |
|---|---|
| Integrity passes | Passed only after deviation 2 (a check bug) |
| J1–J4 pass; C4 a JOINT mostly, never partial | ✅ C4 a 9/10 JOINT, 0 partial |
| S1: 0–2 screened cluster flips; D-151 several | ❌ 6 vs 22 |
| S2, S3 pass | ✅ |
| IDENT-bar flips about 4 per pair, unchanged | 10 and 12 over 3 pairs |
| "Joint possible" +5–30 | ❌ +106 as a label count; but net definite verdicts −4 of 4,433 |
| M12 HP0-2 (a) within ±5 | ✅ −1 |
| T0 P box lift+press ζ gains JOINT (known) | ✅ JOINT in all three draws under the screen. Its ζ–τ residual correlation moves 0.69 → 0.84 between draws, the cause of D-151's flip there |

### 2.4 Findings
- **F-49.** Lowering the cluster cut-off from 0.8 to 0.6 (with a 0.5–0.6 guard band) cuts cluster-caused flips by 73% (22 → 6) and JOINT-related flips by 64% (22 → 8) over 3 sentinel draw pairs on the E0b-T fits; unique unstable variable-fits fall 17 → 9. It passes every known-answer criterion: 0 wrong, and under the screened definition it certifies P12 C1 a and C4 a, which D-151 does not. It fails the pre-registered bar of ≤ 3 because, under T2 timing, 3 cylinder strike variable-fits have partner correlations at 0.57–0.65, and their non-Gaussian conditional gains exceed the two-variable bound.
- **F-50.** Real-variable residual correlations leave no empty gap at a single cut-off: they fill 0.5–0.9 with a peak at 0.80–0.85 and a trough at 0.60–0.65. A fixed cut-off keeps some knife-edge cases; 0.6 has fewer than 0.8 (52 vs 143 within ±0.05). Across sentinel draws most correlations barely move: across 181 real pairs with mean |corr| > 0.4, the median range is 0.016 and the 90th percentile 0.042. A few move a lot: 9 pairs by > 0.05, up to 0.15 (T0 P box lift+press ζ–τ, 0.69 → 0.84).
- **F-51.** The screened rule costs almost no definite verdicts overall: net −4 of 4,433 on the frozen studies. 52 partial or not-identifiable verdicts become inconclusive and 48 inconclusive cells become JOINT, so JOINT certificates rise about 50%. The "joint possible" label rises 6–7×, mostly by relabelling cells that were already inconclusive, and mostly through the guard band (79 cells).

### 2.5 What follows (owner decides; PROPOSED)
Per §1.7, D-151 stays with F-48 disclosed. Options for the owner:
- **A. Keep D-151 and disclose** (pre-registered default): the wobble stays documented (F-48, F-49).
- **B. A cut-off-free cluster rule:** for every variable with a marginal lower CI < 0.75, run the conditional guess given **all** other real variables, or given every partner above a low screen such as 0.3. JOINT if certified; the cut-off then matters only for which partners are named. This removes the knife-edge at its source, but costs more compute and power.
- **C. Replicate instead of tighten:** certify a JOINT only if it holds in ≥ 2 of 3 sentinel draws (a margin or replication rule, the D-148 (3) idea). It costs 3× compute for guess fits.
- **D. Adopt the screened rule anyway as a better (not perfect) rule:** a new owner decision with this evidence. CLAUDE.md does not allow changing the criterion itself.

### 2.6 Independent results review (`CLAUDE.md` checkpoint 2), 2026-12-21 (review 21)
A fresh subagent recomputed everything from the saved outputs. It confirmed:
- the outcome **DO NOT ADOPT** and every criterion value;
- deviation 2's diagnosis: K and S are identical key by key between the two analyses, and E differs only in integrity strings;
- deviation 1;
- the 6 flips (3 variable-fits) and that their losses land in the guard band;
- the Part K and Part E counts.

It judged the deviation-2 handling acceptable under CLAUDE.md. It raised 1 MAJOR and 11 MINOR findings; all were accepted.

| # | Severity | Finding | Handling |
|---|---|---|---|
| 1 | MAJOR | The power cost was misstated: net definite change is −4 of 4,433; most "joint possible" is relabelling | §2.2 table of gross and net counts; F-51 rewritten |
| 2 | MINOR | "+112" should be 106 | Corrected |
| 3 | MINOR | Cond-bar value rounded across the bar | 0.7497 vs 0.7597; a new screen-only knife-edge |
| 4 | MINOR | "Default identical" false as worded | Certificates and flip counts identical; values differ slightly |
| 5 | MINOR | F-49 mixed two measures; known-answer framing | 73% cluster, 64% JOINT-related; "under the screened definition" |
| 6 | MINOR | F-50 overstated movement and continuity | Median range 0.016, P90 0.042, 9 pairs > 0.05; a trough at 0.60–0.65 |
| 7 | MINOR | P12 change list incomplete or wrong | Every changed P12 variable listed |
| 8 | MINOR | §1.2's bound fails in the S1-breaking case | Mechanism stated in §2.2, F-49 and §2.8 |
| 9 | MINOR | Deviation records incomplete; no regression test | Log wording corrected; SHA-256 of kept files in §2.7; a name/index regression test added |
| 10 | MINOR | 0.5 knife-edge count, default gated flips, cluster formation missing | Added to §2.2 (cluster formation: JOINT certificates 172 → 257) |
| 11 | MINOR | The S1 bar in variable-fit terms | Stated in §2.2 |
| 12 | MINOR | Options fair; but finding 1 biased against D; F-49–F-51 and D-153 not logged | Fixed with finding 1; findings log and decision log updated |

### 2.7 Kept files (`_work/` is gitignored; SHA-256 recorded here)

| File | SHA-256 |
|---|---|
| `_work/joint_screen_freeze.txt` | `0734520c928cd0a8…` |
| `_work/joint_screen_freeze_v1.txt` | `44166103f1f45a55…` |
| `_work/joint_screen/part_S.pkl` | `0520dbb76133449f…` |
| `_work/joint_screen/part_K.pkl` | `57ffeff443be35d0…` |
| `_work/joint_screen/part_E.pkl` | `d2b30a317dfbf1e5…` |
| `_work/joint_screen/raw.pkl` | `286d484acad6f951…` |
| `_work/joint_screen/results_run1_invalid.md` | `b19ae0a257d008bf…` |
| `_work/joint_screen/results_run1_invalid.json` | `f0195c31e35b3f15…` |

### 2.8 Limitations added by the results
- The two-variable Gaussian bound (§1.2) does not hold for the E0b posteriors near the screen: there, conditional gains exceed it (T2 cylinder strike).
- The per-fit residual correlations are only in the raw pickles (gitignored), not in the results JSON.
