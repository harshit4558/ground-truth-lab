# Handover (updated 2026-12-20)

Public repo: https://github.com/harshit4558/ground-truth-lab (main).

## Done 2026-12-16
1. Public repo created, README, private email rewritten to noreply, business docs excluded. D-117/D-121 approved.
2. **D-133 resolved → Option 1** after the owner-approved, pre-registered, time-boxed investigation (`reports/p0/d133_investigation.md`). No alternative qualified: RK4 at 1 ms reached e = 0.43 but was ~7× too slow. Restitution limitation ≈ 0–0.18 documented; provisional damping 0.6–1.0. The friction metric (μ ≥ 0.6) and rest-statistic resolution are flagged for E0a (F-14, F-15).
3. **Sensor-noise model** done: `src/gt/analysis/noise.py`, `reports/p0/noise_model.md` (three levels, PROPOSED values, fixed before E0b).
4. **E0b-0 estimator validation (S1)**, `reports/p0/estimator_validation.md`: round 1 failed; round-2 revisions R2-a..d were pre-registered and run. Strict S1 fails on calibration only (§3).

## Done 2026-12-17
- **E0b-0 closed. The owner chose option (c) with (a)'s documentation (D-139).** Both estimators are used in E0b. A cell gets a definite verdict only where both are calibrated in that cell and agree; otherwise it is inconclusive. The limitation is stated in every E0b report, and the estimator configuration is frozen as in round 2.
- Recorded in `reports/p0/estimator_validation.md` §3.2, the findings log (F-16 to F-18), the decision log (D-139; D-136 notes) and `18_…` §3.2–3.3: δ-widened CIs, the revised joint-only rule, and the per-cell rule.

## Done 2026-12-18
- **E0b proper was run and failed HP0-2 as pre-registered** (`reports/p0/identifiability_matrix.md`). The pre-registration (§1) and both scripts were hash-frozen before any estimator touched E0b data (`reports/p0/_work/e0b/design_freeze.txt`, gitignored). 7 × 6,000 samples were simulated (≈ 3 h), with no errors.
  - 11/188 cells are definite (criterion ≥ 80%). Only **pinned** is certified.
  - **The causes are instrument problems:**
    - F-20: the MDN fails SBC on uniform-prior coordinates the data barely inform; the Gaussian s_null sentinel could not see this.
    - F-21: ABC-reg is overconfident at high contraction.
    - F-22: the summaries omit the initial yaw, so the body-frame CoM is unobservable.
  - The two estimators' point estimates agree in 172/188 cells. The exploratory patterns are in §2.5 (not verdicts).
- Code: `src/gt/analysis/e0b.py`, `scripts/p0_e0b_simulate.py`, `scripts/p0_e0b_analyse.py`, `tests/analysis/test_e0b.py`. Data: `reports/p0/_work/e0b/*.npz` (≈ 170 MB, gitignored).
- Findings log F-19..F-23. D-140 proposed.

## Done 2026-12-20
- **The owner approved D-140, D-141 and D-142.**
  - D-140: proceed (a) → (b) → (c).
  - D-141: π models are a later comparison baseline only.
  - D-142: the **guessing test** (a calibration-free regression lower bound on contraction, including physics-formula guessers) is the primary evidence, and the judges support it.
- `CLAUDE.md`: an **independent-review rule** at two checkpoints, using fresh subagents.
- **E0b-0 round 3 was pre-registered (§4), reviewed three times, hash-frozen and run** (`reports/p0/estimator_validation.md` §5, reviewed at checkpoint 2 in §5.5).
  - **Hybrid rule: H1, C1-H and C2-H all PASS.** 0 wrong definite verdicts in 351; definite in 99% of non-null and 90% of null variable-replicates.
  - Strict S1 fails for both judges (21/36 each), as predicted. The D-139 rule is safe but fails its power floor (P8 log m 0/10).
  - **Pre-registered consequence:** E0b v2 uses the hybrid as its primary verdicts, with D-139 alongside.
- **New code:**
  - `src/gt/analysis/guess.py`;
  - `estimators.Bounded` (probit), the ABC `projection='quad_raw'` option;
  - P5–P9 in `validation_problems.py`;
  - tests `test_guess.py`, `test_validation_problems_r3.py`.
  - Freeze: `reports/p0/_work/e0b0_r3_freeze.txt`.
- **Limitations carried into E0b v2** (§5.4):
  - truths of 0.76–0.85 at E0b scale are untested (risk of a wrong "partial");
  - only 34 one-judge cases were tested;
  - P7 log b null power is 0/10 because of the joint guard;
  - ABC is unreliable on categorical relation targets (P9).
- Brainstorm: `brainstorms/round3-estimators/` v1–v3.

- **D-140 (b) and (c) done: E0b v2.**
  - **CoM fix:** body-frame features; `e0b.py`; `features(body_frame=True)`.
  - **Re-simulation:** E0b-A v2 (36,000 objects) and E0b-R v2 (6,000 scenes), all 0 errors. Data in `reports/p0/_work/e0b_v2/`; sim freeze `e0b_v2_sim_freeze.txt`.
  - **Pre-registration** `reports/p0/identifiability_matrix_v2.md` §1: reviewed at checkpoint 1 (review 5), frozen 18:33 (`e0b_v2_analysis_freeze.txt`).
  - **Analysis:** `scripts/p0_e0b_v2_analyse.py`; results `identifiability_matrix_v2_results.{md,json,csv}`.
  - **Results:** §2, reviewed at checkpoint 2 (§2.6: 2 blockers and 8 majors, all handled).
- **HP0-2 FAIL** (F-29):
  - (a) 75% definite against 80%. This is fragile: two fits with failed sentinels; with both passing it would be 81.9%.
  - (b) μ_r, μ_T, g and attached not shown identifiable.
  - 0 wrong definite verdicts on sentinels.
- **Shown identifiable at expected noise:** mass, τ, pinned, μ_s (box and cylinder, with pairs), sphere eccentricity.
- **Shown partly learnable:** CoM from lift (0.50–0.65), via the F-22 fix.
- **Findings** F-29..F-32; deviation D-v2-1 (hash scope, immaterial).

- **D-144 done: the single M = 12,000 re-run** (`identifiability_matrix_v2.md` §3 pre-registered, reviewed (review 6) and frozen; §4 results, reviewed (review 7)).
  - Scripts: `p0_e0b_v2_extend.py` (data in `_work/e0b_v2_m12/`), `p0_e0b_v2_m12.py`.
  - **HP0-2 (a) PASS under both rules** (87.2% / 86.2%); **(b) FAIL** on μ_r, μ_T and g; **overall FAIL** (final). Attached is now identifiable.
  - Findings F-33 to F-35: a first-run ✗ was likely wrong (O-6), so ✗ means "not shown"; ABC sentinel pass rate dropped at the larger scale.
- D-145 parked (realistic multi-part and mesh objects after Phase 0).

## Exact next step
**Owner decides D-146:**
1. whether μ_T and g stay nuisance variables or are re-measured with wider priors;
2. accept reading ✗ as "not shown";
3. go on to **E0c** (ambiguity catalogue, HP0-3; spec `19_…` §3).

D-143 (orientation) is still open.

**Nothing since d903eca is committed. Ask the owner before committing or pushing.**

## Owner decisions pending
- **D-143** orientation assumption; **D-146** after-E0b-v2 choices.
- D-116 licence (the repo has none yet). D-136 thresholds (the PROP values in `18_…` §3.3 are still awaiting owner approval).
