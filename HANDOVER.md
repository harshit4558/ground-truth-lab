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

## Exact next step
**D-140 (b): CoM summary fix** (record the initial yaw relative to the action in the E0b summaries, F-22), then re-simulate E0b-A (≈ 3 h).

Then **(c): E0b v2 pre-registration**, with:
- the hybrid rule;
- L = 199;
- a uniform s_null sentinel;
- an E0b-scale known-answer sentinel with c ≈ 0.8 (or a stated handling of "partial" verdicts with guess lower CI ≥ 0.6);
- a check that priors are independent;
- no ABC reliance for categorical relation targets;
- formula guessers on unmixed physical features (theory table, `18_…` §2);
- a decision on the joint-guard loading check, which needs a pre-registered check or an owner-approved deviation.

Review it at checkpoint 1 before freezing.

**Nothing since 31f4d98 is committed. Ask the owner before committing or pushing.**

## Owner decisions pending
- D-116 licence (the repo has none yet). D-136 thresholds (the PROP values in `18_…` §3.3 are still awaiting owner approval).
