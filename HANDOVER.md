# Handover (updated 2026-12-30)

## Current state
**Main goal: beat ContextWorld with our own model, built from zero** (D-164 to D-169; no LeWM or COJA inside). Read `docs/planning/20_CONTEXTWORLD_PLAN.md`, then `brainstorms/contextworld/contextworld-v1.md`.
- Nothing has been trained. The Test splits have not been opened.
- **CW0 (laptop preparation) is done except the owner's decisions below.** Report: `reports/cw/cw0_report.md` (numbers in `cw0_results.json`). In short:
  - Copying the second history picture solves portal exit, gripper carry and **action delay** (new). No shortcut on the other six.
  - The hidden property can be read from the pictures on all nine tasks. Our recount agrees with the official scorer.
  - NRE depends on each model's own internal space, so values of different models are not directly comparable.
  - The harder friction test is built: six sets and a control, 256 pairs each. Three of them keep a weak hint in the starting layout (report §5): never use that generator for training data without fixing this.
- Our own model: `docs/planning/21_OWN_MODEL_DESIGN.md` (PROPOSED). Rules for the first training: `reports/cw/prereg_cw1_cw2.md` (**not frozen**).
- Local working files (not in git): `runs/contextworld/` has the ContextWorld code, Development data for all nine tasks, its own Python environment `cwenv/` (numpy pinned to 2.2.6, because the official speed scorer crashes with 2.6), and `cw0/` with all outputs. `cw0/hard_v4/` holds the final harder friction sets (hashes in `cw0_results.json`). The measuring scripts for report §3, §6 and §7 are only there; tidy them and move them to `scripts/` before the paper. To rebuild and check them: `runs/contextworld/cw0/build_hard.sh OUT_DIR`, or `scripts/cw0_harder_friction.py` and `scripts/cw0_harder_check.py`.

## Exact next step
1. Owner decides D-171 (model design) and D-172 (CW1 pass mark). D-170 (how NRE counts) is needed before CW3.
2. A short check that draft 4 of the pre-registration matches the last fixes (its §9), then freeze it.
3. Build the confidence set named in the pre-registration §2 (laptop, no training).
4. With a confirmed GPU and the owner's "go": CW1. The GPU machine needs numpy 2.2.6 too.

Alongside, for Paper 1 (`19_…` §10): relations with sensors, smallest sensor set, confirmatory test.

## Waiting on the owner
- GPU type and spending (working budget 360 A10 hours, with a check at about 125; not approved).
- The "go" before the first training run.
- D-116 (licence); D-136 thresholds.

---

# History (before 2026-12-27)
"Next step" notes below are out of date; use the section above.

Repo: https://github.com/harshit4558/ground-truth-lab (main).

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

## Done 2026-12-21
- **Committed and pushed** 6274458 (everything up to the E0b-T freeze). Owner **approved D-143, D-146 and D-147** (D-147 in the revised form, `brainstorms/strategy-after-e0b/strategy-after-e0b-v2.md` §4: Paper A = certified benchmark + atlas, Paper B = world model).
- **E0b-T sensor-timing check** (`reports/p0/timing_check.md`):
  - §1 pre-registered, reviewed twice (reviews 8, 9) and frozen in two stages: code + §1 at 00:51, data at 03:26.
  - Simulation: 36,000 objects × 4 conditions, 0 errors (`scripts/p0_e0b_timing_simulate.py`, data in `_work/e0b_timing/`). Analysis: `scripts/p0_e0b_timing_analyse.py` → `timing_check_results.{md,json}`.
  - §2 results, reviewed (review 10: 4 major + 9 minor, all handled). **T1: SENSITIVE.** The firm event is sphere push V c_ecc; sphere drop V τ is borderline. Mass, press τ and the joint cells are unaffected.
  - Findings F-36..F-40: churn near thresholds 2–5× higher than predicted; a guess-level sentinel blind spot in box drop fits; drop-τ moves oddly under timing; timing must be in the training noise model.
- **D-148 approved** (owner, 2026-12-21): consequences of E0b-T.

- **D-148 step 1, E0b-G, robust guessing test** (`reports/p0/guess_robustness.md`):
  - Diagnosed F-38: a few test rows far outside the training range make ridge2 extrapolate.
  - `GuessTest(robust=True)` and `guess_sentinels_ok` added to `src/gt/analysis/guess.py`. The default is bit-identical to 1fbbf4f (tested against `tests/analysis/_guess_1fbbf4f.py`).
  - Pre-registered; reviewed twice (reviews 11, 12); frozen 04:37; run (`scripts/p0_guess_robust.py`); `/code-review` (1 finding, logged as deviation §1.10); results reviewed (review 13).
  - **FAIL on G3b** (one near-miss fit worsened); everything else passes. 0 E0b-T verdict changes. F-41, F-42.
  - **The frozen E0b v2 / E0b-T `check_freeze()` now fail at HEAD**, because guess.py changed; re-run them at commit 1fbbf4f.
- **D-149 approved: option E** (investigate the residual null bias, then a new pre-registered round).
- **E0b-G2** (`reports/p0/guess_robustness_g2.md`):
  - F-42 was mostly a gate artefact. New `src/gt/analysis/sentinels.py` (sample-ideal c + gate v2, tested); development in `scripts/p0_guess_robust_g2_dev.py`.
  - Pre-registered; reviewed twice (14, 15); `/code-review` (1 finding, fixed before the freeze); frozen 05:37; run (`scripts/p0_guess_robust_g2.py`, fresh "g2|" sentinels + integrity run); results reviewed (16).
  - **DO NOT ADOPT**: integrity, K1 and K2 pass (robust 240/240 through the gate); **K3 fails** on 1 knife-edge ζ certificate (loading 0.313 → 0.298 vs the 0.3 cut-off). F-42 revised, F-43, F-44.
  - **D-150 APPROVED: option B** (fix the loading knife-edge, revalidate D-142, re-test robust).
- **D-151 approved** (conditional-guess joint rule). **E0b-J** (`reports/p0/joint_rule.md`):
  - New code: `src/gt/analysis/joint.py` and `validation_joint.py` (P10 joint regimes, P11 narrow partner, exact conditional truths), with tests in `tests/analysis/test_joint.py`. Script: `scripts/p0_joint_rule.py`.
  - Process: pre-registered; reviews 17 (1 blocker: dev data was M12, not v2, through an import side effect; E0b-G2 erratum added) and 18; `/code-review` (2 findings fixed); frozen 08:48; run (20 min); results review 19.
  - **Outcome: rule ADOPT; robust ADOPT.** 0 wrong verdicts; robust gate 240/240; 0 certificates lost.
  - Part E: 6 of 4,433 frozen cells change (g joint with m at M12; two v2 ζ cells near the bar).
  - F-45..F-48. F-48 (post hoc): the cluster gate is now the main JOINT knife-edge under sentinel redraws.
  - **D-152 APPROVED** (2026-12-21, as recommended): D-151 rule and robust + gate v2 from E0c; fix the cluster gate first in E0c; keep g excluded (nuisance); keep the ridge2 clip.

## Exact next step
- **E0c-0 (screened joint rule, D-153), `reports/p0/joint_screen.md`:** pre-registered; review 20 (3 major) and `/code-review` (3 important) fixed; frozen 13:06; deviation 1 (crash, re-frozen 13:46); run 41.6 min; deviation 2 (integrity-check bug, names vs indices; re-analysis script; outcome unchanged by it); review 21 (1 major). **Outcome: DO NOT ADOPT** (S1 6 > 3; flips 22 → 6, 0 wrong, net definite −4 of 4,433). D-151 stays. F-49..F-51. New code: `src/gt/analysis/screen.py`, `validation_screen.py`, `scripts/p0_joint_screen*.py`, `tests/analysis/test_screen.py`.

**Next:** owner decides **D-154** (A keep D-151 and disclose / B cut-off-free conditional on all others / C 2-of-3 replication / D adopt anyway). Then:
1. Run the small pre-registered drop-τ timing check (F-39), on existing data (D-148 step 2).
2. Make T1 timing the default noise model and add a label margin/replication rule (D-148 step 3).
3. Start **E0c** (ambiguity catalogue, HP0-3; spec `19_…` §3).

E0b-G, E0b-G2 and E0b-J work (code, tests, reports, F-41..F-48, D-149..D-152) was committed and pushed as 9f260fa (2026-12-21). Later work is uncommitted; ask before committing.

## Owner decisions pending
- D-116 licence (the repo has none yet). D-136 thresholds (the PROP values in `18_…` §3.3 are still awaiting owner approval).

## 2026-12-25 (E0c-1, new probes and first active-learning runs pushed in `df6b798`; the `active1` analysis is uncommitted)
- **E0c-1 done: ADOPT** (`reports/p0/full_cond.md` §2, reviews 22 and 23, F-52..F-54). D-154 = option B. D-156 = option A: a joint certificate is information only.
- **E0c-N, new probes (exploratory):** `newprobes.py`, `rollfit.py`, `p0_new_probes_*.py`; pilot 3 results in `brainstorms/unidentified-properties/_index.md`. A reference puck reveals table friction and gravity; wrist torque reveals the CoM (noise level assumed). Pilot 1's torque scores are withdrawn (F-55).
- **E0c-A, active learning (D-155, exploratory):** `active.py`, `p0_active*.py`. Beats random; ties with the best fixed order; beliefs overconfident with 480 training objects.
- **`active1` finished** (6,000 objects per shape, all actions, four torque-noise levels). Retrained active choice: calibration much better (84-93%), but it **does not beat the best fixed set** of 1-4 actions (`brainstorms/unidentified-properties/_index.md`, third run). D-157 = option A (parked). No simulation is running, so the source files may be edited; new chunks then need a new mode.
- **Cylinder rolling friction (exploratory, F-56, F-57):** a better motion model takes the same two taps from 0.28 to 0.77 (fit alone); adding a new *rock* action gives 0.85, but its extra gain is within error. Not yet in `newprobes.py`; do that before freezing the confirmatory test.
- **Next:** torque-noise sweep from `tq_sweep`; then pre-register, review and run the confirmatory test of the new probes on fresh `main` seeds (510M). Also fix the two cache weaknesses in `p0_full_cond.py` and `LabSim.probe_wrist_torque`.
- **E0c-N confirmatory test (`reports/p0/new_probes.md`): DONE, primary PASS** (2026-12-26, F-58 to F-60; reviews 24-26). It is the "before" baseline for the sensor study. **Now: E0s sensor study, approved in full (D-160, `brainstorms/sensor-study/sensor-study-v2.md`), stage 1 done (`sensor-study-v3-stage1.md`), stage 2 done (`sensor-study-v4-stage2.md`, exploratory), stage 3 done (`sensor-study-v5-stage3.md`, exploratory). Next: relations with sensors, then the smallest sensor set.** Insides: simple ones only, secondary. Frozen files may change again from now on.
- **Sensor study (D-158, owner 2026-12-26):** a full study of its own after the E0c-N confirmatory test: re-test all actions, properties and relations with richer sensors. First research pass in `brainstorms/sensor-study/sensor-study-v1.md`; plan not written yet.
- **Direction settled (D-161):** finish the current plan, then the world model. No new-direction searches unless the owner asks. Order: E0s stage 3, relations with sensors, smallest sensor set, confirmatory test, E0d relevance; simple insides last.
- **Bottle-flip preview (D-162, side demo, not Phase 0 evidence):** `demos/bottle_flip/README.md`. Next: a sturdier throw on a finer grid, a second water level, estimating the water by touch, then the video.
