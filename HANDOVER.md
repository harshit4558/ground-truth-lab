# Handover (updated 2026-12-17)

Public repo: https://github.com/harshit4558/ground-truth-lab (main).

## Done 2026-12-16
1. Public repo created, README, private email rewritten to noreply, business docs excluded. D-117/D-121 approved.
2. **D-133 resolved → Option 1** after the owner-approved, pre-registered, time-boxed investigation (`reports/p0/d133_investigation.md`). No alternative qualified: RK4 at 1 ms reached e = 0.43 but was ~7× too slow. Restitution limitation ≈ 0–0.18 documented; provisional damping 0.6–1.0. The friction metric (μ ≥ 0.6) and rest-statistic resolution are flagged for E0a (F-14, F-15).
3. **Sensor-noise model** done: `src/gt/analysis/noise.py`, `reports/p0/noise_model.md` (three levels, PROPOSED values, fixed before E0b).
4. **E0b-0 estimator validation (S1)**, `reports/p0/estimator_validation.md`: round 1 failed; round-2 revisions R2-a..d were pre-registered and run. Strict S1 fails on calibration only (§3).

## Done 2026-12-17
- **E0b-0 closed. The owner chose option (c) with (a)'s documentation (D-139).** Both estimators are used in E0b. A cell gets a definite verdict only where both are calibrated in that cell and agree; otherwise it is inconclusive. The limitation is stated in every E0b report, and the estimator configuration is frozen as in round 2.
- Recorded in `reports/p0/estimator_validation.md` §3.2, the findings log (F-16 to F-18), the decision log (D-139; D-136 notes) and `18_…` §3.2–3.3: δ-widened CIs, the revised joint-only rule, and the per-cell rule.

## Exact next step
Owner to choose the next study. None of these are blocked:
1. **E0b proper** (identifiability matrix on the lab). Its pre-registration must come first, using the frozen estimators and the `18_…` §3.3 rule.
2. **E0a fidelity study**, with a fixed friction instrument (F-14) and CIs on the rest statistics (F-15).
3. **R-CF counterfactual replay** with adaptive K (S2); the remaining shapes; the lab video.

## Owner decisions pending
- D-116 licence (the repo has none yet). D-136 thresholds (the PROP values in `18_…` §3.3 are still awaiting owner approval).
