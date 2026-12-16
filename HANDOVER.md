# Handover (updated 2026-12-16, end of session)

Public repo: https://github.com/harshit4558/ground-truth-lab (main).

## Done this session
1. Public repo created, README, private email rewritten to noreply, business docs excluded. D-117/D-121 approved.
2. **D-133 resolved → Option 1** after the owner-approved, pre-registered, time-boxed investigation (`reports/p0/d133_investigation.md`). No alternative qualified (RK4 @ 1 ms reached e = 0.43 but ~7× too slow). Restitution limitation ≈ 0–0.18 documented; provisional damping 0.6–1.0. Friction metric (μ ≥ 0.6) and rest-statistic resolution flagged for E0a (F-14, F-15).
3. **Sensor-noise model** done: `src/gt/analysis/noise.py`, `reports/p0/noise_model.md` (three levels, PROPOSED values, fixed before E0b), tests pass.
4. **E0b-0 estimator validation (S1)** in progress: `reports/p0/estimator_validation.md`.
   - Pre-registration §1 written before running. Joint-only rule revised before running (a perfect m·μ ambiguity gives marginal contraction 0.50, not ≤ 0.25).
   - **Round 1: both estimators FAILED.** Diagnosis in §2.1: (1) my coverage test was biased (99-draw percentile interval covers ~0.87); (2) bootstrap CIs ignore estimator bias → overconfident verdicts (key finding); (3) ABC-reg regression adjustment too narrow; (4) ABC-reg k = 200 over-smooths categorical.
   - Round-2 revisions R2-a..d logged in §2.2 **before** re-running, and implemented.
   - Round 2 was started (`scripts/p0_e0b0_estimator_validation.py round2 6`, about 6 min). It may or may not have finished before the laptop died.

## Exact next step
1. Check whether `reports/p0/estimator_validation_round2.md` exists. If not, re-run: `.venv/bin/python scripts/p0_e0b0_estimator_validation.py round2 6` (from repo root, about 6 min).
2. Paste the round-2 table into `reports/p0/estimator_validation.md` as "## 3. Round 2 results" with an honest conclusion. Per pre-registration: **no further revision rounds**. An estimator that still fails S1 is not used for E0b verdicts. If both fail, report it and ask the owner how to proceed (don't invent round 3).
3. Add findings to `reports/p0/findings_log.md` (F-16: CI method in doc 18 §3.2 would give overconfident verdicts, now bias-margin widened; F-17: joint-only rule fix). Update doc 18 §3.3 / D-136 notes accordingly.
4. Run the full tests and ruff, commit, push.
5. Then continue Phase 0 in owner priority: E0a fidelity study (with fixed friction instrument and rest CIs), then E0b identifiability, E0c ambiguity, R-CF counterfactual replay with adaptive K (S2), remaining shapes, lab video.

## Owner decisions pending
- D-116 licence (repo currently has none). D-136 thresholds (after E0b-0).
