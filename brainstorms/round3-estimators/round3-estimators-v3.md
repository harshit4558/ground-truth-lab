# Round-3 estimator fixes (E0b-0 round 3)

## Quick Context

E0b failed HP0-2 because the instrument failed, not the physics (F-19 to F-22). The MDN cannot represent uniform priors on weakly informed coordinates (F-20). ABC-reg is overconfident on strongly identified coordinates in E0b's dimensions (F-21). The sentinels missed F-20. D-140 (approved 2026-12-20) authorises one pre-registered round 3.

**Status:** Ready to execute. Round-3 design pre-registered (estimator_validation.md §4); pre-freeze review running.

**Success Criteria:** a round-3 design that is concrete enough to pre-register:
- fixes chosen;
- known-answer problems with exact answers;
- sentinels that would have caught F-20 and F-21;
- a pre-mortem done.

---

## Session Log

| Version | Date | Duration | Energy | Mode | Methods Used | Summary |
|---|---|---|---|---|---|---|
| v1 | 2026-12-20 | ~30m | Deep | Connected | First Principles, Pre-mortem, Assumption Surfacing | Root-cause hypotheses, fix candidates, new problems and sentinels; dev-test plan |
| v2 | 2026-12-20 | ~2h | Deep | Connected | Dev experiments (3 batches) | Fixes chosen from dev evidence; two more hypotheses eliminated; pre-registration written |
| v3 | 2026-12-20 | ~40m | Deep | Connected | Literature scan, First Principles, dev check | Owner asked for alternative strategies. Regression lower bound (guessing test) found to be calibration-free and tighter on the hard case |

---

## Open Questions

1. Is ABC-reg's overconfidence driven by heteroscedasticity, by an unreliable adjustment in wide neighbourhoods, or by irrelevant summary dimensions? This decides the fix: heteroscedastic adjustment, projection, or both.
2. Does a learned projection for ABC (semi-automatic ABC) keep the two estimators independent enough for D-136's "two independent estimators"?
3. Should round 3 also include full-covariance MDN components (option (b) in reserve, D-139)? Or does the probit transform already fix the round-2 P2 misses, since P2 has uniform priors?
4. Is the D-139 "both calibrated" rule itself too strict when the estimators fail in complementary regimes? (Owner question; not part of round 3.)

**Overnight Question:** if round 3 passes every known-answer problem, what kind of E0b posterior could *still* fool both estimators, and would any sentinel catch it?

---

## Current Thinking

### Key Insights
- **The failures are regime-specific and complementary.** MDN fails at low c on bounded coordinates. ABC fails at high c in high dimension. E0b-0 tested neither regime: the only uninformed coordinate had a Gaussian prior, and dimensions were at most 3 θ / 9 y. **The validation suite has to cover the regimes the real study visits.** That is the main lesson, more than any single fix.
- **Facts checked (VERIFIED, 2026-12-20).** ABC chose k = 200, the largest option, in all 270 E0b fits. Its high-c miscalibration (9% calibrated) therefore isn't the small-n_eff overfitting I first hypothesised; that hypothesis is eliminated.
- **SBC is invariant under monotone per-coordinate maps.** A fit in probit space is calibrated if and only if the back-mapped posterior is calibrated. That makes the probit transform a safe change for the MDN. Contraction must still be computed in original units, from back-mapped samples.
- **The sentinels were matched to the estimators' strengths,** a Gaussian null and a linear-Gaussian positive. Sentinels must instead match the *real variables' regimes*: a uniform prior, nonlinear and heteroscedastic signal, and high c.

### Core Tensions
- **Fixing ABC by giving it a learned projection** (regression to E[θ|y]) reduces dimension and is standard (semi-automatic ABC, Fearnhead & Prangle 2012). But it moves ABC closer to the MDN, which weakens the independence argument. A linear or quadratic ridge projection keeps it classical, at some cost in power.
- **More validation problems mean more ways to fail strict S1.** There is one allowed round, so fixes must be developed on *separate dev problems and seeds*, then validated once.
- **Speed:** 5 MDN seeds (an ensemble) would cost 5× compute. The E0b analysis took only 5.4 min, so this is affordable.

### Where We're Headed
Round 3 = probit-space MDN, plus ABC-reg with (projection and/or heteroscedastic adjustment, decided on dev problems), plus new known-answer problems P5–P7, plus regime-matched sentinels. The order is: develop on dev problems → pre-register → independent review → freeze → run once.

---

## Ideas Inventory

### Raw
- MDN post-hoc variance temperature fitted on the validation split. It is global, so it probably can't fix shape errors.
- An ABC per-coordinate (marginal) run for the verdicts, plus a joint run for correlations.

### Developing
- **M1. Probit-space MDN** for bounded priors; Gaussian priors left untouched; contraction, correlation and MI from back-mapped samples (MI with a Jacobian term). Exploratory E0b check: 29/30 real coordinates calibrated.
- **M2. Full-covariance MDN components** (Cholesky, manual gradients, gradient-checked). Targets the round-2 P1 θ1 misses (Gaussian prior, strong, 8/10). Cost: implementation plus a test.
- **A1. Semi-automatic ABC.** Ridge regression (linear + squares) from y to probit-θ on a training subset. The projection θ̂ (12-D) replaces 28–33-D y for the kNN and the adjustment.
- **A2. Heteroscedastic adjustment** (Blum & François 2010, *Statistics and Computing* 20:63–73). Regress log squared residuals on y locally, then rescale the residuals to y_obs.
- **A3. ABC in probit space**, so adjusted samples can't leave the prior support. That is cheap.
- **New known-answer problems** (exact answers by 1-D quadrature, embedded in about 28-D y through a random rotation plus pure-noise dimensions; 12 θ):
  - **P5 bounded mix:** uniform θ, with one strong (c ≈ 0.95), one partial, three uninformed, and one nonlinear monotone signal.
  - **P6 heteroscedastic strong:** y = θ + N(0, σ(θ)), c ≈ 0.95 (the log m / force type).
  - **P7 asymmetric product:** log a + log b with prior widths 3.4 vs 0.4 (the μ_s·μ_T and m·g type, F-17 / F-23). The truth gives near-zero marginal c for the narrow partner; the test is that the joint rule and verdict behave as the exact answer says.
- **New sentinels:**
  - **s_null_u** ~ U(−1, 1), unobserved (catches F-20);
  - **s_pos_h**, uniform with a heteroscedastic nonlinear observation, exact c ≈ 0.96 (catches F-21).
  - Keep the existing s_pos and s_null.

### Refined
- The dev/validation separation: dev problems use different seeds *and* different constants from P5–P7.

### Ready
- **R3-a** probit coordinates for both estimators (MDN dev: uninformed 0/5 → 4–5/5).
- **R3-b** ABC projection in θ units (dev: most coordinates 4–5/5; mass 3/5).
- **R3-c** the cluster joint rule in validation, the same rule E0b uses.
- P5–P7 with exact truths, all clear of thresholds; tests in place.

### Parked
- Change the D-139 combination rule, e.g. "definite if at least one estimator is calibrated and the other does not contradict it". This is an owner decision, separate from round 3; raise it after round 3 results.
- Neural ratio estimation as a replacement second estimator: too much new code for one round.

### Eliminated
- **A2 heteroscedastic adjustment:** it inflated uninformed contraction to 0.34–0.42 (false identifiability). Code removed.
- **ABC projection, standardised:** noise projections dominate distances; mass 0/5.
- **MDN ensemble of 5, and lr 1e-3:** no better on mass; the ensemble was worse on the nonlinear coordinate.
- **MDN undertraining as the cause of the mass miss:** weight decay changed nothing (best epoch 20–26). The actual cause is near-bound stretching under probit for heavy objects (too wide, biased low).
- **Small-k overfitting as the cause of F-21.** k = 200 was chosen in every fit (VERIFIED).
- **The pre-registered M = 12,000 re-run.** Systematic miscalibration does not shrink with M.

---

---

## v3: alternative strategies (owner request, 2026-12-20)

### The key identity (VERIFIED, standard result)
- **Law of total variance:** Var(θ) = E[Var(θ|y)] + Var(E[θ|y]).
- **So contraction c = Var(E[θ|y]) / Var(θ).** That is the share of θ's variation explained by the best possible predictor, the posterior mean.
- **The posterior mean minimises squared error, so for any predictor f, E[(θ − f(y))²] ≥ E[Var(θ|y)].**
- **Therefore c_lb = 1 − MSE_heldout(f) / Var_prior is a lower bound on c,** in expectation, with sampling error handled by a bootstrap CI. It needs **no calibration**.

### Strategies considered
| Strategy | What it gives | Verdict |
|---|---|---|
| A. Current: two calibrated posterior estimators plus the per-cell agreement rule (D-139) | full posteriors, correlations | keep as a component; it fails exactly where calibration is hard |
| **B. Guessing test (regression lower bound)**, ridge-quadratic and/or a numpy MLP, held-out MSE | a calibration-free *lower bound* on c, and on combinations via a multi-output fit | **adopt** for "identifiable", the lower side of "partial", and joint-only |
| C. Upper bounds for "not identifiable": van Trees / Bayesian Cramér–Rao from finite-difference Fisher information | a true upper bound on c in principle | parked: needs a noise likelihood for the summaries, and van Trees needs priors that vanish at the bounds (uniform priors do not). Research item |
| D. More conservative estimators: ensembles (Hermans et al. 2022), balanced NRE (Delaunoy et al. 2022) | wider, safer posteriors | partly tried (ensemble: no help). BNRE is new code. Conservative helps "identifiable" claims but hurts "not identifiable" claims, which B already covers better |
| E. Stronger calibration test: TARP (Lemos et al. 2023), joint coverage | catches wrong correlations that marginal SBC misses | **consider adding as a diagnostic** (relevant to joint-only) |
| F. Profile likelihood (systems-biology standard) | practical identifiability | rejected: needs a tractable likelihood; our simulator is stochastic |

### Dev evidence for B (dev problem e0b_like, 3 reps, dev seeds)
- **Mass:** ridge-quadratic c_lb = 0.955–0.958, vs MDN-probit c = 0.913–0.920. The judge *under*estimates, so the guesser is closer to the truth.
- **Uninformed coordinates:** c_lb ≈ 0 ± 0.06, unbiased. MDN-probit is biased +0.04 to +0.06.
- **Product μ:** 0.59–0.62, vs MDN 0.58–0.61, consistent.

### Proposed hybrid rule (needs owner approval; D-142)
- **Identifiable:** the guessing-test lower CI ≥ 0.75. Calibration is not needed, because it is a lower bound.
- **Not identifiable:** the calibrated judge(s) give an upper CI ≤ 0.25, **and** the guessing test agrees (upper CI ≤ 0.25).
- **Partial:** the guessing-test lower CI > 0.25, and the calibrated judge's upper CI < 0.75.
- **Joint only:** the guessing test on the best combination of the cluster gives a lower CI ≥ 0.75, while the marginal is < 0.75.
- **Validation (round 3):** on every known-answer problem, the guessing test must never exceed the true c beyond sampling error (a validity check), and its tightness is reported.

**Open:** which predictor (ridge-quadratic is simple and was best in dev; an MLP is more flexible). Use the max over a pre-registered set? Taking the max of several lower bounds is still a lower bound, but the CI must then account for the selection.

## Pre-mortem: round 3 failed. Why?
1. **The fixes were tuned on the validation problems**, which overfits the validation. *Mitigation:* separate dev problems.
2. **The probit transform breaks contraction**, because the sample-variance estimate is noisy with 99 draws. *Mitigation:* use 199 draws and check the bias on P1/P5.
3. **The ABC projection is poor for weak coordinates**, which pushes c below the truth (V4 bias). *Mitigation:* V4 is on every coordinate; include partial and weak ones in P5.
4. **Strict S1 fails on chance misses** across many more cells. Expected per-cell miss rate: SBC ≈ 1%, and V2 needs 8/10. *Mitigation:* report the binomial expectation in advance, alongside the strict outcome.
5. **The ABC and MDN projection share an error source** and agree wrongly. *Mitigation:* the known answers test correctness, not just agreement.

## Next Steps
1. ~~Dev experiments~~ done; ~~pre-registration~~ done.
2. Independent pre-freeze review (running), then fix its points.
3. Freeze, run once, report, then the post-results review.
4. Then the CoM summary fix and E0b v2 (D-140 (b), (c)).

**Open:** MDN-r3 on near-bound strong coordinates (predicted to fail P6). If it fails, the candidates for a *future* owner-approved round are a bounded mixture family (e.g. a Beta or logistic-normal mixture) instead of probit + Gaussian.
