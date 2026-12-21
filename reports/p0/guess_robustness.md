# E0b-G: a robust guessing test (D-148 item 4, F-38)

> **Scope (S4).** This study measures whether hidden properties are identifiable **in principle**, in the simulator, from the stated summaries and noise model. It is not evidence that any learned model will learn them.

**Status:** pre-registered 2026-12-21 before the formal run; results in §2, revised after the independent results review (§2.6). Revised after two independent pre-freeze reviews (§1.8). **Frozen 2026-12-21 04:37 (§1.9).**

## 1. Pre-registration

### 1.1 Why this study
E0b-T found that the guessing test fails its own known-answer sentinels in box-drop fits (F-38; `timing_check.md` §2.1). In 17 of 240 E0b-T guess fits (all box-drop fits), the guess gets s_pos (truth 0.917) or s_null (truth 0) badly wrong, e.g. s_pos 0.24 and s_null −2.56. The fit-level gate checks only the judges, so it cannot see this.

**Diagnosis (done before this pre-registration, on existing E0b-T data; disclosed):**
- **Cause:** a handful of test rows whose drop features lie far outside the training range. Box-drop features are extremely heavy-tailed (kurtosis up to ~2,500; standardised values up to 80 in test vs 67 in training).
- **Where it bites:** the quadratic ridge predictor (`ridge2`) extrapolates wildly on those rows. Example: in T1 box drop F, 3 of 2,000 test rows take the s_pos guess from 0.918 to 0.689.
- **Variables affected:** mainly the unbounded Gaussian sentinels. Real variables have bounded priors, and every guess is clipped to the prior support, which caps the damage.
- **Fit inspected:** in T1 box drop F and T2 P box drop+press F, the candidate fix (below) gave s_pos 0.898 / 0.897 and s_null 0.005 / −0.067, with real variables changed by ≤ 0.004.
- **Default reproduces the frozen results:** the guess with `robust=False` matches the frozen E0b-T JSON exactly in both fits.

**Also seen before the criteria were set (disclosed, review 11 finding 10):**
- **Only one fix was tried:** input clamping + output clipping together, on the two fits above, with ridge2 fitted on the full training set rather than the 90% split. Input clamp alone, output clip alone, quantile winsorising and dropping ridge2 were **not** tried.
- **The default gate's distribution on all 240 E0b-T fits:** 223/240 pass, and all 17 failures are box-drop fits. The ±0.10 band was chosen after seeing this. Healthy fits sit close to it:
  - box lift F s_null = −0.093 to −0.095 in all four conditions;
  - across non-drop fits, s_null SD 0.031 (min −0.095), s_unull SD 0.017 (max +0.052).

  These are the reviewer's figures. The earlier statement "2–5× the null SD" was wrong; the margin is about 3 SD.
- **Passing fits within 0.007 of the band** (review 12): T1 P box strike+drop F (0.0043, a box-drop fit, where the clamp acts most), T2 box lift F (0.0055), and T0/T0n/T1 box lift F (0.006–0.007).
- **The two inspected fits are part of Part E.** G3 and G4 are also reported without them.

No other result of the fix has been seen.

### 1.2 The change (code; frozen with this pre-registration)
`src/gt/analysis/guess.py`:
- **`GuessTest(..., robust=True)`** applies to `ridge2` and `mlp`:
  - standardised inputs are clamped per column to the range seen in the predictor's training rows;
  - continuous predictions are clipped to the training targets' per-coordinate range.

  Both are fixed functions of the predictor's own training rows (the 90% split; the 10% selection rows and the test rows are only clamped, never used to set bounds). The guess is still "some predictor f(y)", so the lower-bound property (D-142) is unchanged. Formula guessers are unchanged; they are already clipped to the prior support.
- **`robust=False` (the default) keeps the frozen behaviour bit for bit.** This is tested against a verbatim copy of `guess.py` at commit 1fbbf4f (`tests/analysis/_guess_1fbbf4f.py`), for both predictors and for the formula, cluster and categorical paths. Part E also re-runs every E0b-T guess fit with `robust=False` and requires an exact match with the frozen results.
- **Consequence for frozen studies:** `guess.py`'s hash changed, so the E0b v2 and E0b-T `check_freeze()` calls now fail at HEAD. Those studies are reproducible at commit 1fbbf4f (§1.10).
- **`guess_sentinels_ok(g_est, truth)`**, a guess-level sentinel gate:
  - observed sentinels (s_pos 0.917, s_mid 0.803): guess point estimate within ±0.05 of the truth;
  - unobserved sentinels (s_null, s_unull; truth 0): guess within ±0.10 of 0.

  The ±0.05 matches the judges' s_pos tolerance in the E0b v2 gate. The ±0.10 band is about 3 SD of the healthy-fit null guesses, and it was chosen after seeing them (§1.1). It is not part of any verdict here; it is proposed as an extra fit gate for E0c onward (§1.6).
- **Tests:** `tests/analysis/test_guess_robust.py`:
  - out-of-range rows;
  - the default unchanged;
  - identical in range;
  - the lower bound on known answers;
  - the gate.

### 1.3 Design
- **Part V (validity):** the round-3 known-answer suite, unchanged. Same problems, seeds (offset 2,000,000), R = 10, M = 5,000 + 1,000. The only change is the guess, now `robust=True`. The judges (MDN, ABC-reg) are re-run with the same seeds and are unaffected by the change.
- **Part H (heavy tails, known answer; review 11 finding 5):**
  - θ ~ N(0, 1), seen through y₁ = θ + 0.5·ε with ε ~ t₂ (heavy-tailed and informative), plus a null θ₀ ~ N(0, 1) and two standard-Cauchy nuisance columns;
  - exact c(θ) = **0.5712** (1-D quadrature, `ht_truth`: 6,001-point grid on [−9, 9]; two independent sets of 400,000 Monte Carlo draws of y₁ give 0.5706 and 0.5719, so the Monte Carlo error is about ±0.001, well inside H1's 0.01 margin);
  - R = 10 replicates, M = 5,000 + 1,000, seeds 4,000,000 + rep;
  - the guess runs both robust and default; the default is reported, not scored.
- **Part E (repair and no harm):** every E0b-T GUESS fit (4 conditions × 60 configurations = 240), same data, seeds and splits, re-scored with `robust=True`. Compared with the frozen default results in `timing_check_results.json` (hashed in the freeze, together with the E0b-T data). Clamp activity is logged per fit. This is approximate: it counts test rows with any summary outside the full training range, while the predictors clamp to their 90% split; selection rows and output clipping are not counted.
- **E0b-T verdicts that would change** are computed descriptively through the real pipeline (`combine_all`, including the fit-level sentinel demotion), using the frozen judges and either the default or the robust guess. The default reconstruction must equal the frozen E0b-T cells exactly. A pre-freeze check rebuilt all 1,920 frozen cells from the frozen records with 0 mismatches.
- Fits the proposed guess-sentinel gate would demote under robust are listed.
- **Raw results are saved** to `_work/guess_robust/raw.pkl` before analysis (`--analyse-only` re-analyses them).
- **Part V integrity:** the judges must reproduce the round-3 results exactly; the guess's change against round 3 is reported.
- Script: `scripts/p0_guess_robust.py` (imports the frozen round-3 and E0b-T scripts and swaps in the robust guess). Outputs: `guess_robustness_results.{md,json}`.

### 1.4 Criteria
- **G1, validity:**
  - (a) as round-3 H1: every one of the 37 known-answer cells has mean guess over 10 replicates ≤ true c + 0.01 + 3·SE. On a failure, the round-3 response applies: 30 fresh replicates (seed offset 3,000,000) for that cell, which must pass the same test;
  - (b) the same test on Part H's θ and θ₀ (robust guess).

  G1 passes only if (a) and (b) pass.
- **G2, hybrid (as round-3 C1-H and C2-H):** 0 wrong definite hybrid verdicts; C2 (a) ≥ 60% definite on non-null non-stress cells, (b) ≥ 60% on nulls, (c) every non-null non-stress cell definite in ≥ 5/10.
- **G3, repair** (rewritten after reviews 11 and 12, because fits come in groups of four conditions and healthy fits sit 0.004–0.007 from the band):
  - (a) at least **15 of the 17** fits that fail the gate under the default pass under robust;
  - (b) **no** fit is "broken". A fit is broken if it passes under the default, fails under robust, **and** its worst sentinel error (max over the four sentinels of |guess − truth|) grew by more than 0.02. Fits newly outside the band within that tolerance are listed.
- **G4, no harm:** over all real (non-sentinel) variable-fits in the 240 fits:
  - robust guess point estimate ≥ default − 0.02 in **≥ 98%**;
  - **no certificate lost.** A guess-side certificate is what the hybrid rule would certify from the guess alone:
    - IDENT: marginal lower CI ≥ 0.75;
    - JOINT: the cluster pair's lower CI ≥ 0.75, with loadings ≥ 0.3 on the variable and on at least one other member (review 12 finding 6).

    A certificate is lost only if the default certifies by either route, the robust guess certifies by neither, **and** the robust's best lower CI over both routes is below the default's certifying lower CI by more than 0.01 (review 11 finding 2: 5 default certificates sit within 0.002 of 0.75).

  Every flip across 0.75, either way, and every gain is reported, not scored.
- **Also reported without the two fits inspected before the freeze** (§1.1), descriptively: G3a (then 13 of 15), G3b and G4.
- **Outcome:**
  - **INVALID** if any integrity check fails: the `robust=False` re-run does not reproduce the frozen E0b-T guess results exactly; the Part V judges do not reproduce round 3 exactly; or the default pipeline reconstruction does not reproduce the frozen E0b-T cells. Then no criterion is read. The cause (e.g. platform nondeterminism) is investigated and reported, and the owner decides (review 12 findings 2 and 13).
  - **PASS** if G1a, G1b, G2, G3a, G3b and G4 all pass;
  - **FAIL** otherwise, with the failing criterion named.

### 1.5 Predictions (ESTIMATE)
- **G1 and G2 pass.** The round-3 problems have light-tailed features, so the clamp rarely acts and results should be near-identical to round 3, where H1 passed in 37/37 and the hybrid had 0 wrong definite verdicts.
- **G1b passes** (the bound holds by construction); the robust guess is closer to c than the default on θ₀.
- **G3 passes:** 17/17 repaired, none broken. s_pos in fits like T2 P box drop+press may sit near the edge (0.897 vs 0.917 ± 0.05).
- **G4 passes.** Real variables change little (≤ 0.01) except in box-drop fits, where some rise, e.g. drop τ. The drop-τ anomaly (F-39) is **not** expected to be explained by this fix: the T1 box drop F τ guess is 0.312 both ways.

### 1.6 What follows (PROPOSED; owner decides; D-148 already approved the direction)
- **PASS:** from E0c onward, the guess runs with `robust=True` and fits must also pass `guess_sentinels_ok`. E0b v2 and E0b-T are **not** re-scored as primary results; they stay as frozen. Part E is reported as a sensitivity analysis. Any E0b-T verdict that would change is listed in the next study's pre-registration.
- **FAIL:** the change is not adopted; the owner decides.

### 1.7 Limitations
- Clamping protects against out-of-range inputs, not against in-range heavy tails or bad predictor selection.
- The round-3 suite is light-tailed, so G1a and G2 are mainly regression checks; Part H is a single heavy-tailed problem.
- In Part E, the truth is known only for the sentinels, which have their own columns. **A G3 pass shows that heavy-tailed nuisance columns no longer wreck other coordinates. It does not show that real variables reading heavy-tailed features (e.g. drop τ, F-39) are estimated well** (review 11 finding 12).
- `guess_sentinels_ok` tolerances were set after seeing the default distribution (§1.1); they are not validated separately.
- **G1b can hardly fail.** Clamping can only lose information, so the upper-bound check fails only through a bug. Part H does not score whether robust *helps* on heavy tails; the gap to the truth, robust against default, is reported descriptively (review 12 finding 10).

### 1.8 Independent pre-freeze review (`CLAUDE.md` checkpoint 1), 2026-12-21 (review 11)
A fresh subagent saw only the files. It confirmed:
- no leakage of test information;
- the lower bound holds by construction;
- `robust=False` is identical by reading;
- the monkeypatch reaches spawned workers;
- the recheck seeds and the Part E seeds and splits are correct.

It raised 5 MAJOR and 7 MINOR findings, no BLOCKER. All were accepted:

| # | Severity | Finding | Handling |
|---|---|---|---|
| 1 | MAJOR | G3's band and 238/240 were tuned on the same data; a healthy fit sits 0.006 from the band and counts 4× | G3 split into (a) ≥ 15/17 repaired and (b) none broken; true SDs and the near-miss disclosed (§1.1, §1.4) |
| 2 | MAJOR | G4 certificate rule fails on Δ ≈ −0.001 | Lost only if the lower CI also falls > 0.01; all flips reported (§1.4) |
| 3 | MAJOR | G4 ignores the 57 joint (pair) certificates | Pairs kept and scored by the same rule (`rescore_one`, `part_e`) |
| 4 | MAJOR | "Default bit for bit" tested only against a hand formula; frozen-study freezes now fail | Test against a verbatim copy of guess.py at 1fbbf4f (both predictors, formula, cluster, categorical); Part E re-runs the default and requires an exact match; deviation logged (§1.10) |
| 5 | MAJOR | No heavy-tailed known-answer test; clamp activity not logged | Part H added (G1b); clamp activity logged per fit |
| 6 | MINOR | Freeze omits Part E's inputs | Data, m12 script, e0b.py, noise.py, round-3 JSON and the 1fbbf4f copy added |
| 7 | MINOR | Judges not checked against round 3 | Exact-match check plus guess Δ against round 3 |
| 8 | MINOR | `prereg_text` slice fragile | Regex anchor on `### 1.N Freeze`; this review section is inside the hash |
| 9 | MINOR | No overall outcome; raw recheck dict; §1.6 verdict changes not computed | Outcome line and JSON field; recheck formatted; hybrid verdict changes reported |
| 10 | MINOR | Disclosure incomplete | Expanded (§1.1) |
| 11 | MINOR | Tests weak (training rows only, ridge only) | Held-out in-range test for both predictors; old-code equality tests |
| 12 | MINOR | The gate is necessary, not sufficient | Stated in §1.7 |

**Second review (review 12).** A fresh subagent checked the handling of review 11 and the new code. It confirmed:
- the 1fbbf4f copy is verbatim;
- `HT_C` = 0.5712, by an independent sinh-grid integration giving 0.571200;
- the Part H seeds;
- the swapping of `V.G` inside workers;
- the 17 default failures.

It raised 2 BLOCKER, 6 MAJOR and 5 MINOR findings. All were accepted:

| # | Severity | Finding | Handling |
|---|---|---|---|
| 1 | BLOCKER | Integrity checks compared tuples with JSON lists, so every comparison mismatched | Compared after a JSON round trip (`_norm`). Smoke-tested against the frozen data: 0 mismatches for a Part E fit with pairs and for a round-3 judge fit |
| 2 | BLOCKER | Integrity checks did not gate the outcome | INVALID outcome pre-registered (§1.4) and coded (`outcome`) |
| 3 | MAJOR | G1a table cell could show PASS when G1a failed | Criteria computed once in `outcome` and reused |
| 4 | MAJOR | "Reported without the inspected fits" not coded | `INSPECTED` set; `part_e(subset=…)` reported |
| 5 | MAJOR | G3b zero-tolerance cliff; T1 box strike+drop near-miss undisclosed | Worst-error growth > 0.02 required; near-misses disclosed (§1.1) |
| 6 | MAJOR | Pair rule could report false losses (pair vanishes, routes switch, loadings ignored) | Certificate defined as the guess-side IDENT or JOINT route; lost only if neither route certifies and the best lower CI fell > 0.01 |
| 7 | MAJOR | Verdict changes skipped the fit-level sentinel demotion; not checked against the frozen cells | Computed through `V.combine_all`; default reconstruction must match (it does on frozen records: 1,920/1,920) |
| 8 | MAJOR | Raw results not saved before analysis | Pickled to `_work/guess_robust/raw.pkl`; `--analyse-only`; `json.dumps(default=float)` |
| 9 | MINOR | `_outside` is not exact clamp activity | Labelled approximate (§1.3, report) |
| 10 | MINOR | G1b can hardly fail | Stated (§1.7); gap to truth reported |
| 11 | MINOR | `prereg_text` unclear failure | Assertion added |
| 12 | MINOR | §1.2 kept the retracted "2–5×" | Aligned |
| 13 | MINOR | Platform drift in judges possible | Covered by INVALID (§1.4) |

### 1.9 Freeze
Frozen 2026-12-21 04:37, after two independent reviews (§1.8). `reports/p0/_work/guess_robustness_freeze.txt` records SHA-256 of 28 files and of §1 (`db1696512bc7f0c8…`). The files are:
- the study script, the frozen round-3 and E0b-T scripts it imports;
- `guess.py`, `estimators.py`, `validation_problems.py`, `e0b.py` and `noise.py`;
- the tests and the 1fbbf4f copy;
- the round-3 and E0b-T result JSONs;
- the 12 E0b-T data files and their summary.

`check_freeze()` passed. Run: `PYTHONPATH=src:scripts .venv/bin/python scripts/p0_guess_robust.py 7`.

### 1.10 Deviations
- **Frozen-study freezes:** `src/gt/analysis/guess.py` changed (additions; default behaviour identical, §1.2). The freeze files of E0b v2 (`e0b_v2_analysis`, `e0b_v2_m12`) and E0b-T list the old hash (`a50dd0c8…`), so their `check_freeze()` fails at HEAD. To re-run those studies in study mode, check out commit 1fbbf4f.
- **Categorical ridge2 output clipping (found by `/code-review` during the run, 2026-12-21; not visible in §1.2).** With `robust=True`, `_make` builds `_Ridge2(robust=True)` without the categorical flag. For a categorical target, ridge2's class scores are therefore clipped to the one-hot range [0, 1] before `GuessTest._clip` renormalises them. `_MLPReg` skips this step. §1.2 and the docstring say only continuous predictions are clipped.
  - **Effect:** a fixed transform fitted on training targets, so the lower bound still holds. It can change the guess only in Part V's categorical problem, and only in replicates where ridge2 is chosen.
  - **Handling:** the frozen code was **not** changed mid-run. The categorical cells' change against round 3 is reported separately in §2. Before the code is adopted for E0c, either the docstring is aligned or `categorical` is passed through (owner decides; PROPOSED: keep the clip and document it, since it is what the validation tested).

## 2. Results (2026-12-21)

> **Scope (S4).** These results describe what is identifiable **in principle**, in the simulator, from the stated summaries and noise model. They are not evidence that any learned model will learn them.

Run 2026-12-21 04:38–04:53 (15.8 min), frozen script, study mode; `check_freeze()` passed before and after. Full tables: `guess_robustness_results.md` / `.json`.

### 2.1 Integrity (all pass, so the outcome is not INVALID)
- **E0b-T re-run with `robust=False`:** reproduces the frozen guess results exactly. 0 mismatching variable-fits out of 240 fits, including the cluster pairs.
- **Pipeline:** the reconstruction (frozen judges + default guess, `combine_all`) reproduces all 1,920 frozen E0b-T **cells** exactly.
- **Part V judges:** reproduce round 3 exactly (0 mismatching fits).
- **Part V guess against round 3:** 328 of 370 cell-replicates moved, all by tiny amounts (Δ in [−0.002, +0.001]). The clamp touches selection or test rows in almost every fit, but on these light-tailed problems it barely matters.
- **Categorical P9 (§1.10 deviation):** robust mean 0.4640 against round-3 0.4640. Effectively unchanged; H1 yes.

### 2.2 Outcome: **FAIL** (G3b), as pre-registered

| Criterion | Result | |
|---|---|---|
| G1a: H1 on the 37 round-3 cells | 37/37, no recheck needed | PASS |
| G1b: H1 on Part H (heavy tails) | θ 0.553 vs c 0.571; θ₀ −0.013 | PASS |
| G2: C1-H, C2-H | 0 wrong definite verdicts in 370; C2 a/b/c pass; none below floor | PASS |
| G3a: ≥ 15 of 17 failing fits repaired | **15** | PASS (at the threshold) |
| G3b: no default-passing fit broken | **1 broken** | **FAIL** |
| G4: no harm to real variables | 100% of the 1,920 real **variable-fits** within −0.02 (max \|Δ\| 0.019); 0 of 351 guess-side certificates lost; 0 flips either way | PASS |

**The failing fit:** T1 P box strike+drop F.
- Under the default its s_null guess was −0.096 and passed the band by 0.004; this was the near-miss disclosed in §1.1. **The robust setting made it worse:** −0.124, so the worst sentinel error grew by 0.028, above the 0.02 tolerance.
- The fit has 23 test rows outside the training range, against a median of 8 across all fits, so the clamp was active here.
- **Context, not a reason to rescind the FAIL:** 0.028 is about 1 SD of the healthy-fit null variation (0.031, §1.1).

**The two fits not repaired** (G3a still passes at 15/17): T1 box drop V (s_null −0.50 → −0.11) and T2 P box strike+drop F (s_null −0.10 → −0.10, with s_pos improving 0.77 → 0.90). Both now sit just outside the ±0.10 band.

**Without the two fits inspected before the freeze:** G3a 13/15 (PASS), G3b 1 broken (FAIL), G4 PASS. The same outcome.

### 2.3 What the numbers show
- **The large failures are removed.**
  - Some default failures were catastrophic. Worst sentinel error up to 2.56: s_null −2.56 and −2.23; s_pos 0.24 and 0.48.
  - Others were mild: T0 strike+drop s_null −0.10, T0n strike+drop s_pos 0.81, T0n drop V s_null −0.13.
  - Under robust the worst sentinel error in any fit is 0.12. The cases above become −0.07, −0.09, 0.90 and 0.88.
- **But robust is not uniformly better on the sentinels.** The worst sentinel error grew in 84 of 240 fits, mostly by tiny amounts. The largest growths: the broken fit (+0.028) and T0n cylinder drop+press (0.026 → 0.030).
- **A residual null bias, present before the fix.**
  - s_null sits at about −0.09 to −0.10 under both settings in several box force fits: strike+drop F, and also **box lift F**, which has no drop features (−0.093 to −0.095 in all four conditions under both settings).
  - It is therefore not specific to drop features, and clamping does not remove it. It sits at the edge of a band chosen after the fact (§1.1, about 3 SD).
  - Its cause is not established. ESTIMATE: a mild negative bias of the fitted predictors on an unobserved coordinate in these fits.
  - The three robust-gate failures are this bias, at −0.104 to −0.124.
- **Real variables barely moved.**
  - Largest change +0.019; largest loss −0.018, on a c ≈ 0.035 cell. No certificate gained or lost.
  - The few changes above 0.01 outside drop fits (cylinder press F μ_s, sphere push+lift F μ_T) mostly coincide with a predictor switch (mlp → ridge2), not with clamping alone.
- **E0b-T verdicts (descriptive).** Replacing the default guess with the robust one changes **no** E0b-T verdict through the full pipeline, including the fit-level sentinel demotion.
  - This supports, but does not prove, that F-38 left the reported E0b-T verdicts unaffected: real-variable guesses moved ≤ 0.019 even in fits whose sentinels moved by 2.5. The robust guess itself failed its own validation (G3b).
  - It says nothing about F-39 (drop τ, still unexplained) or other E0b-T conclusions.
- **Effect of the proposed guess-sentinel gate on E0b-T** (descriptive; the gate was never applied to verdicts):
  - with the **default** guess it would demote the 17 fits' **78 definite verdicts** (20 identifiable, 1 joint, 3 partial, 54 not identifiable) to inconclusive;
  - with the **robust** guess, the 3 fits' **5 definite verdicts** (2 identifiable, 3 not identifiable).
- **Heavy-tailed known answer (Part H).** Robust and default are indistinguishable: gap to truth −0.018 both; θ₀ −0.013 vs −0.017, within noise (SE ≈ 0.017). Both are valid. ESTIMATE: the default did not extrapolate badly on this problem, so there was nothing to fix. Clamp activity was not logged in Part H.
- **The drop-τ anomaly (F-39) is not explained.** Drop-τ guesses moved ≤ 0.012 (e.g. T0 box drop F 0.230 → 0.241), as predicted in §1.5.

### 2.4 Predictions (§1.5)

| Prediction | Outcome | Held? |
|---|---|---|
| G1, G2 pass | Pass | ✅ |
| G1b passes; robust closer to c on θ₀ | Passes; θ₀ difference 0.004 against SE ≈ 0.017 | ✅ G1b; closeness not supported (within noise) |
| G3: 17/17 repaired, none broken | 15/17 repaired, 1 broken | ❌ |
| G4: real variables change ≤ 0.01 except some drop-fit gains (e.g. drop τ) | Drop τ rose +0.012 in six fits (location partly right). Magnitude failed: 5 non-drop changes above 0.01 (up to 0.019), mostly with predictor switches. No harm | ✅ on harm; ❌ on magnitude |
| Drop-τ anomaly not explained | Not explained | ✅ |

### 2.5 Consequences
**Pre-registered (§1.6):** FAIL means the change is **not adopted**, and the owner decides. Any adoption would override that consequence and must be logged as a deviation and as a decision (D-149, PROPOSED). The options (PROPOSED; facts for and against each):

| Option | For | Against |
|---|---|---|
| A. Keep the default; no gate | Nothing new and unvalidated adopted | The 17 broken-sentinel fits stay unflagged (the blind spot F-38 remains) |
| B. Keep the default; add the guess-sentinel gate | Closes the blind spot with the frozen, validated predictors | The gate's band was set post hoc and is unvalidated; it would demote 78 definite E0b-T-type verdicts in 17 fits, including 20 identifiable |
| C. Adopt robust; no gate | Removes the large failures; no verdict changes; no certificate lost | Failed G3b; worst sentinel error grew in 84 of 240 fits (mostly tiny); the residual −0.1 null bias stays unflagged |
| D. Adopt robust + gate | Large failures removed and the remaining 3 fits flagged (5 definite verdicts demoted) | Adopts two unvalidated things at once; the FAIL concerns exactly this combination; robust itself causes one demotion the default would not |
| E. Investigate the residual bias, then a new pre-registered round (robust, possibly with a transform, and a re-derived band) | The cleanest evidence | Takes another study before E0c |

**Author's view (PROPOSED, for the owner to weigh against the table):**
- **E**, run as a small round on existing data before E0c, is the option most consistent with the pre-registration.
- If the owner prefers to move on now, **C** has the least downside: no verdict or certificate changes. Its failure is a +0.028 growth on one null sentinel.
- Whichever is chosen, it is logged as D-149.

### 2.6 Independent results review (`CLAUDE.md` checkpoint 2), 2026-12-21 (review 13)
A fresh subagent saw only the files. It confirmed:
- the FAIL (G3b) follows the frozen rules exactly;
- the INVALID gate is wired before the criteria are read;
- every headline number matches the JSON.

It raised 4 MAJOR and 7 MINOR findings. All were accepted; the outcome is unchanged:

| # | Severity | Finding | Handling |
|---|---|---|---|
| 1 | MAJOR | The "in-range heavy tails; clamp does not act" explanation is contradicted: strike+drop fits have the most clamped rows (19–23), robust worsened the broken fit, and the same −0.094 bias appears in box lift F | §2.3 restated: pre-existing null bias, also in lift fits, cause unknown (ESTIMATE); robust worsened one fit |
| 2 | MAJOR | §2.5 recommended overriding the FAIL consequence with a false "everything else improved"; options missing | Options table with facts for and against; override and D-149 stated; "everything else improved" removed (84/240 fits grew) |
| 3 | MAJOR | "E0b-T conclusions stand, either way" was not shown; gate effects not counted | Narrowed to "no verdict change when robust replaces default (descriptive)"; gate demotions counted (78 / 5 definite verdicts) |
| 4 | MAJOR | Checkpoint-2 record, findings and decision entries missing | This section; F-41, F-42; D-149 (PROPOSED) |
| 5 | MINOR | Part H causal claim untested | Labelled ESTIMATE, reworded |
| 6 | MINOR | G4 prediction row mis-scored | Reworded (location partly right, magnitude wrong, predictor switches) |
| 7 | MINOR | θ₀ "weak" overstated | "Not supported (within noise)" |
| 8 | MINOR | P9 change against round 3 not reported | 0.4640 vs 0.4640 |
| 9 | MINOR | "All 17 had errors up to 2.6" misleading; 1,920 used for two sets | Mild cases named; cells vs variable-fits distinguished |
| 10 | MINOR | No context for the size of the G3b failure | Added neutrally (§2.2) |
| 11 | MINOR | Header status stale | Updated |
