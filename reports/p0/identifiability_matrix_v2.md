# E0b v2: identifiability matrix, re-run with the fixed instrument (D-140 c)

> **Scope (S4).** This study measures whether hidden properties are identifiable **in principle**, in the simulator, from the stated summaries and noise model. It is not evidence that any learned model will learn them.

**Status:** pre-registration, written 2026-12-20 **before any estimator touched E0b v2 data**. Not yet frozen (§1.10).

## 1. Pre-registration

### 1.1 Question and what is unchanged
- **The question is the same as E0b v1** (`identifiability_matrix.md` §1.1): for each hidden variable and primitive, is it identifiable from that primitive's observations, and does the verdict agree with the theory table?
- **Unchanged from v1, by reference:**
  - scenes, priors and nuisances (v1 §1.2);
  - primitives, sensors, noise and sample sizes (§1.3): M = 6,000, of which 1,000 held out;
  - fits run (§1.7);
  - **the 188 HP0-2 cells and the success criteria (a) ≥ 80% definite and (b) each variable identifiable or joint by ≥ 1 set** (§1.8);
  - thresholds 0.75 / 0.25 and δ = 0.05 (still PROPOSED, D-136).
- The v1 analysis script `scripts/p0_e0b_analyse.py` is imported **unchanged** for the configurations, cell set and HP0-2 scoring.

### 1.2 What changes, and why
| # | Change | Why | Where |
|---|---|---|---|
| 1 | **Body-frame summaries (E0b-A only; E0b-R summaries are unchanged).** Every primitive adds (cos ψ, sin ψ), where ψ is the object's initial yaw relative to the action, observed through the noisy pre-action pose. Push adds the final yaw response × (cos ψ, sin ψ). Lift and press add the hold tilt rotated into the body frame | F-22: v1 summaries discarded ψ, so the body-frame CoM was unobservable by construction | `e0b.features(body_frame=True)` |
| 2 | **Fresh simulation** of E0b-A (K and G) **and E0b-R**, on new seeds (110M, 120M, 133M), with the same code otherwise. E0b-R is run as a separate job (`v2 7 R`) after E0b-A, with the same frozen code | E0b-R data from v1 has been analysed. Re-simulating it (≈ 25 min) keeps v2 a clean confirmatory test. *Deviation from D-140 (b), which allowed reuse; this is stricter* | `scripts/p0_e0b_simulate.py v2`; hashes in `_work/e0b_v2_sim_freeze.txt`. The analysis refuses to run if they no longer match |
| 3 | **Judges in the round-3 configuration** validated in E0b-0 (`estimator_validation.md` §4.3, §5): probit coordinates with L = 199, ABC `quad_raw` projection, cluster joint rule. Categorical judges are unchanged | F-20 and F-21 | `p0_e0b_v2_analyse._judge` |
| 4 | **The guessing test (D-142)** on every fit, with a **physics-formula guesser for mass** wherever the lift-F summary is present (log m = log(−F_z,hold / 9.81)). Checked noise-free on 126 fresh objects (seeds 96M): F_z,hold / (m·9.81) = −1.000, −0.998, −0.995 for box, cylinder and sphere | D-142 | `guess.GuessTest` |
| 5 | **Verdict: the hybrid rule is primary;** D-139 is reported alongside, with its own HP0-2 numbers | Pre-registered consequence of round 3 (§4.7: H1, C1-H and C2-H passed) | `hybrid` |
| 6 | **Extra margin on hybrid "partial":** it needs every judge's widened upper CI u **< 0.65** (instead of < 0.75). Otherwise inconclusive (reason "near-threshold") | Round 3's untested regime (§5.3 item 6): judges' u fell up to 0.059 below the truth at E0b scale. This change can only turn a "partial" into an inconclusive, so it cannot add wrong definite verdicts to the validated rule. It costs power for true c ≈ 0.6–0.75 | `PARTIAL_U_MAX` |
| 7 | **Four sentinels** per continuous fit: s_pos (N(0,1) observed with noise 0.3, c = 0.917, as v1), s_null (N(0,1) unobserved, as v1), **s_unull** (U[−1,1] unobserved, c = 0) and **s_mid** (U[−1,1] observed with noise 0.30, **c = 0.803**: exact grid, 2 × 400k draws, 0.8032 ± 0.0001) | s_unull: the gap that hid F-20. s_mid: a canary in the 0.76–0.85 band | `SENT` |
| 8 | **E0b-R: ABC cannot be the calibrated support** for a hybrid verdict; MDN must be. ABC's upper CI **still counts in u** and in the joint guard, as in the validated rule. The 0.65 margin also applies to these categorical targets | F-27: ABC badly biased on a binary relation target (P9). Keeping ABC in u means the change can only remove definite verdicts (review 5) | `combine_all` |
| 9 | **Theory-table corrections** (D-140 c), stated here with reasons before any v2 result: **press F → pinned: ✗** (a purely normal load cannot tell a pin from table support; v1 §2.5); **sphere push V and F → μ_s: ~ partial** (a pushed sphere rolls or slides depending on μ_s·μ_T, and the two leave visibly different trajectories; v1 §2.2 had definite ~ from both, c 0.60 / 0.57). *Corrected before the freeze, after review 5 caught a first draft that said ✗.* The note that the crossed design caps "attached" (v1 §2.2) stays a note, not a change | Approved route D-140 (c) | `THEORY_V2` |

**Assumption (PROPOSED as D-143, owner to confirm):** the object's **full** orientation is observable from vision, e.g. from texture or markings.
- The pose-noise model outputs full quaternions. But v1's features were all *relative* rotations, R(t)·R0⁻¹, which do not depend on it. `yaw0` is the **first feature that needs absolute orientation** (correcting an earlier draft, review 5).
- **Without markings:**
  - a box's yaw is ambiguous by 180°, so the sign of c_x and c_y is lost (90° as well if x ≈ y);
  - an upright **cylinder's yaw is entirely unobservable**, leaving only |c_xy|.
- **If the owner rejects the assumption,** the CoM cells (c_x, c_y) are read as "identifiable *given a marked object*". Unmarked cylinders are then excluded from CoM claims.

### 1.3 Sentinel rules
- **Judges** (as v1, extended). A judge's fit passes if:
  - s_pos is calibrated, identifiable and within ±0.05 of 0.917;
  - s_null and s_unull are both calibrated and not identifiable.

  - **and** its widened upper CI on s_mid is **≥ 0.70** (= 0.803 − 0.10). This tests the assumption behind the 0.10 partial margin directly; review 5 showed the hybrid canary alone almost never trips.

  A judge that fails is **uncalibrated for the whole fit**, so it cannot support a hybrid verdict. Per-judge u − 0.803 on s_mid is reported (min, 5th percentile, median).
- **Hybrid canary (sanity check; review 5: practically inert, since s_mid is an easy linear read-off).** A fit's hybrid verdicts stand only if **no sentinel gets a wrong definite hybrid verdict**: s_pos and s_mid must be identifiable or inconclusive, and s_null and s_unull must be not identifiable or inconclusive. Otherwise every verdict in that fit becomes inconclusive (reason "sentinel").
- **The guess also scores a formula on s_pos** (read-off) in every fit, so the formula path always runs. It is rarely *chosen*, since ridge beats the plain read-off.
- **E0b-R** has no sentinels, as in v1.

### 1.4 Predictions stated in advance
These come from v1's exploratory point estimates (v1 §2.5, which were not verdicts) and from round 3. "≥ 1 set" means a single primitive or a pair, in condition K, at expected noise.

1. **Mass:** identifiable from lift F, drop F and pairs in every shape. The formula guesser is chosen for lift F, with c ≥ 0.98.
2. **CoM (c_x, c_y; box, cylinder):** **at least partial from lift F in every box and cylinder stratum.** This is the F-22 fix. Review 5's 40-sample check at expected noise gave a one-feature R² of 0.37–0.70, so "identifiable" is possible but not expected; near-threshold inconclusives are likely. Push is partial or inconclusive (contact geometry changes with yaw). **c_ecc (sphere): identifiable from push or push+lift** (v1 point c 0.81–0.87).
3. **μ_s:** partial or joint from push F alone (product with μ_T, F-17); identifiable in pairs with a mass primitive (v1 point estimates 0.84–0.90). **Sphere push: partial** (correction 9).
4. **τ (k):** identifiable from press F or strike F in ≥ 1 shape (v1 ≤ 0.87 single, 0.93 pairs).
5. **ζ (e), μ_T and g:** **never identifiable** (v1: ζ ≤ 0.50, μ_T ≈ 0, g ≤ 0.34; narrow priors, products and 10 Hz poses).
6. **μ_r:** sphere partial at best (v1 ≤ 0.50); cylinder not identifiable.
7. **Relations:** pinned identifiable from push, lift and nudge; press not identifiable (correction 9). **Attached: mostly inconclusive "near-threshold"**: v1 c ≈ 0.50–0.61 with MDN u ≈ 0.69, above the 0.65 margin.
8. **HP0-2 (a) ≥ 80% definite: uncertain, borderline.**
   - At most 37 of the 188 cells may be inconclusive.
   - Review 5's crude forecast (v1 judge CIs standing in for the guess, CoM cells excluded) gave ≈ 28 inconclusive: 16 straddle, 9 near-threshold from the 0.65 margin and 3 joint possible.
   - The CoM cells (28), sentinel gating and calibration losses come on top.
   - **The 0.65 margin's expected cost is about 9 HP0-2 cells.** **(b): expected to FAIL** on e, μ_T and g (item 5). **HP0-2 overall is expected to FAIL on (b).**
   - The failure path (v1 §1.8, `19_…` §4) then makes those variables nuisance variables, excluded from identification claims. The owner decides separately whether to re-measure μ_T and g with wider priors (open question in v1 §2.7).
9. **Agreement with theory:**
   - expected disagreements:
     - e (theory ✓ from drop V) and the μ_T and g J/✓ cells;
     - c from push V and F (theory ✓; prediction 2);
     - c_ecc from lift F (theory ✓);
     - μ_r from strike V and F (theory ✓) and cylinder push (theory ~; v1 cylinder μ_r ≈ 0);
   - a weak-guesser joint truth for μ_s·μ_T may show as partial or inconclusive (round 3 §4.4, "Not covered").
10. **Sentinels:**
    - s_mid hybrid "identifiable" or inconclusive in ≥ 95% of continuous fits (near-certain; a sanity check only);
    - judges' u on s_mid ≥ 0.70 in ≥ 95% of fits;
    - judges pass their sentinels in ≥ 70% of fits (round 3: uniform nulls calibrated in 70–100% of replicates).

### 1.5 Known limitations, stated in advance
1. **Hybrid "not identifiable" and "partial" can rest on one calibrated judge.** Round 3 tested only 34 such cases, with CP upper bound 8.4%.
2. **The 0.76–0.85 band** is guarded by change 6 and the s_mid canary, not validated. s_mid is a single linear read-off, so it is easier than real coordinates.
3. **The joint guard costs null power for narrow product partners** (round 3: P7 log b 0/10). μ_T and g are exactly such partners, so expect many "joint possible" inconclusives there.
4. **Prior independence**, needed for cluster scores, holds by construction: every coordinate and sentinel is drawn independently (`e0b.sample_theta`).
5. **Formula guessers exist only for mass**, and are invalid in condition G (they assume g = 9.81). There they are still a valid lower bound, just a weaker one.
6. **Many cells and no multiplicity correction** (v1 §1.9 item 5).
7. **Push CoM features are not yaw-invariant** (contact geometry changes); only lift and press body-frame tilts are. Press tilt carries almost nothing (review 5).
8. **The generic PCA sensitivity summary still carries no yaw** (`raw_trajectory` is unchanged). S-part c_x and c_y stay unmeasurable by construction, as in v1 §2.6.
9. **Multiplicity near 0.75:** about 2.5% of guess lower CIs can exceed the truth by chance. For every identifiable cell, the margin of its guess lower CI above 0.75 is reported (`g_lo_minus_075`).

### 1.6 Analysis pipeline smoke test
**Done 2026-12-20, on scratch data only.**
- 160 samples per stratum, seeds 95M+, disjoint from the v2 run; 7 strata, 0 simulation errors.
- Reduced settings: 50 held out, ABC k-grid (5, 10, 20), 2 workers.
- The full pipeline ran: 990 fits, 0 errors. All sections of the results file rendered, and the 188 HP0-2 cells were counted.
- **Expected with 110 training rows:** almost every judge fit failed its sentinels, so nearly every cell was inconclusive. Those numbers mean nothing and were discarded.
- One engineering note: on so few rows the MLP guess on the unbounded Gaussian s_null was wildly negative (sd 9). That is the safe side for a lower bound, and it is irrelevant at n = 5,000.

### 1.7 Independent pre-freeze review (`CLAUDE.md` checkpoint 1), 2026-12-20
A fresh agent reviewed the design. It did not touch the v2 data and used fresh seeds of 97M and above.

It verified as correct:
- yaw extraction (ψ error < 1e-4 noise-free, 0.025–0.044 rad at expected noise) and the body-frame rotation. Noise-free lift: corr(body tilt, c_x) = +0.80 and corr(body tilt, c_y) = −0.79;
- the mass-formula index, sign and pair offsets (smoke data: 0.996–0.998 in K);
- the sentinel truths, 0.80316 and 0.91743;
- the round-3 judge configuration, the v1 cells and scoring, seed disjointness and the simulation freeze hashes.

| # | Finding (severity) | How it was handled |
|---|---|---|
| 1 | **The sphere-push μ_s correction pointed the wrong way** (✗ against v1's definite ~) (blocker) | Corrected to ~ for V and F, with v1's reason; prediction 3 changed |
| 2 | **E0b-R re-simulation was not in the running job** (should-fix) | Run as a separate `v2 7 R` job; the analysis checks the simulation freeze |
| 3 | **Orientation assumption understated** (cylinders entirely unobservable without markings); "v1 used it" was wrong (should-fix) | Rewritten; logged as D-143 PROPOSED for the owner |
| 4 | **The s_mid canary is practically inert** (should-fix) | Judge-level check added: u(s_mid) ≥ 0.70, else the judge is uncalibrated for the fit; the u − truth distribution is reported |
| 5 | **R with MDN-only support was not purely conservative** (u dropped ABC) (should-fix) | ABC still counts in u and the joint guard; it just cannot be the calibrated support. Test added |
| 6 | **Predictions implausible or incomplete** (c_ecc, CoM, 8(a), attached, 9) (should-fix) | Revised with v1's numbers and the review's forecast. *Disclosure:* informed by v1 results and the reviewer's fresh-seed simulations, **not** by v2 data |
| 7 | Text: body frame is E0b-A only; the s_pos formula is scored, rarely chosen (minor) | Fixed |
| 8 | The PCA summary has no yaw (minor) | Limitation 8 |
| 9 | Code nits: section references, the `?S` code, no `data_for` test, freeze scope, no simulation-freeze check (minor) | All fixed; tests `test_data_for_columns_and_formula` and `test_relation_abc_counts_in_u_but_cannot_support` |
| 10 | Multiplicity near 0.75 (minor) | Limitation 9; `g_lo_minus_075` reported |

### 1.8 Freeze
Frozen 2026-12-20, before any v2 analysis output existed. SHA-256 of `scripts/p0_e0b_v2_analyse.py`, `scripts/p0_e0b_analyse.py`, `src/gt/analysis/{estimators,guess,e0b,noise}.py`, `scripts/p0_e0b_simulate.py` and **this report through §1.9** (all text before the line `## 2.`) is recorded in `reports/p0/_work/e0b_v2_analysis_freeze.txt`. The simulation hashes equal the simulation freeze (`e0b_v2_sim_freeze.txt`, 15:58). At freeze time the full test suite passed (87 tests), ruff check and ruff format were clean, and E0b-A v2 was complete (6 strata × 6,000 objects, 0 errors, all features finite). E0b-R v2 was still being simulated with the same frozen code. Re-verify all hashes after the run.

### 1.9 Deviations after pre-registration
*None yet.*

## 2. Results (run 2026-12-20 18:55–19:01)

> **Scope (S4).** These results describe what is learnable **in principle** in the simulator under the stated noise models, and validate the environment. They are **not** evidence that the Ground Truth model can learn these properties.

Full tables: `reports/p0/identifiability_matrix_v2_results.{md,json,csv}`. Log: `reports/p0/_work/e0b_v2_analysis.log` (990 fits, 0 errors, 6.0 min).

### 2.1 Integrity checks (VERIFIED)
- **Simulation:** E0b-A v2: 6 strata × 6,000 objects, 0 errors, all features finite. Strike force-limit aborts 1.5–5.8%, as in v1. E0b-R v2: 6,000 scenes, 0 errors, finite. Aborts (push 27%, lift 51%, nudge 26%) match v1 (26%, 50%, 25%); they come from attached or pinned objects by design.
- **Freeze:** after the run, every hash in `e0b_v2_analysis_freeze.txt` was re-checked: all code files OK, and the whole report file (§1 through §1.9) unchanged (`49b8021c…`). The simulation hashes match `e0b_v2_sim_freeze.txt`.
- **Deviation D-v2-1 (hash scope, labelling only):** the results file records a "pre-registration §1" hash (`05b57415…`) made by splitting the report at the first `## 2.`. My §1.8 freeze sentence itself contains the text `## 2.`, so that hash covers §1 only up to the middle of §1.8. The freeze file's whole-file hash covers all of §1 and is the reference. Nothing in the criteria or code changed.

### 2.2 HP0-2 (pre-registered primary: hybrid rule): **FAIL**
- **(a) definite 141 / 188 = 75.0%** (criterion ≥ 80%; at most 37 inconclusive allowed, 47 observed): **FAIL**. Inconclusive reasons: straddle 24, calibration 19, near-threshold 3, joint possible 1.
  - **The (a) result is fragile.** 13 of the 19 calibration inconclusives come from just two fits in which both judges failed their sentinels: K sphere drop V (7 cells) and K box lift F (6 cells).
    - Had either fit passed, (a) would be 147–148 / 188.
    - Had both passed, it would be 154 / 188 = 81.9% (PASS).
    - So the FAIL rests on two fit-level gating events, not replicated (reviewer finding 3).
- **(b) FAIL:** μ_r, μ_T, g and attached are not identifiable or joint by any single primitive or pair (condition K; g in condition G).
  - Prediction 8 said (b) would fail on e, μ_T and g. The overlap is μ_T and g. e was wrong (met via a joint, see §2.3 item 5 caveat), and μ_r and attached were not predicted.
- **Agreement with theory (HP0-2 set):** 80 agree, 61 disagree, 47 inconclusive.
- **Secondary D-139 rule:** 87 / 188 = 46% definite (calibration 75, straddle 23, disagreement 3). Its agreement with theory, recomputed from `verdict_d139`: 50 agree, 37 disagree, 101 inconclusive. The generated results file prints the hybrid agreement in its D-139 section, which is a rendering bug; this line is the correct figure.
- Compared with v1 (11 / 188 definite), the instrument now gives a verdict for most cells.
- **Pre-registered failure path** (v1 §1.8, adopted unchanged by §1.1; `19_…` §4):
  1. **One re-run of the inconclusive cells with M = 12,000** (10,000 + 2,000). That re-run is the pre-registered next step. It needs new simulation with the frozen code; its results are reported as such, under the same criteria. Given the fragility above, it decides (a).
  2. Variables still unidentifiable by every primitive set after that become nuisance variables, excluded from identification claims. The owner decides separately whether to re-measure μ_T and g with wider priors (v1 §2.7).

### 2.3 Predictions (§1.4) against outcome
All values are at expected noise unless stated. The guess is the lower-bound estimate.

| # | Prediction | Outcome |
|---|---|---|
| 1 | Mass identifiable from lift F, drop F and pairs; formula chosen for lift F, c ≥ 0.98 | **Held.** Lift F: formula chosen in all 6 strata; guess 1.00 (K), 0.98 (G). Drop F 0.96–0.98 |
| 2 | CoM at least partial from lift F in **every** box and cylinder stratum; c_ecc identifiable from push or push+lift | **CoM: not held.** Box: 0 of 4 lift F CoM cells partial (K: calibration ×2; G: near-threshold ×2), although the guess is 0.59–0.65. Cylinder: K c_x inconclusive (calibration), K c_y partial, G both partial. Only cylinder G fully meets the wording. At optimistic noise, all 8 are identifiable (0.78–0.86). **c_ecc: held via push F and push pairs**, but push V is inconclusive straddle (0.76, lower CI 0.73). All c_ecc identifiable cells clear 0.75 by only 0.01–0.05 (push F +0.022): limitation 9 applies |
| 3 | μ_s partial or joint from push F; identifiable in pairs with a mass primitive; sphere push partial | **Failed for sphere; held for box and cylinder.** Box push F partial; box and cylinder push+lift and push+drop identifiable (0.79–0.83). Sphere: push+lift partial (0.61), push+drop inconclusive (calibration), lift+drop ✗. Sphere push F inconclusive (near-threshold). Surprise: cylinder push F alone identifiable at optimistic noise (0.80) |
| 4 | τ identifiable from press F or strike F | **Held.** Press F 0.85–0.87 in all shapes; pairs with press 0.89–0.91 |
| 5 | ζ, μ_T and g never identifiable | **Held for "identifiable".** But ζ is joint only with τ (press F and press pairs), and that joint is fragile: in every K expected joint-only ζ cell the ζ loading is 0.32–0.36, just over the 0.3 cutoff; the combination is ~90% τ, which is identifiable alone (≈ 0.87); and ζ alone is 0.30 (K, press F). g is **partial** in G box and cylinder lift F at optimistic noise (0.53, 0.55) and in G sphere push+lift (0.31). μ_T: never identifiable, partial or joint |
| 6 | μ_r: sphere partial at best; cylinder not identifiable | **Held.** Sphere push F partial (0.39). Cylinder: never identifiable or partial, but 8 cylinder μ_r cells are inconclusive, not ✗ |
| 7 | Pinned identifiable from push, lift, nudge; press not; attached mostly inconclusive near-threshold | **Pinned held** (0.97–1.00; press ✗). **Attached:** mostly inconclusive (8 of 10 rows: straddle 4, calibration 3, near-threshold 1), so the reason is mostly not the predicted one. Guess 0.72–0.77 and calibrated MDN 0.80–0.84 on push V/F and nudge: close to identifiable, not shown |
| 8 | (a) borderline; (b) FAIL on e, μ_T, g; ~9 cells lost to the 0.65 margin | (a) **FAIL** at 75% (fragile, §2.2). (b) **FAIL**, on μ_r, μ_T, g and attached. Near-threshold cost 3 cells, not ~9 |
| 9 | Disagreements where theory is optimistic (listed cells) | **Held in direction.** HP0-2 set (61 disagreements): theory ~ → ✗ 18, J → ✗ 16, ✓ → ~ 11, ✓ → ✗ 8, J → ~ 3, ~ → J 1. Measurement more optimistic than theory: ✗ → ~ 2 (sphere press F mass 0.42, K and G) and J → ✓ 2 (mass from push F; O-1). These last 4 were not predicted |
| 10 | s_mid ✓ or ? in ≥ 95%; judges' u on s_mid ≥ 0.70 in ≥ 95%; judges pass sentinels in ≥ 70% | **Held.** s_mid ✓ 256 / ? 14 / wrong 0 of 270. u − truth: MDN min −0.033, ABC min +0.005, so u ≥ 0.77 in all fits. Sentinel pass: MDN 196/270 (73%), ABC 205/270 (76%) |

Sentinel verdict errors: **0 wrong definite** in 1,080 sentinel checks (s_pos 262 ✓, s_null 268 ✗, s_unull 266 ✗, s_mid 256 ✓; the rest inconclusive).

### 2.4 New observations (EXPLORATORY; not pre-registered)
- **O-1 (mass from push alone).**
  - **Result:** push F gives mass identifiable at expected noise for cylinder (0.81) and sphere (0.88); box is inconclusive straddle (0.74). Theory said joint with μ_s, so these are HP0-2 disagreement cells.
  - **Leakage:** the reviewer found none. Dropping the vertical-force column leaves the quadratic R² unchanged, and push V gives mass ≤ 0.16.
  - **Most likely a prior-width effect.** Prior SDs are log m 0.98, log μ_s 0.60, log μ_T 0.12. Even a perfect read-off of the product m·μ_s·μ_T gives a mass contraction of about 0.72. So here "identifiable vs joint" depends on the priors, not only on the physics.
  - **Untested additional mechanism (PROPOSED):** an acceleration phase in the push force (F = m·a + μ·m·g).
- **O-2 (ζ with τ under press).** The force–indentation curve constrains a stiffness–damping combination dominated by τ (§2.3 item 5). ζ's share in it is marginal.
- **O-3 (guessing-test breakdown, cylinder drop).**
  - **What happened:** the quadratic ridge predictor gave very poor test predictions on cylinder drop features.
  - **Criterion:** s_pos guess < 0.85 (truth 0.917) or s_null guess < −0.5.
  - **Affected fits (9 of 330 guess fits, all cylinder, all involving drop):**
    - K drop V and drop F, optimistic (s_null −64 and −83);
    - K drop F, expected and pessimistic (s_pos 0.73 and 0.75);
    - K push+drop F (s_pos −0.46);
    - K lift+drop F (s_pos 0.56);
    - K strike+drop F (s_pos 0.67);
    - K drop+press F (s_null −1.37);
    - G push+drop F (s_null −0.75); the last six are all at expected noise.
  - **Effect:** the lower bound stays valid but becomes uninformative, so these fits lose guess-based definite verdicts. In K cylinder drop F at optimistic noise, the judges also failed calibration, and 8 of 9 coordinates are inconclusive. The two problems coincide there and are not separable.
  - **Likely cause (ESTIMATE):** a few extreme drop features that the squared terms amplify. Candidate fix for a later round: robust scaling or a clipped quadratic. Not applied here (frozen).
- **O-4 (CoM at expected noise).**
  - **What the guess shows:** lower bounds of 0.46–0.61 show CoM is at least partly learnable from lift. Under the hybrid rule, "partial" also needs at least one calibrated judge, and the widened upper bound u must stay below 0.65 (margin).
  - **Why it is not called partial in 5 of 8 cells:**
    - **calibration:** neither judge calibrated in K box c_x, c_y and K cylinder c_x;
    - **near-threshold:** u ≥ 0.65 in G box c_x, c_y.
  - **Optimistic noise:** "identifiable" there needs only the guess lower CI ≥ 0.75 (`guess.hybrid_verdict`). For example, G box c_y is identifiable with neither judge calibrated.

### 2.5 Interpretation (D-143 still PROPOSED)
- The CoM verdicts assume that object orientation, including which end is which, is observable (D-143). If the owner decides objects are plain, the CoM results apply only to marked objects: unmarked box CoM reduces to |offset|, and unmarked upright cylinders are excluded.
- **Shown identifiable, in principle, at expected noise:**
  - mass (lift, drop; push for cylinder and sphere, with O-1's caveat);
  - stiffness τ (press);
  - pinned (push, lift, nudge);
  - μ_s for box and cylinder (push with a mass primitive);
  - sphere eccentricity (push F and pairs, by a narrow margin).
- **Shown partly learnable:**
  - CoM from lift (box and cylinder; guess 0.46–0.65, verdicts often inconclusive);
  - sphere μ_s and μ_r from push;
  - ζ only through a τ-dominated joint.
- **Not shown identifiable** (this is not the same as shown not identifiable):
  - μ_T (≈ 0 everywhere: evidence of non-identifiability at these priors);
  - g (partial at best);
  - cylinder μ_r;
  - attached, which is close to identifiable in push and nudge but straddles 0.75.
- The HP0-2 (a) shortfall is small and rests on two fits (§2.2). The pre-registered M = 12,000 re-run decides it.

### 2.6 Independent results review (checkpoint 2), 2026-12-20
*Status note:* the header line "Not yet frozen (§1.10)" is stale but sits inside the frozen §1, so it is left as is: the plan was frozen 2026-12-20 18:33 (§1.8).

A fresh reviewer, who saw only the files, recomputed the numbers from the JSON. It confirmed the 188-cell set, all HP0-2 counts, the sentinel counts and all freeze hashes (including D-v2-1: immaterial, handled honestly). Findings and handling:

| # | Severity | Finding | Handling |
|---|---|---|---|
| 1 | Blocker | O-3 parenthetical wrong: noise level and fits misattributed; "not this breakdown" unsupported | O-3 rewritten with criterion, fit list and the coincidence stated |
| 2 | Blocker | O-4 misstated the hybrid rule ("identifiable" needs no calibrated judge); a counterexample exists | O-4 rewritten |
| 3 | Major | (a) FAIL rests on two whole-fit sentinel failures; both passing → 81.9% | Stated in §2.2 and §2.5 (recomputed: 7 + 6 of 19) |
| 4 | Major | Pre-registered failure path (M = 12,000 re-run) omitted | Added to §2.2 as the next step |
| 5 | Major | Prediction 3 not "held" for sphere | Marked failed for sphere |
| 6 | Major | Prediction 2 CoM part not held; c_ecc quoted at optimistic noise | CoM marked not held; expected-noise values quoted |
| 7 | Major | g is partial in places; (b) failure set differs from prediction; 0.65 margin cost 3, not ~9 | Corrected in §2.2 and the table |
| 8 | Major | ζ joint loadings 0.32–0.36, just over 0.3; mixed noise levels in range | Caveat added; K expected value quoted |
| 9 | Major | "Not learnable" overclaims (attached straddles; sphere μ_r partial) | §2.5 now says "not shown identifiable" and separates the cases |
| 10 | Major | O-1 likely a prior-width effect; no leakage found | O-1 rewritten with the reviewer's checks; mechanism labelled PROPOSED |
| 11 | Minor | O-3 count and scope inconsistent | Criterion defined; affected fits listed |
| 12 | Minor | Mixed noise levels and populations in table cells; prediction 9 counts over the wrong set | Values re-quoted at expected noise; prediction 9 recounted on the HP0-2 set (my recount) |
| 13 | Minor | Limitation 9 not applied to c_ecc | Added in prediction 2 |
| 14 | Minor | D-139 agreement rendering bug; stale "Not yet frozen" status line; log D-v2-1 in the decision log | D-139 agreement given in §2.2 (code is frozen, so not changed); status line left unchanged to keep the §1 hash valid, with a note above; D-v2-1 noted in the decision log |

The reviewer's O-1 and O-3 numbers come from its own queries. They were not re-derived independently, except the (a) fragility and prediction 9 counts, which I recomputed.

## 3. Pre-registered M = 12,000 re-run of inconclusive cells (D-144)

> **Scope (S4).** As in §1 and §2: in-principle learnability in the simulator, not evidence that the model can learn it.

**Status:** addendum written 2026-12-20, after §2 and **before any M = 12,000 data was simulated or analysed**. The owner approved D-144 ("go ahead", 2026-12-20).

### 3.1 What and why
- The failure path that §1.1 adopts from v1 §1.8 is **one** re-run of the inconclusive cells with M = 12,000 (10,000 training + 2,000 held-out).
- §2.2 showed HP0-2 (a) failing narrowly: 141/188 = 75%, with 151 needed. The shortfall rests largely on two fits in which both judges failed their sentinels.
- This addendum fixes how the re-run is done. Nothing in §1 changes: same estimators, guess test, hybrid rule, sentinels, theory table and HP0-2 criteria.

### 3.2 Data
- **Every v2 stratum is extended from 6,000 to 12,000 objects:** 6 E0b-A strata and E0b-R.
  - Script: `scripts/p0_e0b_v2_extend.py`.
  - It calls the frozen simulation code unchanged; the sim-freeze hashes are checked.
  - New seeds are base + 6000 … 11999, disjoint from the first run and from other strata.
  - The merged file keeps the original 6,000 rows in order and appends the new 6,000 (`reports/p0/_work/e0b_v2_m12/`).
- **Reproducibility check (VERIFIED before launch):** re-simulating seeds base + 0 and base + 1 reproduced the stored first-run rows bit for bit (A-G sphere and R).
- **Split:** training is the first 10,000 rows (the 6,000 first-run objects + 4,000 new); held-out is the last 2,000 (all new objects).
- **Any simulation error stops the extension** rather than merging a short file.
  - Policy if that happens, decided now: re-run that stratum's extension with error rows dropped and recorded, as in the first run (`p0_e0b_simulate.py`). Then relax the 12,000-row assertion to the actual count and log it in §3.10.
  - Likewise, an engineering restart of the analysis after a crash, **before any result is seen**, is not a second re-run.
- **Data checks** (`p0_e0b_v2_m12.data_checks`, asserted before fitting):
  - the first 6,000 rows of every 12,000-object file equal the first-run file exactly;
  - abort rates of the first and new 6,000 are reported side by side as an informal integrity check.

### 3.3 Scope and rule
- **Re-run set:** every fit (part, cond, shape, row, sensor; expected noise; primary summary) that holds at least one HP0-2 cell that was inconclusive in the first run (`identifiability_matrix_v2_results.json`). That is **26 fits containing 47 cells**:
  - 20 E0b-A fits;
  - 6 E0b-R fits, one per relation variable.
- **Methods:** MDN, ABC-reg and GUESS, all re-fitted on the 12,000-object data. Seeds, hyper-parameters and code are as in §1. Script: `scripts/p0_e0b_v2_m12.py`, which imports `p0_e0b_v2_analyse` unchanged and changes only the data folder and the held-out size.
- **Two replacement rules, both computed** with the frozen `p0_e0b_analyse.hp02`, each on its own merged cell list:
  - **(i) Literal:** each of the 47 first-run inconclusive HP0-2 cells takes its re-run verdict, including its re-run fit's sentinel gate. Every other cell keeps its first-run verdict.
  - **(ii) Whole-fit:** all **114** HP0-2 cells in the 26 re-run fits take their re-run verdicts, including the 67 that were definite in the first run.
- **Decisive rule (added after review 6, before any re-run data was analysed):**
  - HP0-2 (a) and (b) each **pass only if they pass under both rules**.
  - If the two rules disagree, the criterion is reported as **"FAIL (fragile)"**.
  - Reason: rule (i) alone gives only failures a second chance (a one-sided re-roll), which inflates (a) even if more data changed nothing. Rule (ii) removes the selection inside the re-run fits.
  - **Disclosure:** v1 §1.8 says "one re-run of the inconclusive cells", but fits, not single cells, are what can be re-run. So the choice between (i) and (ii) was not fixed before the first results were known. Requiring both is the conservative resolution, and it is logged with D-144.
- **Not re-run:**
  - inconclusive cells outside the HP0-2 set (supplementary rows, pairs, other noise levels, the generic summary);
  - the D-139 secondary rule. Its 101 inconclusives span many more fits; it stays as reported in §2.2.
  - Pairs keep their first-run verdicts, so (b) can change only through the re-run HP0-2 cells.
- **Consistency check (reported, not scored beyond rule (ii)):** in the 26 re-run fits, first-run definite cells are compared with their re-run verdicts.
  - HP0-2 cells and supplementary cells are counted separately.
  - Categories: same, definite ↔ inconclusive, adjacent change (e.g. ✓ ↔ ~) and **contradictory** (✓ or J ↔ ✗).
  - Any contradictory change is reported as an instability finding.
  - For every re-run cell, the first-run and re-run guess estimates are reported side by side.

### 3.4 Criteria (unchanged from §1 / v1 §1.8)
- HP0-2 (a): ≥ 80% of the 188 cells definite, i.e. ≥ 151, so at least 10 of the 47 must become definite.
- HP0-2 (b): as in v1 §1.8.
- HP0-2 passes only if both hold.
- This is the **single** re-run. Whatever it shows is final for E0b v2: no further re-runs or criterion changes. The failure path then applies (`19_…` §4: variables no set identifies become nuisance variables).

### 3.5 Predictions stated in advance (ESTIMATE)
0. **HP0-2 overall will FAIL almost regardless:** (b) cannot be rescued for μ_T and g. The re-run effectively decides only (a).
1. **(b) still FAILS.**
   - μ_T (guess ≈ 0 everywhere) and g (partial at best) cannot become identifiable or joint by more data at these priors.
   - Cylinder μ_r also stays.
   - Attached may become identifiable (first run: guess 0.72–0.77, calibrated MDN 0.80–0.84 on push and nudge), which would remove it from the failure list.
   - **So HP0-2 overall is expected to FAIL.**
2. **(a): about a coin flip under rule (i); less likely under both rules** (rough ESTIMATE: ≈ 50–60% for (i), ≈ 35–45% for both).
   - 13 of the 47 cells sit in the two fits whose judges failed sentinels. If a judge passes there, about 11 would become definite (mostly ✗, c ≈ 0), close to the 10 needed. So under rule (i), (a) depends largely on those two gates, which are partly a re-roll rather than an effect of more data.
   - About 14 of the 24 straddle cells have estimates of 0.15–0.35 with judge upper CIs of 0.24–0.36: true values near 0.25 that cannot resolve at any M.
   - Under rule (ii), some of the 67 first-run definite cells may turn inconclusive.
3. **More calibration inconclusives are possible.** SBC on 2,000 held-out objects has more power to detect small miscalibration than on 1,000 (limitation 2 below). This works against prediction 2.

### 3.6 Limitations stated in advance
1. **Selection.** Under rule (i), only inconclusive cells get a second chance. The main harm is **inflation of criterion (a)**, not a higher wrong-definite rate (0 wrong sentinel verdicts in 1,080 in the first run). Rule (ii) and the both-rules requirement (§3.3) are the guard.
2. **Untested scale; direction unknown.** The judges and the guess were validated at n_train = 5,000 and n_test = 1,000 (round 3). At 10,000 / 2,000:
   - the SBC χ² test has more power (stricter);
   - but the coverage band 0.86–0.94 is easier to meet for a truly calibrated judge (binomial SD at 0.9 falls from 0.0095 to 0.0067);
   - δ = 0.05 is fixed while CI half-widths shrink by about √2, so the widening is relatively larger.
   - The net effect on judge calibration is unknown.
3. **More training data changes what is measured, not only its precision.** The guess and judge contractions are estimator-based lower bounds and tend to rise with n_train. So straddle cells at 0.72–0.78 can turn ✓ partly because the regressor improves:
   - box push F mass, cylinder strike F μ_s, sphere push V c_ecc;
   - z_att push V/F and nudge, z_pin strike V.
   - M = 12,000 verdicts are therefore not comparable one-for-one with M = 6,000, and any movement is expected to be mostly upward. The guess remains a valid lower bound at any n.
4. **O-3 (§2.4) is unchanged by more data.** The cylinder-drop quadratic breakdown may recur; it only costs definite verdicts.
5. **Training rows overlap the first run.** The 6,000 first-run objects are part of the training set, so the re-run is not an independent replication of the first run. It is a larger-sample re-measurement.
   - The per-fit seeds equal the first run's.
   - Because `rng.normal(size=(n, 2))` fills row by row, the first 6,000 rows of s_pos and s_null are identical too; s_unull, s_mid and the sentinel noise differ.
   - So the re-roll of the sentinel gate is partly correlated with the first run, not independent.

### 3.7 Pipeline smoke test
On stand-in data (the first-run 6,000 rows duplicated to 12,000, in the scratch folder, numbers meaningless because rows repeat), 2 fits (A K sphere push V; R push V z_att) ran through all three methods, the merge, `hp02` and the report writer with no errors. It found and fixed one bug before freezing: relation fits are keyed by variable. After review 6, the smoke test was repeated with both rules, the data checks and the guess-change column; it ran without errors.

### 3.8 Independent pre-freeze review (checkpoint 1), 2026-12-20 (review 6)
A fresh reviewer, who saw only the files, recomputed the selection: 26 fits, 47 cells (straddle 24, calibration 19, near-threshold 3, joint possible 1); 114 HP0-2 cells in those fits, 67 definite. It checked that the code does what §3 says: keys, worker patching under spawn, every `N_TEST` and `WORK` use, split, merge and extension merge.

| # | Severity | Finding | Handling |
|---|---|---|---|
| 1 | Major | Replacement rule (i) favours passing (a one-sided re-roll) and was chosen after first results | Rule (ii) added; (a) and (b) pass only under both; disclosure in §3.3; logged with D-144 |
| 2 | Major | More training data raises estimator-based contraction; verdicts not one-for-one comparable | Limitation 3; first-run vs re-run guess reported per cell |
| 3 | Major | "More conservative" not shown: the coverage band gets easier; straddle cells near 0.25 cannot resolve | Limitation 2 reworded to "direction unknown"; prediction 2 revised |
| 4 | Major | Limitation 1 understated: the main harm is inflation of (a) | Limitation 1 rewritten |
| 5 | Minor | Consistency check mixes HP0-2 and supplementary cells; no (a) under full re-scoring | Counted separately; rule (ii) reports (a) |
| 6 | Minor | Error and restart policy unspecified | Policy added in §3.2 |
| 7 | Minor | Freeze and data checks missing | `data_checks` (row identity asserted, abort rates); freeze §3.9 |
| 8 | Minor | `_CACHE` cleared on every fit (slow, harmless) | Patch only when needed |
| 9 | Minor | Seeds equal to the first run; sentinel draws partly identical | Added to limitation 5 |
| 10 | Minor | Say plainly that HP0-2 overall will fail regardless | Prediction 0 |
| 11 | Minor | D-139 figures are first-run only | Stated in the results file header |

### 3.9 Freeze
Frozen 2026-12-20, before any 12,000-object data was analysed (the extension was still simulating). SHA-256 of `scripts/p0_e0b_v2_m12.py`, `scripts/p0_e0b_v2_extend.py`, the frozen §1 code (`p0_e0b_v2_analyse.py`, `p0_e0b_analyse.py`, `p0_e0b_simulate.py`, `src/gt/analysis/{estimators,guess,e0b,noise}.py`), the first-run results JSON and **this whole report file as of this freeze** (§1–§3.10) is recorded in `reports/p0/_work/e0b_v2_m12_freeze.txt`. Re-run results will be appended after §3.10 under a new top-level heading. To verify, hash the text before that heading.

### 3.10 Deviations
*None yet.*

## 4. Re-run results (M = 12,000; run 2026-12-20 22:22–22:23)

> **Scope (S4).** These results describe what is learnable **in principle** in the simulator under the stated noise models, and validate the environment. They are **not** evidence that the Ground Truth model can learn these properties.

Full output: `reports/p0/identifiability_matrix_v2_m12_results.{md,json}`. Log: `reports/p0/_work/e0b_v2_m12_analysis.log` (78 fits, 0 errors).

### 4.1 Integrity (VERIFIED)
- **Extension:** 7 strata × 6,000 new objects, 0 errors, all features finite (`e0b_v2_m12/extend_summary.json`).
- **Data checks:** the first 6,000 rows of every file are identical to the first-run file (asserted). New-row abort rates match the first run within about 0.01 (e.g. sphere strike 0.058 → 0.051; R lift 0.505 → 0.501).
- **Freeze:** all 11 hashes in `e0b_v2_m12_freeze.txt` re-verified after the run. The report text before this section hashes to the frozen `b633497c…`.
- **Sentinels in the 20 continuous re-run fits:**
  - The hybrid verdicts on sentinels were all correct (80/80).
  - MDN passed its sentinels in 17/20 fits (10/20 in the same fits in the first run). ABC passed in 11/20 (15/20 before), so ABC got worse at the larger, unvalidated scale (limitation 2).
  - MDN's upper CI on s_mid fell below the truth in 7 of 20 fits (worst −0.024).
- **Reporting deviation D-v2-2:** the supplementary consistency line in the code counts all 59 supplementary cells, not only first-run definite ones as §3.3 says. Below it is restated as §3.3 specifies. §3.10 is inside the frozen text, so the deviation is logged here.

### 4.2 HP0-2 after the single re-run: **FAIL** (on (b) only)
| Criterion | Rule (i): 47 cells re-scored | Rule (ii): 114 cells re-scored | Decisive (both) |
|---|---|---|---|
| (a) ≥ 80% definite | 164 / 188 = **87.2%** PASS | 162 / 188 = **86.2%** PASS | **PASS** (not fragile) |
| (b) every variable identifiable or joint | FAIL (μ_r, μ_T, g) | FAIL (μ_r, μ_T, g) | **FAIL** |
| HP0-2 | FAIL | FAIL | **FAIL** |

- **Inconclusive reasons:** rule (i): straddle 12, calibration 8, near-threshold 4. Rule (ii): straddle 12, calibration 9, near-threshold 5.
- **The 47 first-run inconclusive cells:** 23 became definite: 10 ✗, 6 ✓, 6 ~ and 1 J. 24 stay inconclusive.
- **Consistency check (114 HP0-2 cells in re-run fits; 67 first-run definite):**
  - same 62;
  - definite ↔ inconclusive 2;
  - adjacent change 3, one of which is the O-6 cell (✗ → ~);
  - **contradictory (✓ or J ↔ ✗) 0**.
  - Supplementary cells that were definite in the first run (31): same 30, definite → inconclusive 1, adjacent 0, contradictory 0.
- **(a) counts definite verdicts, not correct ones.** O-6 shows that a definite ✗ can be wrong.
  - The (a) PASS is a correct application of the pre-registered rule.
  - It survives treating the K sphere drop V sentinel pass as a lucky re-roll: 157 (rule i) and 155 (rule ii) against 151 needed.
- **Attached is now identifiable** from push V and F (guess 0.83 and 0.82, lower CI 0.81 and 0.80; MDN calibrated 0.84 and 0.86). So (b) fails on **μ_r, μ_T and g** only.
  - The ✓ rests on the guess lower bound alone; it does not depend on excluding ABC. ABC's upper CIs (0.74 and 0.73) sit below the guess's lower bound, which is consistent with F-27.
  - The estimates rose (0.75 → 0.83, 0.72 → 0.82; limitation 3). Since the guess is a lower bound, the ✓ is still valid.
- **Pre-registered consequence** (§3.4, `19_…` §4): this was the single re-run, and the result is final for E0b v2. μ_T and g become **nuisance variables**, excluded from identification claims. μ_r is excluded for cylinder. For sphere it is **at least partial** (strike guess lower bound ≥ 0.32, O-6); whether it is identifiable is undetermined, because the judges appear biased low there.
- The owner decides separately whether to re-measure μ_T and g with wider priors (v1 §2.7).

### 4.3 Predictions (§3.5) against outcome
| # | Prediction | Outcome |
|---|---|---|
| 0 | HP0-2 overall FAIL almost regardless | **Held** |
| 1 | (b) still FAILS; attached may drop off the list | **Held:** fails on μ_r, μ_T and g; attached is now identifiable |
| 2 | (a) about a coin flip under (i), less likely under both (≈ 35–45%) | **Better than predicted:** PASS under both rules (87.2% / 86.2%). The ~11 cells I expected from the two sentinel-failed fits gave 7 (K sphere drop V passed its sentinels: 6 ✗ + 1 ~). K box lift F failed calibration again (both judges, 0/0). The other 16 had first-run reasons straddle 10, calibration 5 (other fits) and joint possible 1 |
| 3 | More calibration inconclusives possible | **Partly:** the net count fell (19 → 8, rule i), but 3 cells newly failed calibration: sphere strike V μ_r, G box lift F g, and cylinder strike F c_y (~ → calibration, rule ii) |

### 4.4 Observations (EXPLORATORY)
- **O-5 (estimates move upward, as warned in limitation 3).** The guess estimate rose in 38 of 47 re-run cells (median +0.034). So some resolved straddle cells reflect a better regressor, not only narrower CIs. Examples: z_att push V 0.75 → 0.83 and sphere strike F τ 0.71 → 0.77. Verdicts at M = 12,000 are therefore not one-for-one comparable with M = 6,000.
- **O-6 (a first-run "not identifiable" verdict was very likely wrong).** K sphere strike F μ_r:
  - **First run:** ✗ (guess 0.16 [0.10, 0.21]; MDN and ABC both calibrated, upper CIs about 0.23–0.24).
  - **Re-run:** guess **0.36 [0.32, 0.40]**. The guess is a lower bound, so the true contraction is very likely ≥ 0.32, which is partial. The re-run judges are still low (0.23 [0.17, 0.29]), below the guess's lower CI.
  - **This is an HP0-2 cell.** It is one of the 3 "adjacent change" cells (✗ ↔ ~ is not "contradictory" by the §3.3 definition), and rule (ii) re-scores it. (a) is unaffected, since it is definite either way. It is the clearest case where a first-run definite HP0-2 verdict was likely wrong.
  - It shows that **"not identifiable" verdicts can be wrong when both the guess and the judges under-learn.** Calibrated judges can be biased low (cf. F-26). The round-3 validation (0 wrong in 351) did not cover this failure mode at E0b scale.
  - **Same pattern elsewhere:**
    - K cylinder strike F c_y (~ → inconclusive): guess 0.42 [0.39, 0.46] but MDN 0.14 and ABC 0.05.
    - The new ✗ for K box strike V c_y: guess 0.19 [0.15, 0.23], ABC upper CI 0.08 (below the guess's lower bound), theory partial.
  - **Consequence:** "not identifiable" verdicts, in §2 and in this re-run, are read as **"not shown identifiable at this sample size"**, especially where they disagree with theory.
    - 7 of the 10 new ✗ cells disagree with theory: box strike V c_y; sphere drop V μ_s, ζ and c_ecc; three log_g cells.
    - The sphere drop V and log_g cells have guesses near 0 at both sample sizes (lower risk). Box strike V c_y is the most doubtful.
- **O-7 (box lift F calibration).** Both judges failed calibration again in K box lift F (CoM). Its CoM cells stay inconclusive, although the guess shows CoM partial (0.62–0.63). The failure persists at M = 12,000; the two runs are not independent (limitation 5), so this is not proof that the failure is structural.

### 4.5 Updated summary of E0b v2 (in principle, in the simulator, expected noise)
- **Identifiable:**
  - mass (lift, drop; push for all three shapes, O-1 caveat);
  - stiffness τ (press);
  - pinned (push, lift, nudge, strike V);
  - attached (push);
  - μ_s for box and cylinder (with a mass primitive);
  - sphere eccentricity (push).
- **Partly learnable:**
  - CoM from lift (box and cylinder; verdicts partly inconclusive);
  - sphere μ_s; sphere μ_r at least partial;
  - ζ only through a τ-dominated joint.
- **Not shown identifiable (nuisance variables):** μ_T, g, cylinder μ_r.
- **All "not identifiable" verdicts mean "not shown at this sample size"** (O-6). They are not proof of non-identifiability.
- **HP0-2:** coverage (a) PASS after the pre-registered re-run; (b) FAIL; overall **FAIL**, per the pre-registered rules.
- D-143 (orientation observable) still applies to every CoM statement.

### 4.6 Independent results review (checkpoint 2), 2026-12-20 (review 7)
A fresh reviewer, who saw only the files, recomputed the numbers. It confirmed the freeze hash, both rules' HP0-2 counts and reasons, (b), the 23/24 split, the consistency counts, the guess changes, the 16-cell breakdown, O-5 to O-7 and the abort rates. It also confirmed the code matches §3.3.

| # | Severity | Finding | Handling |
|---|---|---|---|
| 1 | Major | O-6 cell wrongly said to be outside the HP0-2 set | Corrected: it is an HP0-2 adjacent-change cell |
| 2 | Major | New ✗ verdicts presented without the O-6 caveat; box strike V c_y has the same profile; (a) counts definite verdicts, not correct ones | Caveat in O-6, §4.2 and §4.5; box strike V c_y named; (a) robustness margin given |
| 3 | Major | "Sphere μ_r partial at best" contradicts O-6 | Now "at least partial; identifiable undetermined" |
| 4 | Major | Re-run sentinel performance omitted (ABC 11/20, down from 15/20) | Added to §4.1 |
| 5 | Minor | Supplementary consistency line mislabelled against §3.3 | Restated as §3.3 specifies; deviation D-v2-2 logged in §4.1 |
| 6 | Minor | Prediction 3 overstated as "did not happen" | Now "partly"; 3 new calibration failures named |
| 7 | Minor | O-7 "not a sample-size effect" overclaims | Reworded |
| 8 | Minor | Cylinder strike F c_y shows the O-6 pattern | Added to O-6 |
| 9 | Minor | Attached ✓ does not depend on excluding ABC | Sentence added |
| 10 | Minor | Findings and decision logs not updated | F-33 to F-35, D-144 outcome and D-146 added |

## Post-freeze addendum (2026-12-21)
Re-scored under the D-151 joint rule (D-152): see `reports/p0/d151_addendum.md`. Frozen text and pre-registered outcomes above are unchanged.
