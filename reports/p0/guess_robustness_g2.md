# E0b-G2: robust guess with a sample-ideal sentinel gate (D-149 option E)

> **Scope (S4).** This study measures whether hidden properties are identifiable **in principle**, in the simulator, from the stated summaries and noise model. It is not evidence that any learned model will learn them.

**Status:** pre-registration frozen 2026-12-21 05:37 (§1.9); results 05:45 (§2). Outcome: **DO NOT ADOPT** (K3).

## 1. Pre-registration

### 1.1 Why this study
- **E0b-G** (`guess_robustness.md`) validated `GuessTest(robust=True)` and **FAILED** on G3b. One fit's null-sentinel guess went from −0.096 to −0.124, beyond a gate of ±0.10 around the *population* value 0. It also left a "residual null bias" of about −0.1 in several box force fits (F-42). The owner chose option E: investigate, then re-test (D-149).
- **Investigation (exploratory; disclosed). F-42 is a flaw of the gate, not of the guess.**
  - The four sentinels are drawn per fit from a seed fixed by the fit's key (`"v2|" + key`), so **the same draw recurs in every condition and in every study with the same row count**.
  - On a finite test set, the best achievable c differs from the population value. For s_null the Bayes predictor is 0, so its c on the test rows is 1 − mean(s²), with SD ≈ √(2/2,000) ≈ 0.03.
  - **(d)** On the **old** E0b-T T0 draws (frozen E0b-T default guesses):
    - the ideal c of s_null ranges from −0.092 (box lift F) to +0.072;
    - the guess tracks it (correlation 0.77; mean guess − ideal −0.013);
    - examples: box lift F ideal −0.092, guess −0.094; T0 P box strike+drop F ideal −0.080, guess −0.104.

    The ideal depends only on the sentinel draw and the test rows, and both are identical across conditions. So the ideal of the E0b-G G3b-failing fit (T1 P box strike+drop F) is exactly −0.080, and its E0b-G gaps were −0.015 (default) and **−0.043 (robust)** (−0.01546 and −0.04336). This was seen before the criteria below were set.
- **(a) Development (E0b v2 data:** 6,000 objects per shape, n_test 1,000, different objects from E0b-T). The sentinel draws are **not** fully independent of E0b-T: `default_rng` fills rows in order, so E0b v2's sentinel values equal E0b-T's first 6,000 rows (E0b-T training rows). G2 redraws all sentinels, so this does not reach the validation. Guess minus the sample-ideal c over all 60 configurations, both settings:

  | Sentinel | default mean / sd / min | robust mean / sd / min |
  |---|---|---|
  | s_pos | −0.001 / 0.001 / −0.008 | −0.001 / 0.001 / −0.008 |
  | s_null | −0.008 / 0.007 / −0.039 | −0.007 / 0.005 / −0.027 |
  | s_unull | −0.007 / 0.005 / −0.018 | −0.007 / 0.005 / −0.017 |
  | s_mid | −0.013 / 0.003 / −0.022 | −0.012 / 0.003 / −0.022 |

  The worst fit is cylinder drop F under the default (−0.039). **E0b v2 shows no catastrophic failure or clamp-heavy fit, so it says little about the regime K2 tests** (review 14, finding 1).
- **(c) Recount of E0b-G on the old E0b-T draws against the sample-ideal c** (already-seen data; computed before the criteria below were set, review 14 findings 1–2):

  | | Catastrophic (> 0.10 below ideal) | Gate failures (> 0.05 below ideal) | Healthy fits: worst gap mean / sd / min |
  |---|---|---|---|
  | default | 14 fits in **5 configurations** (box drop F, box drop V, P box drop+press, push+drop, strike+drop) | 16 fits, same 5 configurations | −0.015 / 0.007 / −0.091 |
  | robust | 0 | 0 | −0.015 / 0.006 / **−0.043** |

  This grounds K1 and shows the tolerance has little slack in the target regime. Robust's worst gap there is −0.043, only 0.007 inside the 0.05 tolerance, so the tolerance is **not** conservative. The risk is accepted openly: 0.05 is kept as set from development, not widened after seeing this.
- **(b) Input transforms do not change it.** E0b v2 box lift F, s_null: default −0.097, robust −0.097, winsorising 0.5% −0.097 and 0.1% −0.097, rank-normal −0.099, asinh −0.097.
- **Reproducible:** (a)–(d) above come from `scripts/p0_guess_robust_g2_dev.py` → `reports/p0/guess_robustness_g2_dev.json`, both frozen (§1.9). The recount applies the frozen gate (both tolerances; /code-review finding).
- **No result with the fresh draws (§1.3) has been computed.** A one-fit smoke test with the *original* draws checked the integrity path.

### 1.2 The change
- **`src/gt/analysis/sentinels.py` (new):**
  - `ideal_c` gives the c the Bayes posterior mean reaches on the given test rows:
    - s_pos: y/(1 + σ²);
    - s_null, s_unull: 0;
    - s_mid: the posterior mean under U(−1, 1) prior, by a 2,001-point grid.
  - `sentinels_ok` passes a fit if every sentinel guess lies in **[ideal − 0.05, ideal + 0.03]**. The 0.05 is above the worst development gap (−0.039) and about 7 SD of the development s_null gap; in the target regime the slack is smaller (§1.1). The +0.03 allows sampling noise above the ideal: a lower bound can exceed it only by chance, and the development maximum was +0.004.
  - Tested in `tests/analysis/test_sentinels.py`:
    - the ideal converges to the population values;
    - it tracks a wide sample;
    - the gate edges work (the upper tolerance is exercised on s_pos only);
    - the grid posterior mean for s_mid matches the closed form within 1e-3.
- **`GuessTest(robust=...)` is unchanged since E0b-G** (`guess.py` SHA-256 `bb6fe491…`, as in the E0b-G freeze). E0b-G's validity results therefore carry over, although that study's overall outcome was FAIL (on G3b only):
  - G1a: H1 37/37;
  - G1b: heavy-tailed known answer;
  - G2: 0 wrong definite verdicts in 370.

  That includes the categorical ridge2 clip (E0b-G §1.10). Whether it is kept and documented or removed is still an open owner choice (D-149; PROPOSED: keep it, as tested).

### 1.3 Design
- **Data:** every E0b-T guess fit (4 conditions × 60 configurations = 240), with the same data, train/test split (n_test 2,000) and guess seeds as E0b-T.
- **Fresh sentinels:** the four sentinels and their two observed columns are **redrawn** from seed `"g2|" + key`. That gives new draws, independent of every earlier study. The script asserts that the real columns are untouched.
- **Fits:** each fit is run with `robust=False` and `robust=True`, and the sample-ideal c of the four sentinels is computed on its test rows.
- **Units (review 14 finding 3):** `A.key` has no condition, and T is identical across T0/T0n/T1/T2. So the 240 fits share **60 sentinel draws and test sets**, one per configuration. K1 and K2 count configurations; fits are listed descriptively.
- **Real variables:** the MLP is multi-output (shared hidden layers, early stopping on the total validation loss). Redrawing the sentinels therefore also changes the real-variable guesses slightly, so K3 compares robust with default on the same G2 data, not with E0b-T.
- **Integrity run:** every fit is also run with the **original** sentinels (no redraw). The default must reproduce the frozen E0b-T guess results exactly, and the robust the E0b-G robust results (`_work/guess_robust/raw.pkl`), both including cluster pairs.
- **Script:** `scripts/p0_guess_robust_g2.py`. Raw results go to `_work/guess_robust_g2/raw.pkl`; outputs are `guess_robustness_g2_results.{md,json}`.

### 1.4 Criteria
A sentinel guess is **catastrophic** if it lies more than 0.10 below its sample-ideal c. That is twice the gate tolerance and about 2.5× the worst development gap.
- **K1, positive control:** under `robust=False`, at least **2 configurations** (of 60) have a catastrophic sentinel in some condition.
  - The outlier rows in the real features recur, but a sentinel's ridge2 coefficients are fitted to its own draw. So the size of each extrapolation, and whether ridge2 is chosen at all, change with a fresh draw (review 14 finding 2).
  - On the old draws, 5 configurations were catastrophic. The threshold of 2 is set below that to allow for this.
  - If K1 fails, the study cannot show a repair, and the outcome is **NOT INFORMATIVE**.
- **K2, repair:** under `robust=True`, **0** fits have a catastrophic sentinel, and at most **1 configuration** has any fit failing `sentinels_ok`.
- **K3, no harm:** E0b-G's G4 rule, robust against default on these fits:
  - Δ (point estimate) ≥ −0.02 in ≥ 98% of real variable-fits;
  - no guess-side certificate (IDENT, or JOINT via the cluster pair with loadings ≥ 0.3) lost, where "lost" means neither route certifies under robust **and** the best lower CI fell by more than 0.01.
- **Outcome:**
  - **INVALID** if the integrity run shows any mismatch. Nothing else is read; the cause is reported, and the owner decides;
  - **NOT INFORMATIVE** if K1 fails;
  - **ADOPT** if K1, K2 and K3 pass;
  - **DO NOT ADOPT** otherwise, naming the failing criterion.
- **Descriptive:**
  - default gate failures;
  - the healthy-fit gap distribution under both settings;
  - all fits failing either way;
  - certificate flips;
  - the largest Δ.

### 1.5 Predictions (ESTIMATE)
- **Integrity passes.**
- **K1 passes.** About 3–5 configurations, among the 5 above; the size of each failure will differ with the draw.
- **K2 passes, but less surely** (ESTIMATE ~75%): 0 catastrophic; 0–1 gate-failure configurations. The robust worst gap of −0.043 on the old draws leaves little slack.
- **K3 passes.** As in E0b-G (max |Δ| 0.019, no certificates lost); the sentinels' redraw barely affects real variables.
- **Healthy-fit worst gaps** (healthy = the setting's own worst gap ≥ −0.10, as in (c)): mean about −0.01 to −0.02 in both settings; robust minimum above −0.05; the default minimum likely below −0.05 (as on the old draws, −0.091).

### 1.6 What follows (PROPOSED; owner decides)
- **ADOPT:** from E0c onward, the guess runs with `robust=True`, and fits must pass `sentinels_ok` (sample-ideal); a failing fit's guess-based verdicts are demoted to inconclusive. This **supersedes E0b-G's pre-registered "not adopted" consequence**, as D-149 option E allows, and is logged as such. E0b v2 and E0b-T stay as frozen. Their verdicts did not change under the robust guess (E0b-G §2.3, descriptive).
- **DO NOT ADOPT or NOT INFORMATIVE:** the owner decides; the sample-ideal gate alone could still be adopted with the default guess.

### 1.7 Limitations
- The gate is validated only for these four sentinel types and this sentinel model (σ = 0.30).
- The tolerances come from one development set, E0b v2 (n_test 1,000), which has no clamp-heavy fits. In the target regime the slack is small (robust −0.043 on the old draws; §1.1).
- K1/K2 test the sentinels, which have their own columns. As E0b-G §1.7 noted, this shows that nuisance outliers no longer wreck other coordinates, not that real variables reading heavy-tailed features are estimated well (F-39 drop τ is still open).
- The E0b-T data, though not the fresh sentinels, were already used in E0b-G.
- **The gate is validated only at these sizes** (n_train 10,000, n_test 2,000) and in this feature regime. Its tolerance depends on n_train, n_test and the features, so E0c must check it at its own sizes, e.g. with the sentinel recount used here (review 14 finding 12).

### 1.8 Independent pre-freeze review (`CLAUDE.md` checkpoint 1), 2026-12-21 (review 14)
A fresh subagent saw only the files. It confirmed:
- the sample-ideal c for all four sentinels, including the normalisation and the s_mid grid (max error 4.8e-4 against the closed form);
- that prior and robust clipping cannot push the guess below the ideal;
- that `data_g2` mirrors `data_for`;
- that `run_one` reproduces the E0b-T guess call;
- that `guess.py` is unchanged.

It raised 4 MAJOR and 9 MINOR findings, no BLOCKER. All were accepted:

| # | Severity | Finding | Handling |
|---|---|---|---|
| 1 | MAJOR | "Tolerance conservative" contradicted by seen data (robust −0.043 in the target regime) | Claim removed; old-draw recount disclosed (robust worst −0.043); risk accepted openly; K2 prediction revised (§1.1, §1.5, §1.7) |
| 2 | MAJOR | K1 premise false (a sentinel's extrapolation depends on its draw); prediction unsupported | Premise corrected; K1 grounded in the recount (5 configurations); prediction 3–5 configurations |
| 3 | MAJOR | 240 fits are 60 draws | K1, K2 count configurations; per-configuration listing (§1.3, §1.4) |
| 4 | MAJOR | No integrity check | Original-sentinel run of every fit must reproduce E0b-T (default) and E0b-G (robust) exactly; else INVALID. MLP multi-output stated |
| 5 | MINOR | Development draws share E0b-T's first 6,000 sentinel rows | Reworded (§1.1) |
| 6 | MINOR | Development not reproducible | `scripts/p0_guess_robust_g2_dev.py` → `guess_robustness_g2_dev.json`, frozen |
| 7 | MINOR | Categorical clip stated as decided | Labelled an open owner choice (PROPOSED) |
| 8 | MINOR | ADOPT override of E0b-G not stated; hash not cited | Stated; hash cited (§1.2, §1.6) |
| 9 | MINOR | Freeze list incomplete | Added: gt/lab modules, 1fbbf4f copy, E0b-G results and raw, development script and output |
| 10 | MINOR | s_mid ideal not independently tested | Closed-form test added |
| 11 | MINOR | "Not computed separately" understated | Exact −0.080 stated |
| 12 | MINOR | E0c sizes not covered | Limitation added |
| 13 | MINOR | Robustness of the script | No change needed; the smoke test used the original draws only (disclosed) |

**Second pre-freeze review (review 15), 2026-12-21.** It checked the fixes by running the integrity function on synthetic input (a perturbed pair is flagged) and confirmed all 35 freeze paths exist. No BLOCKER or MAJOR; 8 MINOR, all accepted:

| # | Finding | Handling |
|---|---|---|
| 1 | Healthy-fit prediction contradicted for the default; dev and main defined "healthy" differently | Prediction per setting; both scripts use the setting's own worst gap |
| 2 | Investigation numbers not reproducible; (a)–(c) labels missing | (d) added to the dev script and re-run (values unchanged); labels added |
| 3 | −0.044 vs −0.043 | −0.043 (−0.04336) everywhere |
| 4 | Duplicated transforms bullet | Removed |
| 5 | Stale raw results could be analysed; non-study output at official paths | raw.pkl stores study flag, prereg and script SHA, checked on load; non-study output goes to `_work/`; script SHA in meta |
| 6 | `np.bool_` leak in JSON | Wrapped in `bool` |
| 7 | Integrity compares less than it could | Also compares `chosen`; asserts 240 fits and identical key sets |
| 8 | INVALID output still shows criteria | INVALID writes only the mismatches |

### 1.9 Freeze
Frozen 2026-12-21 05:37, after reviews 14 and 15 and /code-review: 1 finding, that the development recount must apply the full gate. Fixed before the freeze, and the recount numbers did not change. PREREG§1 SHA-256 `f44c6b7fb6e05179…`; 35 files hashed in `reports/p0/_work/guess_robustness_g2_freeze.txt`; the script checks the freeze before and after the run.

### 1.10 Deviations
None during the run.

**Erratum (found 2026-12-21 by review 17 of the next study, E0b-J):**
- The development data in §1.1 (a) and (b) were **not E0b v2**. `scripts/p0_guess_robust_g2_dev.py` imports `p0_e0b_timing_analyse`, which imports `p0_e0b_v2_m12`. That import re-points the analysis modules at the **M = 12,000 re-run data**, with 10,000 train and 2,000 test rows, not 1,000.
- The M12 objects differ from E0b-T's, but their **sentinel draws are identical** to E0b-T's old draws (same key, same 12,000 rows).
- So the development table and the 0.05 tolerance were set on the **same sentinel draws** as the old E0b-T draws. The (c) recount used them too, and it is correctly described.
- **The validation is unaffected.** It used fresh "g2|" draws, and the outcome (DO NOT ADOPT, K3) stands.
- The §1.1 sentences "E0b v2 data … n_test 1,000" and "E0b v2's sentinel values equal E0b-T's first 6,000 rows" are wrong. They are left in the hashed §1, corrected here.

## 2. Results (run 2026-12-21 05:38–05:45, 7.7 min)

Generated tables: `guess_robustness_g2_results.{md,json}`. Raw results: `_work/guess_robust_g2/raw.pkl`. The freeze was checked before and after the run.

### 2.1 Pre-registered outcome: **DO NOT ADOPT** (K3 fails)

| Criterion | Result | Pass |
|---|---|---|
| Integrity (original sentinels reproduce E0b-T default and E0b-G robust exactly, including pairs and `chosen`) | 0 mismatches in 240 fits | yes |
| K1 positive control (≥ 2 configurations catastrophic under the default) | 5 configurations, 12 fits | yes |
| K2 repair (robust: 0 catastrophic, ≤ 1 configuration with gate failures) | 0 catastrophic; 0 gate failures in 240 fits | yes |
| K3 no harm (Δ ≥ −0.02 in ≥ 98%; no certificate lost) | 1,919 of 1,920 (99.95%); **1 certificate lost** of 347 | **no** |

The outcome follows the pre-registered rule. Nothing below changes it.

### 2.2 What the numbers show (descriptive)

**Repair (K1/K2).**
- Under the default, 13 of 240 fits fail the sample-ideal gate. By condition that is T0 3, T0n 4, T1 2 and T2 4.
- 12 of the 13 are catastrophic. The other one is T1 P box push+drop F, s_null at −0.087.
- All 13 are in the same 5 box-drop configurations as on the old draws. Sentinel guesses fall up to 1.79 below their ideal (T2 box drop F s_null).
- Under robust, all 240 fits pass the gate. The worst gap is −0.036 (T2 box drop F s_null), 0.014 inside the tolerance.
- Worst gap among fits that are not catastrophic:
  - default (n = 228): mean −0.015, sd 0.007, min −0.087; 1 of the 228 fails the gate;
  - robust (n = 240): mean −0.014, sd 0.004, min −0.036.

**No harm (K3).**
- Real variables: 1,919 of 1,920 variable-fits have Δ ≥ −0.02. The exception is T1 P box lift+drop F log_μ_T, which went from 0.009 to −0.012 (Δ −0.021), both near 0. The largest |Δ| is 0.022.
- **The single lost certificate** is T1 P cylinder drop+press F ζ. It maps onto a real verdict: in frozen E0b-T this cell is *joint only*. Theory gives no reference here (none), so neither verdict can be called correct.
- **Why it was lost.** The certificate runs through the (ζ, log_τ) cluster pair. The pair's lower CI barely moved, 0.983 default against 0.973 robust, but ζ's loading in the pair fell from 0.313 to 0.298, under the 0.3 cut-off.
  - The rule scores that as lost: no route certifies, and the best lower CI fell by 0.73 (> 0.01).
  - No other certificate changed in either direction.
- **ζ loading in this cell, every fit:**

  | Condition | Frozen E0b-T default (original draws) | Original draws, robust | G2 draws, default | G2 draws, robust | Frozen E0b-T verdict |
  |---|---|---|---|---|---|
  | T0 | 0.295 mlp | 0.295 mlp | 0.296 mlp | 0.296 mlp | inconclusive |
  | T0n | 0.304 mlp | 0.305 mlp | 0.297 mlp | 0.297 mlp | joint only |
  | T1 | 0.313 ridge2 | 0.312 ridge2 | 0.313 ridge2 | **0.298 mlp** | joint only |
  | T2 | 0.310 ridge2 | 0.310 ridge2 | **0.298 mlp** | 0.298 mlp | joint only |

  Across these 16 fits, ridge2 always loads 0.310–0.313, and mlp loads 0.295–0.305. The flip **coincides with** a switch of the selected predictor.
- **Post hoc (descriptive, not a criterion): the default alone flips this cell when only the sentinels are redrawn.** With the G2 draws, the default loading falls below 0.3 in T0n (0.304 → 0.297) and T2 (0.310 → 0.298). Two frozen *joint-only* verdicts would therefore not certify. On G2 data the robust T1 value matches the other three conditions, and the default T1 certificate is the odd one out.
- **Interpretation, not a measured fact:** this is a loss of a certificate, not of information about ζ.
  - ζ's loading barely moved (0.313 → 0.298), and its own marginal c rose (0.271 → 0.291).
  - The pair c (about 0.97) is dominated by log_τ (loading 0.95; log_τ alone has c 0.906). It therefore says little about ζ by itself.
- **The wider knife-edge.** In frozen E0b-T, 15 certifying-size pairs have ζ's loading in [0.28, 0.32], with values 0.295–0.320; only 1 of them is below 0.3. Flips were shown only for this cylinder drop+press cell. The other 14 (strike+press, lift+press, sphere, box) were not tested.

### 2.3 Predictions (§1.5) against results

| Prediction | Result |
|---|---|
| Integrity passes | correct |
| K1: 3–5 configurations, among the 5 | correct (5, the same 5) |
| K2 passes (ESTIMATE ~75%) | correct (0 gate failures) |
| K3 passes, as in E0b-G | **wrong** (1 knife-edge certificate lost) |
| Healthy gaps: mean −0.01 to −0.02; robust min above −0.05; default min likely below −0.05 | correct (−0.015 / −0.014; −0.036; −0.087) |

### 2.4 Findings
- **F-42 (revised).** Most of the "residual null bias" was an artefact of the gate. Fixed sentinel draws were compared with the population value, but the achievable c on 2,000 test rows varies (s_null: SD about 0.03; −0.092 to +0.072 on the old draws). Against the sample-ideal c, non-catastrophic fits sit at about −0.015 on average under both settings. This fully explains robust's residuals. The default still shows real failures, 12 catastrophic and 1 at −0.087.
- **F-43.** On fresh sentinel draws, `robust=True` removes every catastrophic sentinel failure: 240 of 240 fits pass the sample-ideal gate. The default fails 13 fits in 5 box-drop configurations, 12 of them catastrophic, and 1 of its 228 non-catastrophic fits.
  - The gate flags every sentinel failure found here. That holds by construction for catastrophic ones, since both use the gap to the ideal.
  - It is **not** validated as a signal that real variables are unreliable, and **not** at E0c sizes.
- **F-44.** JOINT certificates through ζ in P cylinder drop+press F depend on a 0.3 loading cut-off that ζ straddles: mlp loads 0.295–0.305, ridge2 0.310–0.313.
  - A sentinel redraw alone flips 2 frozen E0b-T joint-only verdicts under the default guess (post hoc), and robust flips one more (T1, the K3 failure).
  - 14 other E0b-T ζ pairs sit within 0.02 of the cut-off but were not shown to flip. This is a fragility of the D-142 loading rule, not specific to robust.

### 2.5 Options (PROPOSED; owner decides, D-150)
| Option | What it means | For | Against |
|---|---|---|---|
| A | Keep the default guess, and add the sample-ideal gate from E0c | No study rule broken. The gate flags all sentinel failures here and passes 240/240 robust and 227/228 non-catastrophic default fits | Gate not validated as a signal for real variables or at E0c sizes. The default's box-drop failures demote verdicts in those fits (13 of 240 here) |
| B | Pre-register a fix of the loading knife-edge (e.g. a margin or band around 0.3, or a loading CI), then re-test robust with it | Addresses F-44, which affects the default too | Changes the D-142 hybrid rule, which round 3 validated, so it needs that validation again. Could change frozen E0b v2 / E0b-T verdicts (49 ζ certifying pairs, 15 near 0.3). Another round before E0c |
| C | Accept DO NOT ADOPT as final for robust, and run E0c with the default guess and no gate (as E0b-T) | Fastest | Leaves the known box-drop failures unflagged. **Would reverse approved D-148(4)** (close the guess sentinel blind spot first), so it needs an explicit owner decision |
| D | Keep D-142 unchanged and re-test robust alone on another fresh draw | No rule change | Still faces the knife-edge: another draw may or may not flip, so the result depends on chance |

The rules do not allow adopting robust on the strength of this run, because K3 failed as registered.

### 2.6 Independent results review (`CLAUDE.md` checkpoint 2), 2026-12-21 (review 16)
A fresh subagent saw only the files. It reproduced every number from the raw results and confirmed the outcome was applied as registered, with no criteria bent. It raised 5 MAJOR and 10 MINOR findings, no BLOCKER. All were accepted:

| # | Severity | Finding | Handling |
|---|---|---|---|
| 1 | MAJOR | ζ loadings picked selectively, sources mixed | Full 4 × 4 table with predictor and verdict (§2.2) |
| 2 | MAJOR | Strongest knife-edge evidence missing: the default alone flips 2 frozen verdicts on a sentinel redraw | Reported, labelled post hoc (§2.2, F-44) |
| 3 | MAJOR | Option C conflicts with approved D-148(4) | Stated under Against |
| 4 | MAJOR | "Gate validated (5/5)" circular | Reworded; limits stated (option A, F-43) |
| 5 | MAJOR | Option B omits the cost of revalidating D-142; option D missing | Added |
| 6 | MINOR | "Not a loss of information" stated as fact | Labelled interpretation, with the supporting facts |
| 7 | MINOR | Predictor switch is an association | "Coincides with", with the 16-fit ranges |
| 8 | MINOR | F-44 generalised | Narrowed to this cell; range and counts stated |
| 9 | MINOR | F-42 overstated for the default | Restricted; SD and range given |
| 10 | MINOR | Default 1/228 non-catastrophic gate failure | Stated |
| 11 | MINOR | Per-condition counts and n missing | Added |
| 12 | MINOR | Lost certificate is a real verdict; theory none | Stated |
| 13 | MINOR | 99.9 vs 99.95%; "0.253 > 0.01" wording | 1,919/1,920 (99.95%); "fell by 0.73" |
| 14 | MINOR | Stale status lines | Updated (outside the hashed §1) |
| 15 | MINOR | §2.6 empty | This table |
