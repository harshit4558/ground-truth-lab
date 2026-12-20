# E0b: Identifiability matrix (HP0-2)

> **Scope (S4).** These results describe what is learnable **in principle** in the simulator, under the stated noise model and observation summaries. They validate the environment. They are **not** evidence that the Ground Truth model can learn these properties: no model exists yet.

Method: `docs/planning/18_…` §3 (D-136), with the estimator rule fixed by E0b-0 and D-139. Code: `src/gt/analysis/e0b.py`, `scripts/p0_e0b_simulate.py`, `scripts/p0_e0b_analyse.py`. Tests: `tests/analysis/test_e0b.py`.

## 1. Pre-registration

**Written 2026-12-18, before any estimator was run on E0b data.**
- The simulation design was frozen in code at 01:31 IST on 2026-12-18. SHA-256 hashes of every design file are in `reports/p0/_work/e0b/design_freeze.txt`.
- The main simulation started immediately afterwards. It only generates summaries; nothing is estimated from them until this section and the analysis script are complete.
- The analysis script's hash is recorded with the results (§2). Any change after that point is logged in §1.12 as a deviation.

### 1.1 Question
For each hidden variable in `18_…` §1 and each implemented primitive, the study asks two things:
- Can the variable be identified, in principle, from that primitive's observations under the stated noise model?
- Does the measured verdict agree with the theory table (`18_…` §2)?

HP0-2 (`19_…` §4) is decided at the **expected** noise level. The other two levels are reported.

### 1.2 Scenes, priors and nuisances
**E0b-A (object and environment properties).**
- One object near the table centre, at placement U(±3 cm)², with random yaw (none for spheres).
- Initial-condition jitter as in the noise model.
- Stratified by shape class: box, cylinder (upright) and sphere. Each stratum is a separate study.

**Conditions.**
- **K**: g known (= 1, the training distribution). This is the primary condition for every column except g.
- **G**: g varies. This condition is used for the g column and also reported for every other column.

**Prior.** Each coordinate is independent and uniform in the coordinate shown. Positive scale properties are estimated in log coordinates, so products such as μ·m·g become linear combinations.

| Coordinate | Range | Theory column | Notes |
|---|---|---|---|
| log m | m ∈ [0.05, 1.5] kg | m | |
| log μ_s | μ_s ∈ [0.1, 0.8] | μ_s | **Object–table friction is μ_s·μ_T** (`builder.pair_params`): a structural product |
| log μ_r | [2e-4, 2e-3] m | μ_r | cylinder and sphere only. Boxes use a fixed 1e-4 (as in the generator) |
| ζ (contact damping ratio) | [0.6, 1.0] | e | The D-133 range. Maps to restitution ≈ 0–0.18; the mapping is calibrated in E0a |
| log τ (contact time constant) | [0.01, 0.05] s | k | Compliance. Shares the contact model with ζ |
| c_x, c_y | ±0.4 × feasible half-extent (body frame) | c | box and cylinder |
| c_z | same | – | supplementary |
| c_ecc | [0, 0.4] | c | sphere: eccentricity only (F-08) |
| log μ_T | [0.8, 1.2] | μ_T | |
| log g | [0.8, 1.2] | g | condition G only |

- **Nuisances:** object size (the generator's rule for the given shape; observable and given to the estimators as context), yaw, placement and jitter. Torsional friction is fixed.
- **This prior is deliberately not the generator's.** The generator ties mass and friction to appearance classes. Here every property is independent, so identifiability cannot be borrowed from appearance.
- **Contraction values depend on the prior and the coordinates.** They are reported in the coordinates above.

**E0b-R (relations).**
- The target obj0 is a box or a cylinder (p = 0.5 each). A box neighbour obj1 sits at a random angle, 2 mm beyond the two footprints.
- **Hidden:** z_att (obj0 welded to obj1) and z_pin (obj0 pinned to the world at a random point of its bottom face). They are independent Bernoulli(0.5) variables, so all four combinations occur.
- Every other property of both objects is a nuisance drawn from the condition-K prior. Both objects share μ_T.

### 1.3 Primitives, sensors, noise, sample sizes
- **Primitives (fixed parameters):**
  - push: 5 cm at 0.05 m/s.
  - strike: 0.5 m/s, 2 cm stroke, 1.5 s coast.
  - lift: 5 cm, 0.8 s hold.
  - drop: from 8 cm.
  - press: to 10 N, 0.5 s hold.
  - nudge pair (E0b-R only): 4 cm towards the neighbour.
- **Directions.** In E0b-A, push and strike go along +x. In E0b-R they go perpendicular to the obj0→obj1 line, and the nudge goes along it.
- **Shared samples.** All primitives run on the **same θ draws**, each on a fresh simulator: independent trials of the same object. This is what makes the set analysis (§1.8) possible.
- **Sensor configurations:**
  - **V** (vision only): object poses.
  - **F** (vision + wrist force + probe position): the theory table's "+ force" rows.
  - The probe position and the agent's own commands and events are known exactly (noise model, "Not modelled").
- **Noise:** the three levels of `reports/p0/noise_model.md`, unchanged: poses at 10 Hz, force at 100 Hz.
  - **Implementation detail the noise model does not specify:** each 100 Hz force sample is the **mean over its 10 ms window** (a box-car anti-aliasing filter, as a real F/T sensor low-passes before sampling).
  - *Reason:* point samples aliased the 10–20 ms strike contact spike and lost most of its impulse. This was found during engineering (§1.11), before any data.
- **Sample size:** M = 6,000 per stratum, the first 5,000 for training and the last 1,000 held out (the E0b-0 validated sizes).
  - Seeds are fixed per part and stratum (`scripts/p0_e0b_simulate.py`).
  - Samples whose simulation raises an exception are counted and reported, never silently dropped.
  - **Safety aborts are kept:** an abort is an observable outcome, and the abort indicator is part of every summary.

### 1.4 Observation summaries (fixed)
**Primary: hand-crafted, low-dimensional (8–28 features).** It is computed from noisy observations, the known commands and events, and observable geometry only.
- **Phases** come from the agent's own command stream and events, e.g. the 0.05 m/s push segment or the grip events.
- **Poses** are relative to the mean pre-action pose and expressed in the action frame.
- **Force** has a baseline subtracted: the mean over the first 0.3 s, while the probe is free.

| Primitive | Vision features | Additional F features |
|---|---|---|
| push / nudge | object (dx, dy, dyaw, tilt) at the end of the push and at rest | mean F (x, y, z) and sd F_x over the 2nd half of the push; mean F_x over the 1st half |
| strike | object (dx, dy) at 0.2, 0.4, 0.8 and 1.6 s after the withdrawal; final dyaw and tilt | impulse (x, y) over a rest-to-rest window; mean F_z and minimum F_x during the stroke |
| lift | object (dz, rx, ry) mean over the hold; final (dx, dy, dyaw) | mean F (x, y, z) over the hold, sd F_z over the hold, mean F_z while rising; probe height at grip minus the observed top |
| drop | height at release; heights at 0.1, 0.2, 0.3, 0.5 and 1.0 s after release (relative to rest); final (dx, dy, dyaw, tilt) | mean F_z over the pre-release hold and while raising |
| press | object (dz, rx, ry) mean over the hold; final (dx, dy, dyaw) | descent duration, mean F_z over the last 0.1 s and over [−0.3, −0.2] s of the descent, mean F_z over the hold, probe z drift over the hold |

- **Context** (every summary): object sizes and the abort indicator. In E0b-R it also has the target shape and the neighbour's sizes.
- **E0b-R neighbour features:** for every primitive, the neighbour's (dx, dy, dyaw, or dz while lifting) during and after the action.
- **No torque channel.** The noise model fixed before E0b excludes wrist torque. The theory cell "lift → c ✓ (tilt/torque)" assumed torque, so a disagreement there is a sensor-set finding (D-132), not a physics one.

**Sensitivity summary: generic.**
- **Input:** aligned 10 Hz trajectories from the active start, over 1.5–2.5 s depending on the primitive.
  - V: object (dx, dy, dz, rx, ry, rz) per frame.
  - F: V plus 0.1 s force means and probe displacement per frame.
- **Compression:** features standardised on the training split, then reduced to **16 PCA components** fitted on the training split. Context is appended.
- **Scope:** run at the expected noise level, condition K, E0b-A only.

**Information note.** A summary can only lose information. So a summary's contraction is a lower bound on what the full observation allows (law of total variance), and "not identifiable" means *not identifiable from this summary*. The sensitivity summary guards against hand-crafted features biasing results towards theory.

### 1.5 Estimators and in-situ sentinels
- **Estimators:** MDN and ABC-reg, **frozen as in E0b-0 round 2** (R2-a..d). Each fit is one joint posterior over all coordinates of the stratum plus two sentinels.
- **Sentinels, new in E0b:** E0b-0 validated the estimators only up to 3 θ dimensions and 9 summary dimensions. E0b uses up to 12 θ and 28 summary dimensions. Two synthetic variables are therefore appended to every continuous fit:
  - **s_pos** ~ N(0, 1), observed as one extra summary feature s_pos + N(0, 0.3²). Known contraction **0.917**, known verdict identifiable.
  - **s_null** ~ N(0, 1), not observed. Known contraction 0, known verdict not identifiable.
- **A fit passes its sentinels** if s_pos is calibrated, identifiable and within ±0.05 of 0.917, and s_null is calibrated and not identifiable.
- **If an estimator's fit fails its sentinels,** all of that estimator's verdicts in that fit count as **uncalibrated**, so the cell becomes inconclusive (reason: calibration).
- **E0b-R** uses the categorical estimators, one binary variable per fit, with no sentinels. Categorical recovery was validated in E0b-0 (P3a/P3b).

### 1.6 Verdict rules
- **Calibration** (per variable, per estimator, per fit):
  - continuous: SBC χ² p ≥ 0.01 and rank-based 90% coverage in [0.86, 0.94];
  - categorical: ECE ≤ 0.05.
- **Contraction:** c_j = 1 − E[Var_post] / Var_prior. The verdict interval is the bootstrap 95% CI (1,000 resamples) **widened by δ = 0.05** on each side. Categorical: Gini contraction.
- **Thresholds:** 0.75 and 0.25. *These are still PROPOSED (D-136); the owner has not approved them yet.*
- **Joint only, generalised to many variables.** This is the E0b-0 rule (`18_…` §3.3), applied inside each variable's correlated cluster:
  - Let S_j = {j} ∪ {k : mean posterior |corr_jk| > 0.8}.
  - If |S_j| ≥ 2, take the best linear combination within S_j (prior-standardised).
  - The verdict is joint only if that combination's lower CI ≥ 0.75, and j and at least one other variable load ≥ 0.3 on it.
  - *Why the generalisation is needed:* the plain best combination over all 10+ coordinates would be dominated by whichever variable is best identified, e.g. s_pos.
- **Order of checks:** calibration → identifiable → joint only → not identifiable → partial → inconclusive.
- **Cell verdict (D-139):** definite only if both estimators are calibrated in that cell (sentinels included) and give the same verdict. Otherwise the cell is inconclusive, with its reason: calibration, disagreement or straddle.
- **Theory mapping:** ✓ = identifiable, J = joint only, ~ = partial, ✗ = not identifiable, — = not applicable.
  - Columns map to coordinates: e → ζ; k → log τ; c → c_x and c_y separately (box and cylinder) or c_ecc (sphere).
  - Each cell is reported as agree, disagree or inconclusive, and every disagreement gets an explanation. There is **no aggregate agreement percentage** as a criterion.
- **MI:** the MDN Barber–Agakov lower bound is reported for continuous variables, and the plug-in estimate for categorical ones. It is not a criterion.

### 1.7 Fits run
| Part | Configurations | Noise levels |
|---|---|---|
| A, condition K | 3 shapes × 5 primitives × {V, F} | all three |
| A, condition G | 3 shapes × 5 primitives × {V, F} | all three |
| A, sensitivity (generic summary) | 3 shapes × 5 primitives × {V, F}, condition K | expected |
| Sets (pairs) | 3 shapes × all 10 pairs of the 5 primitives (F summaries concatenated; the second context's sizes dropped), conditions K and G | expected |
| R | 5 primitives × {V, F} × {z_att, z_pin} | all three |

Each configuration is fitted with both estimators.

### 1.8 HP0-2 cells and success criteria (expected noise)
**Cell set.** One cell = (theory row, variable coordinate, shape class).
- **Theory rows:** push V, push F, strike V, strike F, lift F, drop V, press F.
- **Condition K columns:** m, μ_s, μ_r (cylinder and sphere only), e, c (c_x and c_y, or c_ecc), k, μ_T. That gives 7 rows × 22 = **154 cells**.
- **g column, from condition G:** 7 rows × 3 shapes = **21 cells**.
- **Relations, from E0b-R** (not stratified by shape):
  - attached: push V, push F, strike V, strike F, lift F, nudge V (6 cells);
  - pinned: those six plus press F (7 cells).
- **Total: 188 cells.** The other measured combinations (lift V, drop F, press V, strike-row c_z, …) are supplementary. They are reported but not counted.

**Success criteria.**
- **(a) Coverage:** at least 80% of the 188 cells get a definite (not inconclusive) verdict.
- **(b) Identifiability:** each variable is identifiable or joint only by at least one primitive set, single or pair, in at least one shape class where it is sampled.
  - *Variables:* m, μ_s, μ_r, e, c, k, μ_T, g, attached, pinned.
  - *Rules:* condition K is used for every variable except g; any c coordinate counts; supplementary rows count as primitive sets.
  - *Reported alongside:* the stricter per-shape version (every shape where the variable is sampled).
- HP0-2 succeeds only if both (a) and (b) hold.
- **Failure path (`19_…` §4).** It applies to inconclusive cells and to variables that no set identifies.
  - The pre-registered follow-up is **one** re-run of the inconclusive cells with M = 12,000 (10,000 + 2,000).
  - It is **not** run here; it is proposed to the owner after this report.
  - A variable that no set identifies stays a nuisance variable and is excluded from identification claims.

### 1.9 Known limitations, stated in advance
1. **Higher dimensions than E0b-0 validated** (§1.5); the sentinels partly guard against this. ABC-reg in more than 20 summary dimensions is expected to be conservative (wider posteriors), which would show up as disagreement or inconclusive verdicts rather than false positives.
2. **The diagonal MDN is mildly miscalibrated on strongly identified and correlated posteriors** (D-139). Expect more inconclusive verdicts there; an inconclusive is not evidence of non-identifiability.
3. **The e and k columns are measured through the simulator parameters ζ and τ.** Restitution is limited to ≈ 0–0.18 (D-133), so e is expected to be hard to identify at all.
4. **μ_s and μ_T enter object–table contact only as a product.** Single-object table experiments cannot separate them except through the prior widths. The μ_s prior spans 2.1 in log, μ_T only 0.4, so μ_s may look marginally identifiable even though it is structurally joint.
5. **Many cells × 95% CIs mean some definite verdicts will be wrong by chance.** The δ-widening makes verdicts conservative, but no multiplicity correction is applied.
6. **Each result holds for this summary and these primitive parameters only** (§1.4 information note).

### 1.10 Not measured in this run (deviations from the plan)
| Item | Reason | Where it goes |
|---|---|---|
| Constant-force push row | primitive not implemented | D-132 (primitive library) |
| Nudge-pair object-property cells (mass ratio) | the relation scene measures relations only | later E0b stage, if the owner wants it |
| Hinge relation | not in the theory table | – |
| Shape classes beyond box/cylinder/sphere | not implemented (findings log, "Deviations") | after the shapes are built |
| Sets larger than pairs | concatenated summaries would exceed ~40 dimensions | later |
| Fisher-information cross-check (`18_…` §3.4) | secondary; deferred | E0b follow-up |
| Ambiguity search | E0c | E0c |

### 1.11 Engineering pilot (no estimators run)
40 samples per stratum, with seeds disjoint from the main run. It checked only timing, abort rates and that features are finite.

**Results.**
- Every feature was finite and no simulation raised an error.
- Strike aborted (40 N safety limit) in 0–7.5% of samples. Since that is under 10%, the primitive parameters were kept.
- E0b-R aborts were 25–48% for push, strike, lift and nudge, as expected: pinned and attached objects resist.
- Wall time was about 0.3 s per sample per worker.

**Fixed before the design freeze**, found by noise-free unit tests and not by looking at any results:
1. The strike's forward stroke and withdrawal run at the same speed, so they are now split by direction.
2. Force sampling now uses the 10 ms window mean (§1.3).
3. The strike impulse is now integrated over a rest-to-rest window, so the probe's own acceleration impulses cancel.

**Analysis pipeline smoke test.** The pipeline was run end to end on a tiny scratch dataset (90 samples, seeds 95,000,000+, a reduced ABC k-grid and 20 MDN epochs). It checked only that the code runs, that the cell counts are right (188 HP0-2 cells) and that the report renders. Those numbers mean nothing and were discarded. As intended, every scratch fit failed its sentinels, so every cell came out inconclusive.

**Analysis script frozen** before any E0b data was analysed: `scripts/p0_e0b_analyse.py`, SHA-256 `139941db025dbee2d8cd8b4642df01d813e22f5bbe85f936c8b71ddcf5b40c81` (also in `design_freeze.txt`).

### 1.12 Deviations after pre-registration
**None in how the protocol was run.** The simulation and the analysis ran exactly as frozen. All design-file hashes in `design_freeze.txt` were checked after the simulation and before the analysis, and all matched. `estimators.py` is unchanged since commit `31f4d98` (D-139). No criterion, threshold or cell set was changed after results were seen.

§2.4–2.6 are **post-hoc and exploratory**. They diagnose why the pre-registered test failed. They are not part of the test, and none of them changes a verdict in §2.2.

## 2. Results (2026-12-18)

> **S4 scope statement.** These results describe in-principle learnability in the simulator, under this summary, these primitive parameters and these estimators. They are not evidence that any model can learn these properties.

### 2.1 Run facts
- **Simulation:** 7 strata × 6,000 samples (A-K and A-G for box, cylinder and sphere, plus R). Every sample finished, with no exceptions and all features finite. Wall time ≈ 3 h on 7 workers.
- **Abort rates match the pilot:**
  - single-object strike: 1.3% box, 3.2–3.4% cylinder, 5.5–5.8% sphere;
  - push: ≤ 0.03%;
  - lift, drop, press: 0;
  - E0b-R: push 26%, strike 27%, lift 50%, nudge 25%, press 0%.
- **Analysis:** 660 fits (330 configurations × 2 estimators) in 5.4 min. Outputs:
  - `identifiability_matrix_results.{json,csv}`: every fit and cell;
  - `identifiability_matrix_results.md`: the generated tables, every configuration and every noise level.

### 2.2 HP0-2: **FAIL** (pre-registered test)
| Criterion | Result | Required | |
|---|---|---|---|
| (a) definite verdicts | **11 / 188 = 6%** | ≥ 80% | **FAIL** |
| (b) lenient: every variable ✓ or J by ≥ 1 set in ≥ 1 shape | 2 / 10 variables (μ_s via push+drop F, cylinder; pinned) | 10 / 10 | **FAIL** |
| (b) strict: every sampled shape | 1 / 10 (pinned) | (reported only) | – |

- **Inconclusive reasons** among the 177 inconclusive cells:
  - calibration: 166;
  - straddle: 7;
  - disagreement: 4.
- **Who was uncalibrated** in the 166 calibration cells:
  - MDN only: 81;
  - both: 63;
  - ABC-reg only: 22.
  - So the MDN is uncalibrated in 144 of the 166.

**The 11 definite cells**

| Cell | Verdict | Theory | c (MDN / ABC) | Explanation if it disagrees (hypothesis unless marked) |
|---|---|---|---|---|
| R push V, pinned | ✓ | ✓ | 0.98 / 0.97 | agree |
| R push F, pinned | ✓ | ✓ | 0.99 / 0.96 | agree |
| R lift F, pinned | ✓ | ✓ | 1.00 / 1.00 | agree |
| R nudge V, pinned | ✓ | ✓ | 0.99 / 0.94 | agree |
| K sphere strike V, k (τ) | ~ | ~ | 0.59 / 0.56 | agree |
| R lift F, attached | ~ | ✓ | 0.61 / 0.50 | **Scene design.** z_att and z_pin are crossed. When the object is also pinned (50% of samples), lift aborts the same way whether or not it is attached, so those samples carry no information about z_att. The Gini contraction of about 0.5 is what that predicts. The theory cell assumes the relation in isolation. |
| K sphere push V, μ_s | ~ | ✗ | 0.60 / 0.57 | **Theory written for sliding.** A pushed sphere rolls or slides depending on μ_s·μ_T, and the two leave visibly different trajectories. The box theory (quasi-static sliding, so displacement doesn't depend on friction) does not carry over to round objects. |
| K sphere push F, μ_s | ~ | J | 0.60 / 0.57 | Same as above. The force adds nothing beyond the poses here (identical c). |
| K sphere strike F, μ_s | ~ | ✓ | 0.57 / 0.55 | μ_s enters only as the product μ_s·μ_T (limitation 4). For a sphere, rolling then decouples the travel distance from sliding friction. |
| K sphere press F, m | ~ | ✗ | 0.43 / 0.44 | **Unverified.** An off-centre press on a sphere makes it roll, and the response depends on its inertia. The generic summary gives only 0.07 for this cell (§2.6), so it may be specific to the hand-crafted features. |
| K cylinder drop V, k (τ) | ✗ | J | 0.15 / 0.12 | 10 Hz poses cannot resolve contact dynamics of 10–50 ms. τ is well identified elsewhere through 100 Hz force (press F, c ≈ 0.84–0.87), so this is a sensor-rate effect. drop F itself gives only 0.18–0.35. |

Agreement among the definite cells: 5 agree, 6 disagree. This is not a criterion (§1.6).

**Conclusion of the pre-registered test.** HP0-2 fails. The failure path in `19_…` §4 applies. The cause is almost entirely calibration (§2.4), so the result says the **instrument** could not certify verdicts. Where the physics is concerned, nothing was established either way.

### 2.3 Sentinel health
| | MDN | ABC-reg |
|---|---|---|
| Fits passing all sentinel checks (E0b-A/S/P, 270 fits each) | 86% | 64% |
| s_pos contraction (true 0.917): median [min, max] | 0.901 [0.870, 0.923] | 0.914 [0.902, 0.920] |
| s_pos calibrated | 89% | 73% |
| s_null calibrated / verdict ✗ | 97% / 97% | 83% / 83% |

- **Both estimators recover the known sentinel contractions.** No fit gave s_null a definite non-✗ verdict.
- **The sentinels did not detect the main failure (§2.4).** s_null is N(0, 1), which the Gaussian-mixture MDN represents exactly. The real uninformed variables have **uniform** priors, which it cannot represent. This is a design gap in the sentinels.

### 2.4 Diagnosis (post-hoc, exploratory)
**MDN: support mismatch on uniform priors.**

| MDN, non-sentinel variables | c < 0.1 | 0.1–0.25 | 0.25–0.5 | 0.5–0.75 | 0.75–0.95 | ≥ 0.95 |
|---|---|---|---|---|---|---|
| calibrated | 2% | 23% | 60% | 80% | 87% | 57% |

- **The failure is concentrated** on weakly informed variables.
  - It is the SBC χ² test that fails (98% of c < 0.1). Their 90% coverage is fine (median 0.925).
  - The rank histograms all share one shape: the end bins are depleted and the next-to-end bins hold surplus mass.
- **This is the signature of a Gaussian mixture spilling past the bounds of a uniform prior.** Synthetic check: uniform θ with pure-noise y, N = 5,000, using the frozen MDN.
  - The three uniform uninformed coordinates fail SBC (p = 10⁻⁸–10⁻²⁰), with the same histogram shape.
  - A Gaussian uninformed coordinate passes (p = 0.015).
  - So the failure needs no physics at all.
- **This is a validation gap.** E0b-0 had no problem with a uniform-prior coordinate that the data leave uninformed (P2's coordinates are jointly informed).
- **Probit-space fit, exploratory.** Fitting in probit coordinates (a uniform prior maps to N(0, 1); SBC ranks are invariant under that monotone map) restored MDN calibration in:
  - 4/5 synthetic coordinates;
  - 29/30 coordinates of three real configurations (box push F, lift F, strike F).
  - It **did not** fix ABC-reg on strongly identified coordinates: log m from push F and lift F still gave p ≈ 10⁻¹⁴.

**ABC-reg: miscalibrated when strongly identified.**

| ABC-reg, non-sentinel variables | c < 0.1 | 0.1–0.25 | 0.25–0.5 | 0.5–0.75 | 0.75–0.95 | ≥ 0.95 |
|---|---|---|---|---|---|---|
| calibrated | 63% | 64% | 49% | 45% | 12% | 2% |

- At c ≥ 0.75, both SBC and coverage fail; median coverage90 is 0.82 at c ≥ 0.95, i.e. overconfident.
- This is the high-dimensional regime limitation 1 warned about, but the sign is the opposite of what was predicted: overconfident, not conservative.
- **Net effect:** the two estimators fail in complementary regimes, MDN at low c and ABC at high c. The D-139 rule requires both to be calibrated, so it leaves almost no cell definite.

**The point estimates are nevertheless consistent.** In 172/188 HP0-2 cells the two estimators' point contractions differ by ≤ 0.10 and fall in the same 0.25/0.75 band. Point estimates are **not** calibrated verdicts and support no HP0-2 claim. They are used below only to look for structural issues.

**Summary-design defect: CoM in the body frame (confirmed).**
- c_x and c_y have point contraction ≈ 0 (|c| ≤ 0.05) in every configuration, every pair and both summaries. This includes push and strike, where theory says ✓.
- A noise-free check shows the physics carries a strong signal:
  - box at yaw 0, push along x: c_y = −0.4 / 0 / +0.4 gives final yaw −12.6° / 0° / +12.6°;
  - at yaw 90°, the same c_y gives 0°.
- In E0b-A the object yaw is drawn uniformly from ±π and the push direction is fixed. The summary keeps only motion **relative** to the starting pose, not the starting yaw. So the body-frame CoM reaches the summary only through an unobserved rotation.
- **The c columns for box and cylinder are therefore not measured.** Their ✗ is "not identifiable from this summary" (§1.4), which is an instrument defect, not a property of the physics.
- Sphere c_ecc does not depend on yaw, and it reaches point c ≈ 0.81–0.87 (push, push+lift).
- The fix is to give the summary the observed initial yaw relative to the action (or to express c in the action frame). The relation scene already uses an action frame tied to the scene.

### 2.5 Further patterns in the point estimates (exploratory; hypotheses, not verdicts)
- **Restitution (ζ):** at most 0.45 at expected noise (drop+press 0.50), and ✗ at pessimistic. Predicted by limitation 3.
- **Table friction (μ_T) and gravity (g):** point c ≈ 0 for μ_T and ≤ 0.34 for g in every configuration and pair. Theory says J or ✓.
  - The likely mechanism for μ_T and lift-F g is limitation 4, generalised:
    - both priors span only ±0.2 in log;
    - they enter only as products, μ_s·μ_T and m·g;
    - so the posterior spreads along the product ridge, almost entirely in the wider partner (μ_s spans 2.1, m spans 3.4).
  - The prior-standardised joint rule then loads < 0.3 on the narrow partner. This is F-17's prior-width issue in another form.
  - The drop-V g cell (theory ✓) fails for a separate reason. Fall time for 8 cm is ≈ 128 ms, so ±20% g changes it by ≈ ±13 ms. That is ESTIMATE-level arithmetic and far below 10 Hz pose resolution.
- **Mass:** point c ≥ 0.96 at every noise level (lift F, drop F, pairs). Push F gives 0.71–0.90. Theory says J, but the push and press summaries are concatenated with sizes, and m·g is fixed in condition K, so marginal identifiability there is plausible.
- **Object friction μ_s** improves a lot in pairs. Box: 0.44 single → 0.84 push+drop. Cylinder: 0.74 → 0.90 strike+drop. That is consistent with "J from push F, resolved once m is known from another primitive".
- **Contact timeconstant τ (k):** ≤ 0.87 single (press F; strike F 0.72 for sphere), 0.93 in pairs (drop+press, strike+press). Pose-only rows are low (10 Hz).
- **Rolling resistance μ_r:** sphere ≤ 0.41 single, 0.50 in pairs. Cylinder ≈ 0.
  - Hypothesis: cylinders rest on a flat face, so they don't roll under these primitives.
  - The ✓ theory cells assume rolling motion.
- **Relations:**
  - pinned ✓ from push, lift and nudge; strike 0.73–0.77 (straddle).
  - press gives ≈ 0 for both relations. A purely normal load cannot tell a pin from table support, so the theory cell "press F → pinned ✓" is wrong for this press primitive.
  - attached is capped at about 0.5–0.75 by the crossed design (§2.2).
- **Noise level** mostly matters for ζ (0.60 → 0.18 from optimistic to pessimistic), μ_r (0.49 → 0.19) and μ_s (0.78 → 0.64). m and τ barely change.

### 2.6 Summary sensitivity (generic PCA-16, condition K, expected noise)
- **The generic summary is mostly no better than the hand-crafted one.** The point-c difference (generic − primary) has median −0.01, 5th percentile −0.19 and 95th percentile +0.03.
- **Where the gap is large, the hand-crafted summary wins.** Examples:
  - cylinder strike F m: 0.93 vs 0.37;
  - sphere push c_ecc: 0.84 vs 0.38;
  - sphere drop τ: 0.35 vs ≈ 0.
- So within the information these two summaries capture, the hand-crafted features are not missing anything PCA finds.
- **This does not cover the CoM defect.** Neither summary carries the initial yaw.

### 2.7 Conclusion and proposed next steps (for the owner; nothing below has been run)
1. **HP0-2 failed as pre-registered.** Under the failure path, no variable is yet certified identifiable for Phase 0 claims, except **pinned** (✓ from push, lift and nudge, with both estimators calibrated and in agreement).
2. **The failure is mainly an instrument failure,** with three identified causes:
   - (i) MDN support mismatch on uniform priors (a validation gap);
   - (ii) ABC-reg overconfidence at high contraction and in high dimensions;
   - (iii) a summary defect that removes the body-frame CoM.
   Cause (i) also hid itself from the sentinels.
3. **The pre-registered follow-up (M = 12,000 re-run of inconclusive cells) would not help.** Calibration failures this systematic do not shrink with sample size. I propose replacing it (**D-140, PROPOSED, needs owner approval**) with:
   - a. **E0b-0 round 3** (estimator revision, pre-registered):
     - MDN in probit coordinates for bounded priors;
     - a fix or replacement for ABC-reg at high contraction. Candidates: larger M for ABC only, a smaller ABC summary via a learned projection, or a different second estimator;
     - new known-answer problems: an uninformed uniform coordinate, and a strongly identified coordinate in about 12 θ and 28 y dimensions;
     - a **uniform** s_null sentinel added to the in-situ sentinels.
   - b. **Fix the CoM summary** (initial relative yaw in the context). This requires re-simulating E0b-A, about 3 h locally, no cost. The E0b-R data can be reused.
   - c. **Re-run the E0b analysis under a new pre-registration (E0b v2).** It would keep the same cells and the same HP0-2 criteria, and add these theory-table corrections, each proposed with its reason in advance:
     - press → pinned;
     - sphere push → μ_s;
     - a note that the crossed design caps attached.
4. **Owner decisions still open:**
   - approval of the thresholds (D-136);
   - whether the μ_T and g columns should be measured with wider priors or treated as nuisances (they are structurally joint with much wider partners);
   - D-132 (constant-force push).
