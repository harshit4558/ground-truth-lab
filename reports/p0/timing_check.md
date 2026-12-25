# E0b-T: does unknown sensor timing change the identifiability atlas?

> **Scope (S4).** This study measures whether hidden properties are identifiable **in principle**, in the simulator, from the stated summaries and noise model. It is not evidence that any learned model will learn them.

**Status:** pre-registration, written 2026-12-21 **before any estimator touched E0b-T study data**. Revised after two independent pre-freeze reviews (§1.12). **Frozen (stage 1) 2026-12-21 00:51; stage 2 (data) 03:26 (§1.13). Results in §2 (2026-12-21).**
- **Revised after the independent pre-freeze review (§1.12).** No estimator had been run on E0b-T data before or during the revision. The only data inspected: 24 objects per shape from a first engineering pilot, with code since corrected (§1.10).
- Frozen afterwards (§1.13).

## 1. Pre-registration

### 1.1 Why this study
- **The noise model has no timing errors.** The stated model (`noise.py`) covers pose noise, force white noise, and force bias and drift. Every sensor stream is perfectly synchronised with the agent's command clock, which also defines the summary windows (`e0b.phases`).
- **Real sensors are not perfectly synchronised.** A survey README reports that a small force–position delay can bias estimates (its example: a 5 ms delay can halve an estimated damping). Source: Lee, "Seeing Is Not Feeling", under review, README only. That example is **UNVERIFIED** here; it concerns an estimator that ignores the delay.
- **Why it matters now:** strategy brainstorm v2 (G-1) proposes using the E0b atlas as benchmark certificates. Certificates computed under an optimistic noise model could overstate what is knowable.
- **Approval status.** This check is part of the PROPOSED plan (D-147 pending); the owner said "continue with work" on 2026-12-21. It is a Phase 0 robustness check of the noise model: no new model, no training, no paid infrastructure.

### 1.2 Questions
- **Q1 (primary).** Under unknown, episode-constant sensor delays of the T1 size, do any **tested cells** (§1.4) lose their certificate or their measured identifiability, beyond what an independent noise replicate shows?
  - Estimators are trained on data with the same delay distribution (the delay is a nuisance they can marginalise).
  - A drop of the guess is a **lost certificate (lower bound)**. It is called a **loss of information** only if calibrated judges also drop: the guess can drop simply because its predictors fail to marginalise the delay.
- **Q2 (descriptive).** The same comparison under stress delays (T2).
- **Q3 (descriptive).** If timing is *not modelled* (the guess is trained on T0 and applied to T1 or T2 data), do identifiable cells stay identifiable? This is the misspecification question; it is about an estimator built without timing, not about identifiability.
- **Q4 (descriptive).** Replication: T0 verdicts on fresh seeds vs the reported E0b v2 atlas.

### 1.3 Design
- **Data.**
  - Fresh E0b-A samples, condition K (g fixed): box, cylinder and sphere.
  - **M = 12,000 each** (10,000 train, 2,000 held out).
  - Seeds 410,000,000 + 1,000,000 × shape index + i (i = 0 … 11,999), disjoint from all earlier E0b seeds. Pilots use + 500,000 + i, disjoint from the study.
- **Code.**
  - **Reused unchanged:** priors, scenes, primitives, phases, observation noise ("expected" level) and body-frame summaries are the frozen E0b v2 code.
  - **Rollout:** `rollout_fine`, a copy of `e0b.rollout` plus a record of the physics-rate wrist force. A test asserts its trace is bit-identical to `e0b.rollout` for all 3 shapes × 5 primitives (`tests/analysis/test_timing_sim.py`).
  - **Observation noise:** drawn from a per-primitive seed rather than the sample's main generator. T0 is therefore the frozen noise model in distribution, not bit-for-bit.
  - **Analysis:** imports the frozen v2 analysis unchanged: judges, guess with the lift mass formula, hybrid rule with the 0.65 partial margin, four sentinels, and the fit-level sentinel gate.
- **Conditions.** Each rollout is observed four times:

| Condition | Wrist-force delay | Object-pose delay | Observation-noise seed | Role |
|---|---|---|---|---|
| T0 | 0 | 0 | s | reference: the noise model as frozen |
| T0n | 0 | 0 | s′ (independent of s) | **null replicate:** what changes from an observation-noise redraw alone |
| T1 | U(0, 10 ms) | U(0, 100 ms) | s′ | "expected" timing (PROPOSED, ESTIMATE) |
| T2 | U(0, 30 ms) | U(0, 250 ms) | s′ | stress |

- T0n, T1 and T2 share seed s′, so T0 → T0n and T0 → T1/T2 have **the same noise structure**, and T1/T2 differ from T0n by timing alone (review 9, finding 1). Objects, rollouts, train/test split and fit seeds are identical across all four conditions. T0n therefore captures observation-noise-induced variability (including its effect on the fitted estimators), not seed or sampling variability.
- Force delays are rounded to the 2 ms physics step, so under T1 P(no force delay) = 10%.

- **Delay model** (`p0_e0b_timing_simulate.delayed`; `noise.delay_series`, `delay_quat`).
  - Delays are drawn once per episode (per primitive rollout), independently, and are unknown to the agent.
  - **Force:** the physics-rate force (2 ms steps) is shifted by δ rounded to 2 ms, *then* box-car averaged into the sensor's 10 ms samples, as in `e0b.rollout`.
    - A delay therefore moves a transient. It also re-bins it relative to the 10 ms samples; this is the sampling-phase randomness a real sensor has.
    - Impulse is preserved and transients are not smoothed (tests).
    - (The first draft interpolated the box-car samples, which attenuated peaks; fixed after review finding 1.)
  - **Pose:** linear interpolation on the 100 Hz record (quaternions: sign-continuous blend, renormalised), then the frozen 10 Hz decimation.
  - **Before the first sample:** the first value is held.
  - **Exact streams:** probe position (proprioception) and the command clock, so phase windows are unchanged.
  - **Magnitudes:** design values (ESTIMATE), to be checked against real sensors in Track R.
    - The 100 ms pose range covers *either* a latency *or* the arbitrary frame phase of an unsynchronised 10 Hz camera, not both. T1 vision timing may therefore be optimistic; T2 covers both.
- **Fits.** For each condition:
  - part A: 3 shapes × 5 primitives × {V, F} = 30 fits;
  - part P: 3 shapes × 10 primitive pairs, F = 30 fits;
  - each with MDN, ABC-reg and GUESS: 720 fits in all.
  - Fit seeds depend on the fit, not the condition.
- **Secondary fits (Q3).** For each part A fit, the guess is trained on T0 data and scored on the T0, T1 and T2 held-out data. The T0 score must reproduce the T0 GUESS cell exactly (asserted).

### 1.4 Tested cells and definitions
- **In-scope HP0-2 cells:** part A, condition K, the HP0-2 rows (push V/F, strike V/F, lift F, drop V, press F) × theory columns (log m, μ_s, μ_r, ζ, c_x, c_y, c_ecc, τ, μ_T). That is 154 cells.
  - In the reported atlas (rule ii): 14 identifiable, 2 joint, 29 partial, 88 not identifiable, 21 inconclusive.
  - Out of scope: A-G (log g) and E0b-R (relations).
- **Tested cells:** in-scope cells that are **definite in both the atlas and T0**. Cells inconclusive in either are untested and listed. The study makes no claim about them.
- **Verdict change, T0 → X, per cell:**
  - *same*;
  - *lost* (definite → inconclusive);
  - *gained*;
  - *downgrade*: definite → lower definite, with order identifiable > joint > partial > not identifiable;
  - *contradictory ↓* (identifiable or joint → not identifiable);
  - *upgrade* or *contradictory ↑*.
- **Certificate loss:** a cell identifiable or joint under T0 that is neither under X. This counts *whatever the judges say*; review finding 2.
- **Material change of one measure:** the point estimate moves by ≥ 0.05 **and** the two CIs do not overlap. The measures are:
  - the guess;
  - for joint cells, the guess's cluster combination;
  - each judge that is calibrated (effective) **under both** T0 and X.
- **Event (per tested cell and condition):** certificate loss, downgrade, contradictory ↓, or a material loss of any measure.
  - Upgrades, contradictions ↑, material gains, and *lost* or *gained* changes that are not certificate losses are reported as noise-floor indicators, not events.
- **Gate removal:** if the fit-level sentinel gate fails under X, the fit's cells are *untested under X*, not events. The count is reported.

### 1.5 Decision rule (primary: T1; the same rule is applied to T2)
- Let E(X) be the number of tested cells with an event under X. E(T0n) is the background from noise and estimator variability alone.
- **INCOMPLETE:** gate removals ≥ 20% of the tested cells under T1 **or under T0n** (the background must be complete too). Gate-removed cells are excluded from all counts.
- **ROBUST:** E(T1) = 0.
  - **Insensitivity clause:** if T2 also has E(T2) = 0, the outcome is reported as "**ROBUST (not shown sensitive; the rule may be insensitive)**". The sentinels cannot act as a positive control for timing (review finding 6), and T2 is the only stand-in.
- **SENSITIVE:** E(T1) ≥ 1 **and** E(T1) > E(T0n). The event cells are listed. Cells that also have an event under T0n are flagged as noise-prone.
- **NOT DISTINGUISHABLE FROM NOISE:** E(T1) ≥ 1 and E(T1) ≤ E(T0n).
- **Coverage qualifier (review 9, finding 2).** Every outcome is reported with "k of the 16 atlas certificates (identifiable or joint) are T0 certificates and so testable for certificate loss". Every untested in-scope cell is listed in the results with its atlas and T0 verdicts. The event cells are always listed with their Δ, whatever the outcome.
- **Descriptive:** the paired T0n → T1 verdict changes (same noise seed; timing is the only difference).
- **Consequences (PROPOSED; owner decides):**
  - **ROBUST:** the atlas stands for the tested cells, and timing is documented as checked.
  - **SENSITIVE:** the event cells carry the condition "requires sensor timing better than T1". T1 is proposed for the default noise model from E0c onward, and those cells are re-certified before any benchmark labels are frozen.
  - **NOT DISTINGUISHABLE:** no timing condition is attached. The noise floor itself is reported as a limit on how precisely the atlas can be quoted.
- **What ROBUST does *not* show:**
  - that unmodelled timing is harmless (Q3);
  - that the T1 ranges are realistic;
  - anything about untested cells;
  - anything about timing in the closed-loop controllers (§1.9).

### 1.6 Integrity checks (asserted by the scripts)
- 12,000 objects per shape, **0 simulation errors** (any error stops the study), all features finite.
- `rollout_fine` reproduces the zero-delay force exactly for every rollout.
- θ and abort flags are identical across the four conditions. T0 and T0n delays are exactly 0; T1 and T2 delays are within range (force delay as applied, rounded to 2 ms).
- The T0-trained guess re-scored on T0 equals the T0 GUESS cell (to float tolerance; asserted).
- Force delays lie on the 2 ms grid, and T1/T2 features differ from T0n's in more than half the rows of every primitive and sensor: the delays were applied, not only recorded.
- The freeze file lists all required code, the bit-identity test, the atlas inputs, the 12 simulated data files and their summary, plus the §1 hash. It is checked before and after the analysis (§1.13).

### 1.7 Features that carry timing (stated in advance, so readers know where the test can and cannot bite)
- **Delayed in T1 and T2:**
  - every vision summary: pose at fixed times after command-defined events, e.g. the strike positions at b1 + 0.2 … 1.6 s and the drop heights at off + 0.1 … 1.0 s;
  - every force summary: window means, impulse and minimum.
- **Never delayed (exact by design):**
  - the probe position and the command-derived quantities: press `a1 − a0` and probe displacement, lift `probe(on) − top`;
  - the phase windows themselves.
  - The closed-loop controllers also act on **true, undelayed state** (`gt/lab/primitives.py`): press stops at a true 10 N, and lift and drop descend to true contact. Command-derived features therefore carry exact force and contact information (review finding 4). Press F τ in particular may stay identifiable through `a1 − a0` whatever the delay.

### 1.8 Predictions stated in advance (ESTIMATE; grounded in the atlas cell list)
- **The tested set** is about 133 atlas-definite cells, of which about 45 are not "not identifiable": 14 identifiable, 2 joint, 29 partial. Not-identifiable cells (c ≈ 0) can hardly have events.
1. **Unaffected by T1:**
   - mass from lift F (box, cylinder, sphere; c ≈ 0.997; the hold-mean force);
   - press F τ (box, cylinder, sphere; command-derived features, §1.7).
2. **At risk under T1** (identifiable or joint cells with a small margin, or depending on transient force or timed poses):
   - push F log m (box 0.773, cylinder 0.786, sphere 0.863; guess lower CIs);
   - sphere push V and F c_ecc (0.762, 0.772);
   - strike F log m (cylinder 0.940, sphere 0.953) and sphere strike F τ (0.751);
   - the joint cells box push F μ_s and box press F ζ;
   - partial drop V τ (cylinder, sphere; box drop V τ is inconclusive in the atlas and untested).
3. **Count.** E(T1) between 0 and 3; E(T0n) between 0 and 3. The outcome most likely (ESTIMATE ~55%) is ROBUST or NOT DISTINGUISHABLE; SENSITIVE ~45%.
4. **T2:** E(T2) ≥ 2, most likely among the at-risk cells above.
5. **Q3:** the T0-trained guess is fragile (lower CI < 0.75) on the at-risk identifiable cells under T2. Under T1, at most the 4 cells within 0.03 of 0.75: box push F log m (0.773), sphere push V c_ecc (0.762), sphere push F c_ecc (0.772), sphere strike F τ (0.751).
6. **Q4 and T0n:** no contradictory change. Definite ↔ inconclusive and adjacent changes occur at roughly the M = 12,000 re-run's rate: 3 adjacent and 2 definite ↔ inconclusive among 67 re-run definite cells. One of the adjacent changes was the press F ζ joint → partial, with no change of information.

### 1.9 Limitations stated in advance
- **Scope:** condition K, parts A and P, "expected" noise level only. Gravity, relations, and the other noise levels are not checked.
- **Timing model:**
  - constant delays per episode, drawn independently per primitive; a fixed per-robot latency could be calibrated away, so this is pessimistic for pairs;
  - no jitter within an episode, no clock drift;
  - no delay on the probe, the command clock or the **closed-loop controllers** (§1.7).
- **Delay ranges are design values** (ESTIMATE).
- **Paired comparisons use each cell's own CIs.** Those CIs are bootstrap over test rows. The T0n null replicate adds the variability from an observation-noise redraw (through the fitted estimators), but not seed or object-sampling variability. "Material" is conservative.
- **Coverage.** At-risk certificates close to 0.75 may already be inconclusive or partial under T0 on fresh seeds and so be untested; the coverage qualifier (§1.5) reports this.
- **Small counts.** E(T1) vs E(T0n) is a comparison of small counts, not a significance test. A single excess event decides SENSITIVE.
- **No positive control for timing** (the sentinels are timing-independent). T2 and the insensitivity clause stand in for one.
- **Q4** compares fresh seeds with an atlas that mixes M = 6,000 and M = 12,000 cells.

### 1.10 Engineering pilots (not analysed for verdicts)
- **Pilot 1 (24 objects per shape)** used the first draft code and seeds that overlap the study (base + 0 … 23).
  - It was inspected for summary movement only: in box mean |ΔF| / sd under T1, the drop bounce heights moved 0.6–2.0, the push force mean 0.37, and others ≤ 0.2.
  - Its force path was the faulty one (finding 1). Its data were deleted.
  - Disclosed per review finding 13. The 24 objects re-enter the study data, which is negligible against 12,000.
- **Pilot 2 (600 objects per shape, seeds + 500,000)** uses the corrected code. It is used only for the analysis smoke test (§1.11); its verdicts are not inspected.

### 1.11 Analysis pipeline smoke test
- **Run 2026-12-21** on pilot 2 (600 objects per shape, n_test 200; all 60 fits × 4 conditions; options `--work`, `--n-total 600`, `--n-test 200`, `--no-freeze`). It completed with exit 0, wrote both outputs, and all asserts passed, including determinism and data checks.
- **Disclosure:** the end of the smoke log printed the pilot's summary counts. The pilot is a disjoint 600-object sample, 1/20 of the study size, so its numbers say little about the study. **No rule, threshold or prediction in §1 was changed after it.** The pre-freeze review revision (§1.12) was written before the smoke test ran.
- **Main simulation:** started 2026-12-21 after the smoke test, before the freeze, because simulation code changes need the second review's sign-off. The second review did change the simulation (review 9, finding 1), so that run was stopped after ~10 min, its data deleted, and the simulation restarted 2026-12-21 00:36 with the fixed code. No estimator touches study data before the freeze.

### 1.12 Independent pre-freeze review (`CLAUDE.md` checkpoint 1), 2026-12-21 (review 8)
A fresh reviewer saw only the files. Each finding and how it was handled:

| # | Severity | Finding | Handling |
|---|---|---|---|
| 1 | BLOCKER | Force "delay" interpolated 10 ms box-car samples: a δ-dependent low-pass (strike peak −40% at 5 ms), not a delay | Fixed: physics-rate shift before the box-car (§1.3); tests for bit-identity at δ = 0 and for preserved impulse and transient |
| 2 | BLOCKER | Rule exempted identifiable → inconclusive (the certificate loss that matters); joint cells not covered | Fixed: *certificate loss* is an event regardless of the judges; pair CI is a measure for joint cells (§1.4) |
| 3 | BLOCKER | No null comparison; estimator noise alone could trigger SENSITIVE | Fixed: T0n null replicate; SENSITIVE needs E(T1) > E(T0n) (§1.5). The paired bootstrap suggestion was not adopted: T0n covers training variability, which a test-row bootstrap does not |
| 4 | MAJOR | Closed-loop primitives use true, undelayed state; command-derived features carry exact information | Stated (§1.7, §1.9); prediction 1 revised. A delayed-controller condition would change rollouts; not added (would need its own pre-registration) |
| 5 | MAJOR | Predictions targeted cells already not identifiable (drop V ζ) | Rewritten from the atlas cell list (§1.8) |
| 6 | MAJOR | No positive control | Insensitivity clause (§1.5); stated as a limitation |
| 7 | MAJOR | ROBUST reachable vacuously (gate failures, untested cells) | Tested set = definite in atlas and T0; gate removals reported; INCOMPLETE at ≥ 20% (§1.4–1.5) |
| 8 | MAJOR | Judges calibrated only under T0 could create false losses | Fixed: calibrated under both (§1.4) |
| 9 | MAJOR | "Information lost" overstated a guess drop | Reworded (§1.2) |
| 10 | MINOR | Upward contradictions counted towards SENSITIVE | Fixed: only downward ones are events |
| 11 | MINOR | Freeze checking gaps | Fixed: required file list (estimators, guess, atlas inputs), §1 hash, malformed lines rejected. The `gt/lab` code is covered by the bit-identity test rather than hashes; simulated data are hashed after simulation (§1.13) |
| 12 | MINOR | Smoke test could not run the frozen file unchanged | Fixed: CLI options; study mode only with the defaults |
| 13 | MINOR | Pilot seeds overlapped the study | Disclosed (§1.10); pilots now on disjoint seeds |
| 14 | MINOR | Missing determinism check and Δ in Q3 | Added |
| 15 | MINOR | Missing limitations; Lee example marked ✔P | Added (§1.9); marked UNVERIFIED (§1.1); HP0-2-style recount within scope reported (descriptive) |
| 16 | MINOR | T0 not bit-identical to the frozen pipeline | Stated (§1.3) |

**Second review (review 9), 2026-12-21**, of the revision above. A fresh reviewer, files only. It checked by running code: bit-identity for all primitives, `delayed_force` against a naive reference, the decision rule on synthetic cells, the atlas counts and CIs quoted in §1.8, and run determinism. It found the 16 fixes implemented as described, plus:

| # | Severity | Finding | Handling |
|---|---|---|---|
| 1 | MAJOR | T0n not matched to T1: T0 → T1 had no noise redraw, T0 → T0n did, so the background was too large (bias toward NOT DISTINGUISHABLE) | Fixed by the preferred fix: T1/T2 now use T0n's noise seed (§1.3). The main simulation already started was stopped after ~10 min and its data deleted; re-simulated from scratch with the fixed code. Paired T0n → T1 reported |
| 2 | MAJOR | At-risk certificates can drop out of the tested set silently | Coverage qualifier on every outcome; untested cells listed in the results (§1.5) |
| 3 | MINOR | §1 hash covered text that must change at the freeze | Hash scope is now "## 1. Pre-registration" up to "### 1.13 Freeze" |
| 4 | MINOR | Study mode ignored `--n-test` / `--out` | Fixed |
| 5 | MINOR | Freeze did not cover the data or the bit-identity test | Added to the required list |
| 6 | MINOR | Bit-identity test covered 2 primitives on one box | Now 3 shapes × 5 primitives |
| 7 | MINOR | Nothing checked that delays were applied; P(q = 0) undisclosed | Grid and "features differ" asserts; P(q = 0) = 10% stated |
| 8 | MINOR | Gate-removed cells leaked into the counters; T0n gate removals unguarded | Excluded; INCOMPLETE applies to T0n too |
| 9 | MINOR | No explicit noise-prone flag; Q3 wording | Flag added to the event-cell lists; Q3 wording matches the filter (guess lower CI ≥ 0.75) |
| 10 | MINOR | Overstatements (T0n "covers training variability", "verbatim copy", "equals"); loose predictions 2 and 5 | Reworded (§1.3, §1.6, §1.9); predictions name the cells (§1.8) |

- **Smoke test re-run** with the revised analysis file on the (pre-re-seed) pilot-2 data: exit 0, outputs written. The new data checks pass there too. Its results were not printed or read.

### 1.13 Freeze
- **Two stages.**
  - Code and pre-registration first, at the freeze.
  - The 12 simulated data files and their summary are appended **after the simulation ends and before any analysis**; the analysis refuses to run without them.
- **Hash scope:** the §1 hash covers this document from "## 1. Pre-registration" up to the heading of this section, so recording the freeze here does not change it.
- **Freeze file:** `reports/p0/_work/timing_check_freeze.txt`.
- **Stage 1 frozen 2026-12-21 00:51.** 13 files and the §1 hash (`1502474…`) written to the freeze file and verified. Full test suite and lint passed just before.
  - The running simulation (started 00:36) uses exactly the frozen `p0_e0b_timing_simulate.py`; it was not edited after the start.
- **Stage 2 (data hashes):** recorded 2026-12-21 03:26, before any analysis of the main data. The simulation ended about 03:20 with 12,000/12,000 objects and 0 errors per shape (box 3,549 s, cylinder 2,670 s, sphere 1,864 s). SHA-256 of the 12 npz files and `summary.json` appended to `reports/p0/_work/timing_check_freeze.txt`; `check_freeze(data=True)` passes.

### 1.14 Deviations
- `src/gt/analysis/noise.py` gained `TIMING`, `delay_series` and `delay_quat` (additions only). The E0b v2 freeze files therefore no longer match `noise.py`. Those runs are complete, and no existing function changed (verified with `git diff`: no removed lines).

## 2. Results (2026-12-21)

> **Scope (S4).** These results describe what is identifiable **in principle**, in the simulator, from the stated summaries, noise model and timing model. They are not evidence that any learned model will learn these properties.

Generated by the frozen analysis (`scripts/p0_e0b_timing_analyse.py`, defaults, study mode; `check_freeze(data=True)` passed before and after the run). Full tables: `timing_check_results.md` / `.json`. Run 2026-12-21 03:41: 16.7 min, n_train 10,000, n_test 2,000 per fit, 720 fits. Revised after the independent results review (§2.8).

### 2.1 Integrity
- **Simulation:** 12,000 / 12,000 objects per shape, 0 errors. Strike abort rates (force limit): box 1.4%, cylinder 3.2%, sphere 5.5%; cylinder push 0.008% (1 object). All other primitives 0.
- **§1.6 checks passed (asserted):** θ and abort flags identical across T0/T0n/T1/T2; T0/T0n delays 0; T1/T2 delays within their ranges and force delays on the 2 ms grid; delayed features differ from T0n.
- **Gate removals:** 0 under every condition (INCOMPLETE ruled out).
- **Sentinels, judges (MDN, ABC-reg):** hybrid verdicts correct under all four conditions (`timing_check_results.md`, Sentinels).
- **Sentinels, guessing test: fails in box drop fits (review finding 1, checked).** The guess must read off s_pos (c = 0.917) and should give c ≈ 0 for s_null. In some box-drop fits it does neither (s_pos guess / s_null guess):

  | Condition | Fit | s_pos | s_null |
  |---|---|---|---|
  | T0 | box drop V | 0.90 | −0.35 |
  | T0n | box drop F; P box push+drop F, strike+drop F, drop+press F | 0.88; 0.82, 0.81, 0.90 | −0.86; −0.50, −0.09, −0.46 |
  | T1 | box drop V; box drop F; P box push+drop F, drop+press F | 0.90; **0.69**; 0.88, 0.88 | −0.50; **−1.4**; −0.84, −0.36 |
  | T2 | box drop V; box drop F; P box push+drop F, strike+drop F, drop+press F | 0.91; **0.48**; 0.89, 0.77, **0.24** | **−2.23**; 0.03; −1.32, −0.10, **−2.56** |

  - The guess's predictors appear to break down on box-drop features. Plausibly this is heavy-tailed drop features (UNVERIFIED), and it gets worse with timing.
  - The fit-level gate uses only the judges (`fit_sentinel_ok`), so it cannot see this. That is a **sentinel blind spot** for every result that rests on the guess.
  - **Direction:** a broken guess can only understate c, since it is a lower bound on a worse predictor. It can create spurious losses or "inconclusive" verdicts, but not false certificates.
  - **Consequence:** guess-based results in box drop fits (part A and P) are unreliable under T0n/T1/T2. None of the T1 event cells is a box-drop fit. The T2 drop-τ events and the box drop F mass result in Q3 should be read with this caveat.
- **Determinism (Q3):** the T0-trained guess re-scored on T0 equals the T0 GUESS cell (asserted).

### 2.2 Primary outcome (§1.5)

**T1: SENSITIVE.** E(T1) = 2, E(T0n) = 0, 113 tested cells, 0 gate-removed. **Coverage:** 15 of the 16 atlas certificates are T0 certificates and so testable for certificate loss. The one that is not: sphere strike F log τ (atlas identifiable with guess lower CI 0.751; T0 inconclusive, lower CI 0.726). Noise-prone flag: neither event cell has an event under T0n.

| Event cell (T1) | Atlas | T0 | T0n | T1 | Guess T0 | Guess T0n | Guess T1 | Event type | Judge-confirmed? |
|---|---|---|---|---|---|---|---|---|---|
| sphere push V c_ecc | identifiable | identifiable | identifiable | inconclusive | 0.77 [0.75, 0.79] | 0.78 [0.76, 0.80] | 0.72 [0.70, 0.74] | certificate loss | No: no judge calibrated under both T0 and T1 |
| sphere drop V log τ | partial | partial | partial | partial | 0.45 [0.42, 0.48] | 0.42 [0.38, 0.45] | 0.38 [0.35, 0.41] | material loss (guess, Δ = −0.07 vs T0) | No: ABC calibrated under both, no material loss |

**What the events mean (§1.2).** Both T1 events are losses of the **lower-bound certificate** (the guess), not judge-confirmed losses of information. Under T2, judge-confirmed losses do appear: sphere drop V τ (MDN and ABC) and sphere push F c_ecc (MDN).

**How firm each event is** (descriptive, not part of the rule):
- **sphere push V c_ecc** holds under the paired comparison. Against T0n (same noise seed as T1, timing is the only difference), the guess falls 0.777 → 0.723 with non-overlapping CIs, and the verdict goes identifiable → inconclusive. Its T0 margin over 0.75 was small (lower CI 0.752).
- **sphere drop V log τ** is borderline:
  - Against T0n the drop is −0.03 (0.42 → 0.38, CIs overlap), which is not material. Noise alone moved this cell by −0.035 (T0 → T0n).
  - Its guess also switched predictor between conditions (mlp under T0/T0n, ridge2 under T1; §2.6 O-T1).
  - Under the pre-registered T0 baseline it counts; under the paired baseline it would not.
- **The outcome does not depend on the borderline event:** with only the c_ecc event, E(T1) = 1 > E(T0n) = 0, still SENSITIVE.

**Paired T0n → T1 verdict changes (in-scope, descriptive, §1.5):** 13 lost, 15 gained, 126 same. For comparison, noise alone (T0 → T0n) gives 11 lost, 14 gained, 129 same. Beyond the event cells, timing adds verdict movement at about the noise level.

**T2 (descriptive): SENSITIVE**, E(T2) = 5:
- sphere push V c_ecc: identifiable → partial, guess −0.23 (certificate loss and downgrade);
- sphere push F c_ecc: certificate loss, −0.11;
- sphere strike V c_ecc: material loss, −0.10;
- sphere drop V log τ: downgrade, −0.34;
- cylinder press F ζ: material loss, −0.08. This cell is also noise-sensitive: partial → inconclusive under T0n, Δ +0.04.

**Not affected (T1 and T2):** every mass certificate (push F for box, cylinder and sphere; strike F for cylinder and sphere; lift F for all three), every press F log τ certificate, and both joint cells (box push F μ_s, box press F ζ). Their largest |Δ guess| is 0.012 under T1 and 0.008 under T2.

### 2.3 Predictions (§1.8) against the outcome

| # | Prediction | Outcome | Held? |
|---|---|---|---|
| 1 | Lift F mass and press F τ unaffected by T1 | Unaffected under T1 and T2 | ✅ |
| 2 | Events, if any, among the named at-risk cells | Both T1 events were named. But about 11 cells were named, and most were unaffected (all mass cells, both joint cells, sphere push F c_ecc −0.03, strike cells), so the prediction had low specificity | ✅ (weak) |
| 3 | E(T1) 0–3, E(T0n) 0–3; SENSITIVE ~45% | E(T1) = 2, E(T0n) = 0; SENSITIVE | ✅ counts; the less likely outcome (~45%) occurred |
| 4 | E(T2) ≥ 2, mostly among at-risk cells | E(T2) = 5; 3 of 5 named (sphere push V and F c_ecc, sphere drop V τ). Not named: sphere strike V c_ecc (partial), cylinder press F ζ (partial) | ✅ count; partly on location |
| 5 | Q3: under T1, fragile at most on 4 named cells; under T2, fragile on the at-risk identifiable cells | **T1:** fragile on sphere push V and F c_ecc (named) and cylinder strike F μ_s (not named; atlas inconclusive, T0 identifiable at 0.757), so "at most these 4" is broken. **T2:** only 2 of 7 at-risk identifiable cells fragile (sphere push V and F c_ecc). Not fragile (T2 lower CI): box push F m 0.753, cylinder push F m 0.798, sphere push F m 0.845, cylinder strike F m 0.883, sphere strike F m 0.808 | ❌ both halves |
| 6 | Q4 and T0n: no contradictory change; definite ↔ inconclusive at about the M = 12,000 re-run rate | No contradictory change ✅. Churn 2–5× higher than predicted ❌ (§2.4) | partly |

### 2.4 Replication and noise floor (Q4, descriptive)
- **T0 vs the reported atlas** (fresh objects and seeds). Not a like-for-like replication: the atlas mixes M = 6,000 and M = 12,000 cells (§1.9), while T0 uses M = 12,000 and the timing pipeline (§1.3). Results:
  - 124 of 154 in-scope cells unchanged, 1 upgrade, no contradictory change;
  - 29 moved between a definite verdict and inconclusive: 14 not identifiable → inconclusive, 3 inconclusive → not identifiable, 5 partial → inconclusive, 5 inconclusive → partial, 1 identifiable → inconclusive (sphere strike F τ), 1 inconclusive → identifiable (cylinder strike F μ_s);
  - of the 133 atlas-definite cells, 20 (15%) are inconclusive under T0.
- **T0 vs T0n**, the cleaner noise floor (same objects, same M, new noise only): 25 of 154 cells change (11 lost, 14 gained). Of the 122 T0-definite cells, 11 (9%) are lost; among the 113 tested cells, 7 (6%).
- **Reading:**
  - Prediction 6 assumed about 3% (2 of 67 re-run definite cells). The like-for-like loss rate is 6–9% under new noise and 15% under new objects, 2–5× the prediction.
  - No cell crossed between "identifiable" and "not identifiable".
  - Definite labels near the thresholds are not stable across seeds, so benchmark labels (D-147) need a margin rule or replication.

### 2.5 Q3: unmodelled timing (descriptive)
An estimator trained without timing (T0) and applied to delayed data loses more than one trained with timing in its training data (the event comparison):
- **T1:** this rests on two cells. sphere push V c_ecc loses −0.17 unmodelled vs −0.05 modelled; sphere push F c_ecc −0.12 vs −0.03. All other T1 deltas are ≤ 0.02 either way.
- **T2:** broader. Unmodelled vs modelled:
  - sphere push V c_ecc −0.60 vs −0.23;
  - sphere push F c_ecc −0.40 vs −0.11;
  - cylinder strike F μ_s −0.11 vs −0.02;
  - sphere strike F mass −0.14; sphere drop F mass −0.24; box drop F mass −0.07 (box drop: §2.1 caveat); cylinder strike F mass −0.05; cylinder drop F mass −0.05.

  Mass from lift and τ from press are unchanged (≤ 0.02).
- **Reading:** at T1, modelling timing matters for the sphere c_ecc cells. At T2 it matters for transient-based mass and friction estimates as well.

### 2.6 Other observations (descriptive; not part of the rule)
- **O-T1. Drop τ moves under timing, and the guess is unstable there.**
  - Under T1, several drop-τ cells (all inconclusive or out of scope, so no events) **gain** guess c:
    - box drop V/F, +0.09 / +0.08;
    - cylinder drop V/F, +0.16 / +0.15;
    - P box push+drop F, +0.09;
    - P cylinder push+drop F, +0.09.
  - Sphere drop τ moves the other way (V −0.07, F −0.05). Under T2 every drop-τ guess collapses to 0.04–0.11.
  - **A gain is physically possible without a bug.** The features are fixed-time summaries, and a pose delay means the summary samples pose(t − δ). That is a different part of the bounce, not a noisier copy of the same part. The delay code was checked by the reviewer and shows no sign error.
  - **But the guess also changes predictor across conditions:**
    - box drop V/F: ridge2 → mlp under T1;
    - sphere drop V: mlp → ridge2 under T1, the T1 event cell;
    - every drop fit: ridge2 under T2.
  - The cylinder drop gains occur without a switch (mlp throughout), so predictor selection is not the whole story.
  - **Consequences:** the same mechanism bears on the T1 event sphere drop V τ and on all T2 drop-τ events (including the −0.34 downgrade). The targeted check (§2.7) must cover them, not only future drop-τ labels.
- **O-T2. Where timing bites.** All T1 and T2 events involve the sphere's centre-of-mass offset (c_ecc) or τ from the drop transient, apart from cylinder press F ζ under T2. These depend on the relative timing of pose and force or on short transients (§1.7). Steady-state features are immune (hold force, command-derived press features). At T1 these are certificate losses; judge-confirmed information loss appears only at T2 (§2.2).
- **HP0-2-style recount (within scope):** definite 122 / 125 / 127 / 130 of 154 under T0 / T0n / T1 / T2. The same five variables are identifiable or joint under every condition (m, μ_s, e, k, c).

### 2.7 Consequences (PROPOSED; owner decides; per §1.5)
1. Attach "**requires pose timing tighter than T1's U(0, 100 ms)**" to sphere push V c_ecc. It is a vision-only cell, so force timing does not apply. Flag sphere drop V log τ as borderline (§2.2, §2.6).
2. Make T1 timing part of the default noise model from E0c onward, and re-certify those cells before any benchmark label is frozen.
3. Add a margin or replication rule for benchmark labels (§2.4), proposed for E0c and the benchmark design.
4. Fix the guess-level sentinel blind spot before the next study. Either make the fit-level gate also check the guess's sentinels, or make the guess robust to heavy-tailed features (§2.1). Until then, treat box-drop guess results as unreliable.
5. Run a small targeted check of drop τ under timing (feature windows and predictor selection; §2.6 O-T1). It covers the sphere drop V τ T1 event and the T2 drop events.

### 2.8 Independent results review (`CLAUDE.md` checkpoint 2), 2026-12-21 (review 10)
A fresh subagent saw only the files: §1–§2, the results md/json, the scripts and CLAUDE.md. It confirmed:
- the §1.5 rule is applied correctly (SENSITIVE; it holds without the borderline event);
- coverage 15/16;
- every event cell and almost every quoted number.

It raised 4 MAJOR and 9 MINOR findings, no BLOCKER. All were checked against the JSON and accepted. No decision rule was changed.

| # | Severity | Finding | Handling |
|---|---|---|---|
| 1 | MAJOR | Guess fails its sentinels in box drop fits; the gate cannot see it | Verified in the JSON (table in §2.1). §2.1 rewritten, caveat added, consequence 4 added |
| 2 | MAJOR | O-T1: "delays cannot add information" is wrong for fixed-time summaries; predictor switches link O-T1 to the drop-τ events | Verified (predictor choices). §2.6 rewritten; scope of check widened (consequence 5); cylinder push+drop gain added |
| 3 | MAJOR | §1.2 distinction not applied: both T1 events are certificate losses, not judge-confirmed | Column and paragraph added to §2.2; O-T2 qualified |
| 4 | MAJOR | Prediction 5 scored too generously (T2 half not scored) | Rescored ❌ on both halves (§2.3) |
| 5 | MINOR | T0n recount was 130; correct is 125 | Corrected (§2.6) |
| 6 | MINOR | "Same code path, same M" in Q4 is wrong (atlas mixes M) | Removed; T0 → T0n named as the cleaner noise floor (§2.4) |
| 7 | MINOR | Mismatched denominators for the churn comparison | Restated like for like: 6–9% / 15% vs ~3%, 2–5× (§2.4) |
| 8 | MINOR | Paired T0n → T1 changes required by §1.5 missing | Added to §2.2 |
| 9 | MINOR | T2 labels: push V c_ecc is also a certificate loss; press F ζ is noise-sensitive | Added (§2.2) |
| 10 | MINOR | No box strike F mass certificate; "±0.03" loose | Corrected list; max |Δ| 0.012 / 0.008 (§2.2) |
| 11 | MINOR | Condition wording reads as if ≤ 10/100 ms suffices; force timing irrelevant to a V cell | Reworded to a pose-only condition, tighter than T1 (§2.7) |
| 12 | MINOR | "Timing mostly needs modelling" rests on 2 cells at T1; T2 list incomplete | Qualified, list completed (§2.5) |
| 13 | MINOR | Prediction 2 scoring hides low specificity | Noted, ✅ (weak) (§2.3) |

## Post-freeze addendum (2026-12-21)
Re-scored under the D-151 joint rule (D-152): see `reports/p0/d151_addendum.md`. Frozen text and pre-registered outcomes above are unchanged.
