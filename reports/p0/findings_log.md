# Phase 0 findings log (running)

> **Scope (safeguard S4).** These results describe the simulation laboratory and what is learnable **in principle** under stated conditions. They are **not** evidence that the Ground Truth model can learn these properties: no model exists yet.

Environment for all measurements: Apple M1, macOS 26.0, Python 3.12.7, MuJoCo 4.1.0, numpy 2.5.5, single thread. Dates: 2026-12-16 to 2026-12-18.
Status labels: **VERIFIED** (measured/tested here) · **PROVISIONAL** (setting chosen to proceed; final decision pending) · **OPEN**.

---

## Simulator behaviour (verified)

| ID | Finding | Evidence | Consequence |
|---|---|---|---|
| F-01 | MuJoCo's default friction combination takes the **maximum** of the two geoms' coefficients. With `priority`, the higher-priority geom's value is used. Neither allows independent object and table friction | `tests/lab/test_lab.py::test_mujoco_default_friction_is_max_documented_reason_for_pairs` | All collisions use explicit `<pair>` contacts with our documented mixing rule (`gt/lab/builder.py::pair_params`) |
| F-02 | `mj_contactForce` rotated by the contact frame is the force **geom1 exerts on geom2**. A weld's `relpose` is **body2's pose in body1's frame** (the opposite convention caused a 49 N jump on activation) | `test_contact_force_sign_convention`, `test_grip_activation_does_not_jump` | Encoded in `LabSim`; pinned by tests so a MuJoCo upgrade that changes them fails loudly |
| F-03 | A contact-only force sensor **misses loads carried through a grip**: 0.09 N measured while holding a 0.40 kg object (3.92 N expected). Measuring the force in the probe's drive constraint gives 3.924 N | `test_wrist_sensor_reads_weight_when_lifting` | Wrist sensor = drive-constraint force (like a real F/T sensor). Contact-only force kept separately |
| F-10 | **R-CONT exact replay is bitwise** from every interaction checkpoint (same machine, build, single thread), using the full integration state + runtime `eq_data` + logged probe targets and constraint events | `test_r_cont_bitwise_from_every_checkpoint`, `test_r_cont_intermediate_checkpoints_match` | D-137 replay design works as specified on this machine. Cross-platform tolerance is still untested (E0g) |

## Contact physics and stability (verified; drives D-133)

| ID | Finding | Evidence |
|---|---|---|
| F-04 | **Resting contact is numerically unstable when the contact time constant is below ~5× the timestep** at low damping. dt = 2 ms: 32/216 configurations unstable, none at timeconst ≥ 0.01 s. dt = 1 ms: 3/216 unstable, including a **non-monotonic pocket** (timeconst 0.005 s, damping 0.2) that is stable at 0.004 s. Unexplained | `scripts/p0_stability_sweep.py` (CSV in `reports/p0/_work/`) |
| F-05 | **Low contact damping (ratio < 0.5) makes resting objects creep** with the default `implicitfast` integrator: up to 59 mm in 3 s; 51/776 objects > 2 mm over 300 worlds. `impratio` and no-slip iterations did not help. **RK4** reduced it (19/776 > 2 mm, max 27 mm) at ~2.7× the cost. A stiffer `solreffriction` reduced creep but **broke sliding friction** (deceleration 0 at μ = 0.6) | ad-hoc runs this session (to be scripted in E0a) |
| F-06 | Effective restitution e = √(rebound/drop) is controlled mainly by the damping ratio: ≈ 0.66 (0.15), 0.57 (0.2), 0.42 (0.3), 0.21 (0.5), 0.02–0.11 (0.7), 0 (1.0), nearly independent of shape. **At damping 0.1 with timeconst 0.01 s, e ≈ 1.6: the simulator creates energy** (invalid region) | ad-hoc, sphere and box, 8 cm drop |
| F-07 | **Sliding friction is accurate** when measured properly: fitted deceleration within 0–4% of μg for damping 0.5–1.0, timeconst 0.02 s, μ = 0.1–0.8. Deviations: soft contact (timeconst 0.05 s) reads 8–14% low at μ ≥ 0.6. Very low damping (≤ 0.2) reads up to 24% off at μ ≥ 0.6 | robust linear fit over the sliding phase |
| F-07a | **Measurement-method correction.** My first friction check (short window right after an instantaneous velocity kick) reported 7–26% errors that were artefacts of the impact transient and of objects stopping inside the window. It is superseded by F-07. Recorded because it shows why S1-style validation of measurement methods is needed | — |
| F-08 | A sphere with an off-centre CoM rolls until the CoM is below its centre (physically correct). A generator that starts it otherwise produces worlds not at rest | settling test over 300 worlds |

### Consequence: the restitution/compliance conflict (risk R-23 has materialised)
With trustworthy resting and sliding behaviour (damping ≥ 0.5), effective restitution is limited to **≈ 0–0.25**, instead of the planned 0.05–0.7. **PROVISIONAL setting** used to continue Phase 0: dt = 2 ms, `implicitfast`, timeconst ∈ [0.01, 0.05] s, damping ∈ [0.5, 1.0]. With it, 400 generated worlds (300 train + 100 OOD, 1,321 objects) rest with p99 drift 0.74 mm and max 5.4 mm over 3 s.

**Options for D-133 (owner decision at the Phase 0 review; not decided here):**
1. Accept the narrower restitution range (simple, trustworthy; weakens the bounciness property).
2. RK4 + low damping (wider restitution; ~2.7× slower; creep reduced, not eliminated).
3. Further investigation within Phase 0: dt = 1 ms + RK4, `solimp` shape, state-dependent tricks, or a newer MuJoCo contact option. Time-boxed.
4. Model bounciness as a contact-*event* property only (e.g. restitution applied only at impacts via a custom callback). More engineering; breaks pure-MJCF browser parity.

### D-133 investigation outcome (2026-12-16)
Pre-registered, time-boxed comparison of 7 configurations × 7 damping levels: `reports/p0/d133_investigation.md`.
- **No alternative qualifies**; Option 1 is adopted. Closest: RK4 at 1 ms reaches e = 0.43 with all physical criteria met, but is ≈ 7× slower than the threshold allows.
- Under reliable-rest settings, restitution is ≈ 0–0.18, narrower than the "0–0.25" first estimated, and coupled to contact stiffness.
- **F-14 (instrument):** the short-slide friction metric is unreliable at μ ≥ 0.6 (velocity-kick transient makes the box hop; tilt is < 1°, so my tipping hypothesis was wrong). **F-15 (instrument):** rest p99 near 1 mm cannot be resolved with 150 worlds without CIs. Both get fixed in E0a.

## Throughput and storage (measured)
| ID | Finding |
|---|---|
| F-09 | Physics: ~40,000–57,000 steps/s single-threaded (`implicitfast`, 1–6 objects); RK4 ~16,000–18,000. Offscreen rendering at 96×96: **243 fps** (below the 300 fps planning estimate, HP0-5); 1280×720 works |
| F-11 | One 5-interaction episode (12.4 s simulated): L-spec 1.3 KB, L-ckpt 14 KB, **L-ctrl exact float64 stream 148 KB** (largest layer; the primitive-call form is 0.8 KB), L-train 53 KB, L-sensor 74 KB. Whole log compressed: **94 KB**. The exact control stream is larger than the 20–60 KB estimate, so measuring per-episode sizes properly is part of E0e |

## Primitive behaviour
| ID | Finding |
|---|---|
| F-12 | `lift` aimed at the base of a stack pressed on the stacked object until the 40 N safety limit tripped. The safety envelope worked, but the failure reason was uninformative. Fixed: the approach descent and the contact search are guarded and fail with "obstructed by …" at the first unexpected contact (`test_lift_reports_obstruction_instead_of_pressing`) |
| F-13 | Wrist-sensor weight on a generated world (seed 0, obj3): measured 0.9645 N vs true 0.9645 N while holding. Noise-free simulator value; a sensor-noise model is still to be added (E0b prerequisite) |

## Estimator validation (E0b-0, verified; drives D-139)
| ID | Finding | Evidence | Consequence |
|---|---|---|---|
| F-16 | **The CI method in `18_…` §3.2 gave overconfident verdicts.** Bootstrapping over held-out observations gives CIs 0.001–0.03 wide, but estimator approximation bias is 0.01–0.10. In round 1 the CI contained the true c in only 0–7 of 10 replicates | `estimator_validation.md` §2.1 item 2 | Verdict interval = bootstrap CI widened by δ = 0.05 on each side (R2-b). Round 2: coverage 10/10 in every cell. `18_…` §3.2–3.3 updated |
| F-17 | **The planned joint-only rule could never fire for a perfect product ambiguity.** With uniform priors, y ∝ log m + log μ gives marginal contraction 0.50, not ≤ 0.25 | exact answer, `validation_problems.py` P2 | Rule revised before running (`estimator_validation.md` §1.4). It fired correctly in round 2 |
| F-18 | **E0b-0 outcome.** After the one pre-registered revision round, both estimators fail strict S1, on calibration (V2) only: MDN on P1 θ1 and P2 (8/10 each), ABC-reg on P2 (6/10). Coverage is 10/10 and bias ≤ 0.05 everywhere, with no wrong definite verdicts. The miss rates are well above the ≈ 1% expected by chance, so the miscalibration is real but mild, on strongly identified or correlated posteriors | `estimator_validation.md` §3 | D-139: both estimators used in E0b, with a definite verdict only where both are calibrated in the cell and agree. Expect more inconclusive verdicts on correlated pairs |

## Identifiability matrix (E0b, verified 2026-12-18; drives D-140)
| ID | Finding | Evidence | Consequence |
|---|---|---|---|
| F-19 | **HP0-2 failed as pre-registered.** 11/188 cells are definite (criterion ≥ 80%). (b) is met only for μ_s (lenient) and pinned. 166 of the 177 inconclusive cells are inconclusive on calibration. Of the definite cells, 5 agree with theory and 6 disagree, each explained | `identifiability_matrix.md` §2.2 | Failure path `19_…` §4. Only **pinned** is certified (✓ from push, lift, nudge) |
| F-20 | **MDN SBC fails on uniform-prior coordinates the data barely inform** (2% calibrated at c < 0.1). The rank histogram shows mass spilling past the prior bounds, and the failure reproduces on pure-noise data. E0b-0 had no such problem, and the Gaussian s_null sentinel cannot detect it. Exploratory probit-space fit: 29/30 real coordinates calibrated | §2.3–2.4 | Validation gap. D-140 proposes E0b-0 round 3 (probit MDN, uniform s_null) |
| F-21 | **ABC-reg is overconfident when a coordinate is strongly identified** in E0b's dimensions (12% calibrated at c 0.75–0.95, 2% at ≥ 0.95; coverage90 0.82). The probit transform does not fix it. The two estimators therefore fail in complementary regimes, and the D-139 rule leaves almost nothing definite | §2.4 | D-140 round 3 must revise or replace ABC-reg at high c |
| F-22 | **Summary defect: the body-frame CoM is not observable from the E0b summaries.** Object yaw is random, and only relative motion is summarised. The physics carries the signal (noise-free: c_y ±0.4 → ±12.6° under push at yaw 0, 0° at yaw 90°) | §2.4, noise-free check | The c columns for box and cylinder are **not measured**. Fix: add the initial yaw relative to the action; re-simulate E0b-A (≈ 3 h) |
| F-23 | **Exploratory point-estimate patterns** (the two estimators agree to ≤ 0.10 in 172/188 cells; not verdicts): m ≈ 0.96–0.99; τ ≤ 0.87 (press F); μ_s 0.44 → 0.84 with pairs; ζ ≤ 0.45; μ_T and g ≈ 0 (narrow priors plus product structure, like F-17); press gives no information on pinned; the crossed relation design caps attached at about 0.5–0.75 | §2.5 | Theory-table corrections proposed for E0b v2 (D-140) |

## Estimator validation round 3 (verified 2026-12-20; drives D-142's use in E0b v2)
- **F-24.** The guessing test (a regression lower bound on contraction) passed validity H1 in all 37 known-answer cells. With the judges as upper-side support, the hybrid gave 0 wrong definite verdicts in 351 and definite verdicts in 99% / 90% of non-null / null variable-replicates (`estimator_validation.md` §5).
- **F-25.** Physics-formula guessers recover strong coordinates with no fitting: P6 log(F/g) 0.981 against a truth of 0.984; P5 read-off 0.986 against 0.986.
- **F-26.** SBC-calibrated is not the same as accurate contraction. MDN on P8 log μ_s was calibrated in 10/10 replicates, yet its CI covered the truth in 0/10 (c 0.81 against 0.91).
- **F-27.** ABC-reg is badly biased on a binary relation target (P9: 0.275 against 0.558).
- **F-28.** The judges' widened upper CIs can fall below the truth at E0b scale (by up to −0.06). Hybrid "partial" verdicts for truths of 0.76–0.85 are untested.
- **F-29.** E0b v2 (hybrid rule, pre-registered): HP0-2 **FAIL**: (a) 141/188 = 75% definite (needs 80%); (b) μ_r, μ_T, g and attached not identifiable or joint by any primitive set. The (a) shortfall rests on two fits in which both judges failed their sentinels (13 of 19 calibration inconclusives); with both passing it would be 81.9%. 0 wrong definite verdicts in 1,080 sentinel checks (`identifiability_matrix_v2.md` §2).
- **F-30.** The CoM fix (F-22) works: lift F CoM contraction 0.78–0.86 at optimistic noise and 0.50–0.65 at expected noise. Mass is read off by formula at 1.00 (0.98 with unknown g). Pinned 0.97–1.00; τ from press 0.85–0.87.
- **F-31.** "Identifiable vs joint" can depend on prior widths. Mass from push F alone is identifiable for cylinder and sphere (0.81, 0.88) against a theory of joint with μ_s, largely because the μ_s and μ_T priors are narrow relative to the mass prior (O-1).
- **F-32.** The quadratic ridge guesser breaks down on cylinder drop features (9 of 330 guess fits; sentinel guess as low as −83). The bound stays valid but becomes uninformative. Candidate fix: robust scaling (O-3).

- **F-33.** E0b v2 after the single pre-registered M = 12,000 re-run (D-144):
  - HP0-2 (a) **PASS** under both replacement rules (164/188 = 87.2%; 162/188 = 86.2%), with no contradictory verdict changes;
  - (b) **FAIL** on μ_r, μ_T and g; attached is now identifiable from push (guess lower CI ≥ 0.80);
  - **HP0-2 overall FAIL** (final for E0b v2). μ_T and g become nuisance variables (`identifiability_matrix_v2.md` §4).
  - F-29's first-run figures are superseded.
- **F-34.** "Not identifiable" verdicts can be wrong when both the guess and the judges under-learn. K sphere strike F μ_r was ✗ at M = 6,000 but has a guess lower bound of 0.32 at M = 12,000, and the calibrated judges stay below it. So ✗ means "not shown at this sample size" (O-6).
- **F-35.** At n_train = 10,000, ABC-reg passed its sentinels less often (11/20 against 15/20 in the same fits), and MDN's s_mid upper CI fell below the truth in 7 of 20 fits. The judges are unvalidated at this scale; the guess (a lower bound) is unaffected.
## Sensor-timing check E0b-T (verified 2026-12-21; `timing_check.md` §2; drives D-148)
- **F-36.** Realistic sensor timing (T1: force U(0,10 ms), pose U(0,100 ms)) is **SENSITIVE** under the pre-registered rule: E(T1) = 2 against E(T0n) = 0, with 113 tested cells and coverage 15/16 certificates.
  - The firm event is sphere push V c_ecc. Its certificate is lost (0.78 → 0.72 paired), and no judge confirms an information loss.
  - sphere drop V τ is borderline.
  - Mass (push, strike, lift), press τ and the joint cells are unaffected (|Δ| ≤ 0.012). Judge-confirmed information loss appears only under T2.
- **F-37.** Verdict churn near the thresholds is 2–5× higher than predicted. New noise alone moves 6–9% of definite cells to inconclusive; new objects move 15% (T0 vs the atlas). No cell crossed between identifiable and not identifiable. Benchmark labels need a margin or replication rule.
- **F-38.** **Sentinel blind spot.** The guessing test fails its own sentinels in box drop fits: s_pos falls to 0.24–0.69 against a truth of 0.92, and s_null reaches −2.6. This worsens with timing. The fit gate checks only the judges, so it cannot see it. The error is conservative (it can only understate c), but box-drop guess results are unreliable. This is related to F-32 (cylinder drop).
- **F-39.** Under T1, drop-τ guesses rise for box and cylinder (+0.08 to +0.16) and fall for sphere. Under T2 they collapse. Two possible causes: (1) fixed-time summaries of delayed pose sample a different part of the bounce, which is physically possible; (2) the guess switching predictor between conditions. Unresolved; a targeted check is proposed.
- **F-40.** An estimator trained without timing loses much more on delayed data than one trained with it. Sphere c_ecc −0.17 vs −0.05 at T1; at T2 the gap extends to transient-based mass and μ_s. Timing must be in the training noise model.

## Robust guessing test E0b-G (verified 2026-12-21; `guess_robustness.md` §2; drives D-149)
- **F-41.** The guess's catastrophic sentinel failures (F-38) come from a few test rows far outside the training range. Box-drop features have kurtosis up to about 2,500, and ridge2 extrapolates on those rows. Clamping inputs and clipping outputs to the training range (`robust=True`):
  - removes them: worst sentinel error 2.56 → 0.12;
  - keeps the lower bound: H1 37/37 plus a heavy-tailed known answer;
  - harms no real variable: max |Δ| 0.019, 0 of 351 certificates lost, 0 E0b-T verdict changes.

  It still **FAILED** its pre-registered validation on G3b: one near-miss fit's null sentinel worsened −0.096 → −0.124. Under the pre-registration it is not adopted.
- **F-42.** A residual null-sentinel bias of about −0.09 to −0.10 exists in several box force fits under both settings, including box lift F, which has no drop features. Cause unknown. A guess-sentinel gate at ±0.10 would demote 78 definite E0b-T verdicts with the default guess (17 fits, including 20 identifiable), or 5 with the robust guess (3 fits). The band was set post hoc.
  - **F-42 revised (E0b-G2, `guess_robustness_g2.md` §2.4):** mostly a gate artefact. The fixed sentinel draws were compared with the population value, but the achievable c on 2,000 test rows varies (s_null SD ≈ 0.03; −0.092 to +0.072 on the old draws). Against the sample-ideal c, non-catastrophic fits average −0.015 in both settings. The default still has real box-drop failures.
- **F-43.** On fresh sentinel draws, `robust=True` passes the sample-ideal gate in 240 of 240 fits. The default fails 13 fits in 5 box-drop configurations, 12 of them catastrophic (down to −1.79). The gate is not validated as a signal for real variables or at E0c sizes.
- **F-44.** JOINT certificates through ζ (P cylinder drop+press F) straddle the D-142 loading cut-off of 0.3: mlp gives 0.295–0.305, ridge2 0.310–0.313. Post hoc, a sentinel redraw alone flips 2 frozen joint-only E0b-T verdicts under the default guess. Robust flipped 1 more, which failed E0b-G2 K3 (DO NOT ADOPT). 14 other E0b-T ζ pairs lie within 0.02 of the cut-off, untested.
- **F-45.** The D-151 rule (conditional guess) passes every known-answer criterion of E0b-J (`joint_rule.md` §2), with 0 wrong definite verdicts against its owner-chosen definition.
  - Definition-free evidence: B1 knife-edge power 10/10 (loading rule 7/10); conditional-guess validity 14/14.
  - Cost: "not identifiable" is unreachable when a cluster certifies (P11 log b 4/10 → 0/10).
- **F-46.** Re-scored with D-151, the frozen E0b v2, M12 and E0b-T studies change in 6 of 4,433 cells.
  - log g becomes joint-only with mass in the two M12 A G lift fits (consistent with m·g).
  - Two E0b v2 cylinder press ζ cells drop to inconclusive (conditional lower CI 0.74, near the bar).
  - Frozen outcomes, including HP0-2 FAIL and g's nuisance status, are unchanged.
- **F-47.** With D-151 certificates, `robust=True` passes the E0b-G2 design on fresh draws: gate 240/240; 0 of 343 certificates lost between the settings. The E0b-G2 failure cell is certified in all 4 conditions (conditional lower CI ≥ 0.96).
- **F-48 (post hoc).** 13 of 1,920 certificates flip between the original and fresh sentinel draws (default guess): 9 JOINT via the cluster gate (|residual corr| > 0.8) and 4 IDENT at the 0.75 bar. The cluster gate is now the main JOINT knife-edge.
- **F-49.** E0c-0 (`joint_screen.md`): a 0.6 cluster cut-off with a 0.5–0.6 guard band cuts cluster-caused redraw flips by 73% (22 → 6; JOINT-related 22 → 8) and passes every known-answer criterion (0 wrong). It fails the pre-registered bar of ≤ 3 (outcome **DO NOT ADOPT**): 3 T2 cylinder strike variable-fits have partner correlations at 0.57–0.65, with non-Gaussian conditional gains above the two-variable bound.
- **F-50.** Real-variable residual correlations fill 0.5–0.9 (a peak at 0.80–0.85, a trough at 0.60–0.65), so no single cut-off is free of knife-edges (within ±0.05: 52 at 0.6 vs 143 at 0.8). Most move little between sentinel draws (median range 0.016), but a few move by up to 0.15.
- **F-51.** The screened rule's net cost in definite verdicts on the frozen studies is −4 of 4,433: 52 partial or not identifiable → inconclusive, 48 inconclusive → JOINT (JOINT certificates +50%). The "joint possible" label rises 6–7×, mostly by relabelling.
- **F-52.** (E0c-1, verified 2026-12-25) The cut-off-free joint rule passes all 8 criteria: 0 false certificates in 340 chances, both E0b-data controls correct (0.90: 60/60; 0.70: 0/60). ADOPT for reporting. `full_cond.md` §2.
- **F-53.** Its joint certificate is only moderately stable: 91% of joint-labelled variable-fits stay certified in all three resplits, 81% keep the joint label. Differences from D-151 and the screened rule in the resplits are within sampling uncertainty.
- **F-54.** The conditional guess misses real joint structure near the bar and in nonlinear problems (P8 log μ_T certified 0/10 at an exact 0.801). "Not shown" is not "not joint".
- **F-55.** `LabSim.probe_wrist_torque` returns raw half-angle weld rows, twice the physical torque and in the probe frame. No E0b study used it. `newprobes.Rec.wrench` converts it (matches lever × weight). The LabSim function itself is not yet fixed.
- **F-56 (exploratory).** Rolling friction in our MuJoCo contacts is not constant at low speed. With the elliptic cone, softness for the rolling direction scales with (μ/μ_r)², so slow rolling meets a weak, speed-proportional resistance and only fast rolling meets the full μ_r·N. Adding this to the motion model cut the median misfit on noise-free rocking tracks from 0.185 to 0.003 (about 0.04 per-contact softness; 224 cylinders). It is a simulator property: real rolling resistance may differ, and any rolling-friction result here depends on it.
- **F-57 (exploratory).** The weak cylinder rolling-friction score (0.64) came mostly from the estimator, not from missing information. `rollfit` assumes no sliding and ignores the seen rotation. On 210 cylinders not used for tuning, the same two taps went from 0.28 ± 0.13 to 0.77 ± 0.10 with the new model (`rockfit.py`), from the fit alone.
- **F-58 (confirmatory, E0c-N PASS).** With new actions, table friction (0.98) and gravity (1.00) are shown identifiable for all shapes using a known reference puck, and rolling friction for cylinder (0.92 [0.88]) and sphere (0.98 [0.97]). Box CoM and cylinder c_z need wrist torque (assumed noise); the rolling shapes' other CoM parts come from rolling alone. In-principle results in one simulator. `new_probes.md`.
- **F-59.** A regression that cannot answer "unknown" overfits noise at small samples and scores below 0 on unlearnable targets, which made gate v2 reject healthy fits. Stacking on held-out predictions, shrinking to the prior mean, fixed it (3 of 24 to 24 of 24 on practice data, 23 of 23 confirmatory) with the gate unchanged (D-159).
- **F-60 (descriptive).** Box c_z needs torque noise below the 10 cm level (twice the assumed noise). Rocking adds nothing measurable for μ_r beyond two taps. Gravity reaches 0.86-0.91 without a puck, from weighing plus shaking.

## Deviations from the Phase 0 spec (so far)
- Four walls instead of three (keeps objects in the arena). Cosmetic.
- Internal weight fraction set to 0.7 (not 0.5) so that the planned CoM range (≤ 40% of half-extent) is feasible for every shape.
- For spheres only the CoM **eccentricity** is a property (F-08); its direction is fixed by the resting pose.
- Shapes implemented: box, cylinder, sphere. **Outstanding:** capsule, triangular prism, L/T composites; held-out hexagonal prism, wedge, torus-like composite (need multi-geom objects).
- Rolling resistance of round objects is sampled (2e-4 to 2e-3 m, provisional) so near-neutral balls don't roll away from tiny disturbances.
