# E0c-N: can new actions reveal the properties E0b could not?

> **Scope (S4).** These results describe what is learnable **in principle** in the simulator under stated noise models. They are **not** evidence that any learned model, or a real robot, can learn these properties.

**Status:** pre-registration (§1) frozen 2026-12-26. Confirmatory run in progress.

## 1. Pre-registration

### 1.1 Question
E0b v2 ended with HP0-2 (b) failed: rolling friction μ_r, table friction μ_T and gravity g were not shown identifiable by any of the five original actions (F-33). CoM was only partly learnable. Do new actions, with stated extra equipment, reveal them? HP0-2's frozen outcome does **not** change, whatever happens here.

### 1.2 Actions (`src/gt/analysis/newprobes.py`), each on a fresh simulator
| Action | What the robot does | Equipment |
|---|---|---|
| inspect | weigh, tilt by 60°, shake | wrist force; *torque optional* |
| drag | press lightly and slide, two loads | wrist force |
| roll | tap and watch it coast, twice (a cylinder is laid on its side) | camera |
| vib | press and vibrate at three frequencies | wrist force |
| refdrag, refhold | drag and inspect a **reference puck** of known mass and friction | puck, wrist force |
| rock | turn a quarter turn, let go, watch | camera |

- Noise: level "expected" with T1 timing (D-148). **The torque noise is PROPOSED**, not in the approved noise model: force noise × 5 cm, i.e. 10 N·mm per sample plus a 5 N·mm offset. Sweep: 2.5, 10 and 20 cm.
- Object sizes are given to the estimator, as in E0b. Properties are drawn from the E0b priors, condition G (g varies).
- Rolling tracks are summarised by a motion model (`rockfit.py`).

### 1.3 Data and test
- 3,000 new objects per shape, seeds 510M (never used). First 2,400 to fit, last 600 to score.
- Guessing test (D-142), `robust=True`, **stacked** (`StackedGuessTest`, D-159 C): a lower bound on contraction c, i.e. the share of prior variance explained. Ridge, MLP and physics-formula guesses are weighted by 5-fold held-out performance on the training rows, and shrink to the prior mean when they learned nothing. Bootstrap 95% CI over test objects.
- **All objects count.** A failed action gives missing values (training median plus a flag). Simulator errors are dropped and reported; above 1% in any shape the run is void.
- Sets: *own* = inspect, drag, roll, vib; *own+puck*; *own+torque*; *full* = own + puck + torque; *own+rock*; *full* at three other torque-noise levels.

### 1.4 Criteria
**Shown identifiable:** lower CI ≥ 0.75, and the fit passes the sentinel gate v2 (D-152). If its gate fails, a claim is not read and counts as not shown.

| Claim | Set | Properties |
|---|---|---|
| C1 puck | own+puck | μ_T, g, m, μ_s: all three shapes |
| C2 torque | own+torque | box c_x, c_y, c_z; cylinder c_z |
| C3 rolling | own | μ_r: cylinder, sphere |
| C4 CoM by rolling | own | cylinder c_x, c_y; sphere c_ecc |

- **Primary outcome (the E0b gaps): PASS** if μ_T and g (C1, all three shapes) and μ_r (C3, both shapes) are all shown. Otherwise FAIL, naming the gaps. All parts must hold, so no multiplicity correction is needed.
- **Headline, separate, per shape:** every property of that shape is shown in *full*.
- **Other claims** are reported one by one. They are 97.5% one-sided statements with no multiplicity correction; the report says so.
- **Control:** μ_T without the puck (*own*, *own+torque*, all shapes). Only the product μ_s·μ_T affects the object; knowing it perfectly gives c = 0.097 for log μ_T (exact, computed twice independently).
  - **Leak, study VOID:** any lower CI above 0.097. The cause is then found, reported to the owner and fixed, and a new pre-registered run on new seeds is needed.
  - **Unidentified, as expected:** upper CI ≤ 0.25 and the fit passes its gate. A failed gate means the control is unread, which is reported.
  - It covers μ_T only. It cannot reveal a leak in another property.
  - False alarms: a perfect guesser that knows the product exactly would trigger the leak rule in 3.6% of draws per shape (review 25). Our fits score well below the ceiling, so the real rate should be much lower.
- **What the gate can see:** the stacked estimator shrinks to the prior mean on the two unobserved sentinels by design, so these no longer reveal overfitting. The gate catches fits that break on test objects, but can miss the loss of one predictor. In review 25's tests that only lowered scores (a false "not shown", not a false "shown"). The predictor weights are checked before reporting.
- **Rock:** helps for a shape if the paired drop in squared error for μ_r, *own* minus *own+rock*, has a 95% CI above 0 and both fits pass the gate. Differences for the CoM are descriptive.
- **Not shown never means not identifiable:** the guess is a lower bound, and no upper-side judges are run.
- A certificate with lower CI below 0.77 is reported as near the bar.

### 1.5 Predictions (ESTIMATE)
Updated after `dev4`, before the freeze; these include the risk of a gate failure. C1 all shown ~90%. C2 box ~92%, cylinder c_z ~90%. C3 each shape ~93%. C4 ~93%. Primary PASS ~85%. Headline ~85% per shape (weakest property: ζ). Control read and passed ~88%. Rock helps: sphere ~50%, cylinder ~25%, by a very small amount.

### 1.6 Disclosure
- Features, motion model, actions and sets were developed on pilots 1-3, `active1`, 600 cylinders (seeds 470M) and rehearsals `dev2` (partial), `dev3` (750 per shape, this exact analysis) and small checks at 480.5M and 491M. **The claims were chosen knowing those results.**
- `dev3`, estimate [lower CI], 600 to fit and 150 to score: μ_T ≥ 0.97 [0.96] and g 1.00 with the puck; μ_r cylinder 0.84 [0.73], sphere 0.92 [0.83]; box CoM with torque 0.89-0.94 [≥ 0.85]; cylinder c_z with torque 0.83 [0.78]; cylinder by rolling c_x 0.88 [0.81], c_y 0.80 [0.70]; sphere c_ecc 0.93 [0.87].
- **Changed after `dev3`:** (a) about 4% of cylinders had stood up again before the taps; the robot now looks and lays them down again; (b) a completed first tap is kept if the second hits the force limit; (c) the gate was the outdated fixed one, which every fit failed; gate v2 replaced it, but also failed 23 of 23 `dev3` fits, so the estimator is now stacked (review 24, finding 1; D-159 C). The `dev3` numbers above come from the old estimator. (d) After review 24, a noise-free vibration feature (press duration) was removed. A small end-to-end rehearsal on new development seeds (`dev4`, 500M, 750 per shape) follows before the freeze. **Stated before running it:** at this size the gate is expected to fail on s_mid, as it did 6 of 6 times on `dev3`, so it will probably print "not shown". It checks that the pipeline runs end to end, simulator errors, failed-action rates, standing cylinders and output files.
- **`dev4` result** (750 per shape, frozen code apart from this text): 0 simulator errors or physics warnings in 2,250 objects; roll failed in about 8%, inspect 3-7%, rock 5% (cylinder); 4 of 750 cylinders kept standing up. Gate failed in 20 of 23 fits, on s_mid and sometimes s_pos, as expected at this size. Scores [lower CI]: μ_T 0.98 [≥ 0.97] and g 1.00 with the puck; μ_r cylinder 0.95 [0.93], sphere 0.97 [0.95]; box CoM with torque 0.88-0.91 [≥ 0.83]; cylinder c_z with torque 0.89 [0.85]; cylinder by rolling c_x 0.97 [0.95], c_y 0.97 [0.94]; sphere c_ecc 0.96 [0.95]; lowest in *full* ζ 0.81-0.83 [≥ 0.77]. No leak. No criterion was changed after `dev4`.
- Removing the press-duration feature lowers ζ by about 0.04-0.05 on `active1` (sphere 0.84 [0.81]).

### 1.7 Limitations
- One simulator, single rigid objects, three shapes, known sizes, no clutter.
- `rockfit` shares the simulator's contact law, softness and mass layout (F-56). Real rolling friction may behave differently, so C3 and C4 are the least transferable claims.
- The puck is assumed perfectly known.
- "Sees" uses noisy pose, not images. The robot's own positioning uses exact poses.
- A ball's heavy side is seen by construction: it always rests on it (body −z). This makes the sphere CoM claim easier.
- `rockfit` assumes g = 9.81 while g varies; the regression can correct for it.
- Presses stop on the exact force. With 600 test objects and heavy-tailed errors, the bootstrap CI may cover slightly less than stated near the bar.
- One train/test split; certificates near the bar can change with another.

### 1.8 Independent pre-freeze review (`CLAUDE.md` checkpoint 1), 2026-12-26 (review 24)
A fresh subagent saw only the files. **Verdict: not ready to freeze.** It found no truth leak into claims C1-C4, and confirmed the laying convention by running it from both ends.

| # | Severity | Finding | Handling |
|---|---|---|---|
| 1 | BLOCKER | Gate v2 fails healthy fits at this sample size: 23 of 23 on `dev3`, 21 of 24 at 3,000 rows. The two *unobserved* sentinels fall 0.05-0.12 below ideal through overfitting; the observed ones pass | **D-159 C, approved by the owner 2026-12-26:** gate v2 unchanged; the estimator no longer has to guess from noise (§1.3). On `active1`, 3,000 objects per fit, 24 of 24 fits pass (6 data blocks, not independent) |
| 2 | MAJOR | Primary outcome, void, near-bar and rock rules were not in the code | Implemented in `verdicts()`; logic tested, including an injected leak |
| 3 | MAJOR | The control tolerated values above its exact ceiling and could pass on a broken fit | Leak rule at the exact 0.097; gate required; scope stated (§1.4) |
| 4 | MINOR | One vibration feature was noise-free (affects ζ only) | Removed |
| 5 | MINOR | Changed pipeline not rehearsed end to end | Small rehearsal before the freeze |
| 6 | MINOR | Versions and compiler not recorded | Added to the freeze record |
| 7 | MINOR | Wording; silent physics warnings | §1.7; a MuJoCo warning is now a simulator error |

**Follow-up (review 25, 2026-12-26, a second fresh subagent, after the fixes): no blocker, one major.** The stacked estimator is a valid lower bound, showed no inflation on known-answer problems, and leaves the old estimator unchanged.

| # | Severity | Finding | Handling |
|---|---|---|---|
| 1 | MAJOR | A physics warning followed by an early stop was counted as a failed action | Checked on both paths; test added |
| 2 | MINOR | The small rehearsal cannot show that the gate passes | Stated in §1.6 before running it |
| 3 | MINOR | Stacking narrows what the gate can see | Disclosed in §1.4 |
| 4 | MINOR | False-void rate of the leak rule | Disclosed in §1.4; rule kept |
| 5 | MINOR | No repository test of the verdict logic | Added |
| 6 | MINOR | The simulation checked only part of the freeze record | Checks all of it and names what changed |
| 7 | MINOR | Cost of the removed feature; unhashed unused imports | §1.6; imports unused by this analysis |

### 1.9 Freeze
Frozen 2026-12-26, before any confirmatory data existed. Record: `reports/p0/_work/new_probes/confirm_freeze.json` (18 files, versions, sample size).
- Pre-registration text (§1 up to §1.9), SHA-256: `712fc534332d086c370c4d8bb1c2f4983e27115eb8fbf121eabe9155e9aa4cc9`
- Simulation source stamp: `9398137b9a9b76a2`; 3000 objects per shape.
