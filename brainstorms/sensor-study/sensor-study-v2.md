# Sensor study (E0s): plan, v2 (2026-12-26)

**Status:** PROPOSED plan, waiting for the owner (D-160). Nothing is built. Research behind it: `sensor-study-v1.md` and §2 here.
Labels: **V** = read on the source page; **S** = from a model-made summary, re-check before quoting; **M** = measured here; **I** = own reasoning.

> Scope (S4): results will say what is learnable in principle in the simulator under stated sensor models. They are not evidence that a learned model or a real robot can do it.

## 1. Question
**For every hidden property and relation studied so far: which sensors, at what quality, are needed to know it?** Then: what is the smallest sensor set that shows all of them?
Secondary (owner, 2026-12-26: helpful, not the goal): can simple insides be told apart? The baseline is E0c-N (F-58).

## 2. What the second research pass added
- **Real wrist sensors differ hugely.** Robotiq FT-300: "3.6N" (X, Y) and "1.5" N (Z) signal noise, torque "0.06N.m" and "0.09N.m" (V, [Robotiq](https://blog.robotiq.com/what-is-the-sensibility-of-our-ft-sensors); conditions not stated). We assume 0.2 N and 10 N·mm. Its torque noise is 6-9 times ours, and beyond our worst tested level (40 N·mm at 20 cm), where box CoM already failed. An ATI Mini45 resolves about 1.3 N·mm (V, v1 §2). So results must be tied to sensor classes.
- **Real pushing with touch + camera:** normalised errors about 0.20 mass, 0.18 friction, 0.11 CoM, 0.15 inertia on new objects (S, [Push to know](https://arxiv.org/html/2308.01001)).
- **Hidden weight by shaking, real hardware:** direction of a 100 g hidden payload right in 78 of 80 trials, 54 of 80 at 20 g (V, [Shake to Learn](https://arxiv.org/html/2609.20970)).
- **Ultrasound fingertip:** material 99.2% (V); contents of nine containers shown only qualitatively (S, [UltraTac](https://arxiv.org/html/2508.20982)).
- **X-ray data of real insides:** 1,000 objects, 148 categories, checked with 20 CT scans; mean density error against CT 48% for non-metal (V, [XDen-1K](https://arxiv.org/html/2512.10668v1)). Useful later for realistic insides; licence and size not checked.
- **Sounds alone are ambiguous:** different small cavities can shift a frequency equally (S, [Movchan 2001, via search](https://doi.org/10.1088/1742-6596/490/1/012057); source attribution to re-check).
- **Closest framing found:** a survey separates sensitivity from identifiability and warns that some ambiguities are structural (V, [2612.00636](https://arxiv.org/html/2612.00636v1)). No systematic sensor-by-property identifiability study turned up in three searches. That is **not** a novelty claim; a proper search is step 1.
- Not found: accuracy of touch-based friction, tracker error in mm, Bota SensONE noise.

**Feasibility of tapping (M, scratch code, one 8×6×5 cm plastic box, coarse grid):** lowest five tones in kHz.

| Inside | Mass | Tones |
|---|---|---|
| Solid | 264 g | 5.63, 7.31, 7.82, 9.20, 9.43 |
| Hollow, centred | 224 g | 5.36, 6.49, 6.91, 7.04, 7.36 |
| Hollow, off-centre | 224 g | 5.39, 6.47, 6.79, 6.84, 7.57 |
| Steel lump on one side | 291 g | 5.66, 7.33, 7.85, 9.27, 9.49 |

Tapping sees holes and hardly sees the lump (≤ 1%); weighing and balance see the lump but cannot tell a centred hole from lighter material. They complement each other (I). The solver matches beam theory within 2% and takes 1-5 s per object on the coarse grid. A finer grid changed solid tones by under 1%; hollow sizes were not comparable between grids.

## 3. Sensors to test
| Code | Sensor | Levels | In MuJoCo? |
|---|---|---|---|
| S0 | Camera pose 10 Hz + wrist force (today) | expected | yes |
| S1 | Wrist force **and** torque | precise / our current assumption / FT-300-like | yes |
| S2 | Fast tracking (motion-capture type) | rate and noise levels | yes |
| S3 | Touch pads: local force, shear, slip | 2-3 | partly |
| S4 | Accelerometer on the gripper | 2 | yes |
| S5 | Depth camera: **size no longer given** | 2 | noise model |
| S6 | Tap + contact microphone | tone error levels | no, separate vibration calculation |
| – | X-ray / CT | only as the answer key in a real test | – |

**Known trap for S3 (I):** a touch pad measures friction between *finger* and object, not between *object and table*. In our simulator the probe's friction is a fixed constant, so today touch could reveal nothing about μ_s, and changing that is a modelling choice to make openly.

## 4. Stages
1. **Sensor models.** Proper literature and novelty search; one noise table with a source or an ESTIMATE label for every number. Pessimistic, typical and good level per sensor.
2. **Honest baseline.** Remove today's free help: known size, noise-free probe position, perfect puck, no force-scale error. Re-score E0c-N's properties. Some may drop; that is a result.
3. **Re-test everything.** Five original and the new actions, all properties, plus contact properties (bounce, stiffness, damping) and relations (attached, pinned), on S0-S5. Output: a **sensor × property map** beside the frozen E0b and E0c-N results, which stay on record.
4. **Smallest sensor set.** Cheapest combination that shows everything; what each sensor adds; whether a better sensor can replace the puck. (Expected no for μ_T: only μ_s·μ_T acts on the object.)
5. **Simple insides (secondary).** Box first: solid, hollow, hidden weight. Compare forces only, tapping only, both. Inertia as a new property. Can be cut without harming stages 1-4.
6. **Confirmatory test.** Pilots, pre-registration, independent review, freeze, fresh objects, second review, report, D-132 proposal (sensor set).

Each of 2-5 is exploratory; only 6 makes claims.

## 5. Rules
- Same identifiability method: stacked guess lower bound, 0.75 bar on the lower CI, gate v2, leak controls. "Not shown" never means "not identifiable".
- Frozen outcomes never change.
- No learned world model, no large downloads, no paid services. Lab equipment only for the final real test.

## 6. Cost (ESTIMATE)
About 6-8 hours of computer time in total on the Mac, in separate runs. Basis: E0c-N took 84 min for 9,000 objects; the re-test needs roughly twice the actions; tapping adds about an hour at 9,000 objects. Disk: tens of MB.

## 7. Risks
| Risk | Handling |
|---|---|
| Sensor numbers are vendor claims | Levels, not single values; label sources |
| Many sensor × property combinations | Few pre-registered claims; the rest descriptive |
| Simulated touch differs from real touch | Report S3 separately; no transfer claim |
| Tapping model too clean (clamping, damping, material scatter) | Add these as noise; unknown stiffness; keep it secondary |
| Scope growth | Stage 5 is first to be cut |
