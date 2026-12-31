# 19 — Phase 0 Specification: Foundations, Lab & Identifiability

**Status:** **APPROVED WITH CONDITIONS (owner, 2026-12-16). Phase 0 only**; see §9 for the binding safeguards and scope boundary. **No learning, no dataset downloads, no cloud resources in Phase 0.** Only Python/npm packages are installed (sizes verified in `13_…`).
**Revision 4 (2026-12-27): see §10**, which changes what is left to do and adds the ContextWorld preparation.
**Effort (EST):** 12–18 focused days. Rev. 2 raised it from 8–12 to 10–15 for the full property/relation space and the ambiguity study. Rev. 3 adds +2–3 days for exact-replay logging and the statistical identifiability method.
**Revision 3 (2026-12-16):** logging/replay/counterfactual specification (§2.1); simulation-based identifiability statistics (`18_…` §3); revised HP0-2/HP0-3 criteria; new HP0-7 (replay/counterfactual integrity).

---

## 1. Purpose
Phase 0 answers one question before any model is built:

> **Does our simulated lab contain hidden physics and relations that (a) behave plausibly, (b) matter for outcomes, and (c) can be revealed by experiments the agent can perform? Which ones are ambiguous, and how can the ambiguity be resolved?**

If the answers are "no", every later phase would be built on sand.

## 2. What we will build

| # | Component | Description | Verifiable output |
|---|---|---|---|
| P0.1 | Repository & environment | `git init` (local, D-121); `uv` env with Python 3.12, pinned **MuJoCo 4.1.0** (`mujoco` meta-package → `mujoco-core` wheels verified for macOS-arm64 and Linux), numpy, pytest, ruff; CI config file (runs once a remote exists) | `uv run pytest` green; lockfile committed |
| P0.2 | Scene builder | Programmatic MJCF generation of the lab: arena, walls, cameras, fixtures (ramp, scale plate with force sensor, ledge/drop zone) | Generated XML loads and steps; unit tests |
| P0.3 | Object library | Shapes (box, cylinder, sphere, capsule, prism, L/T composites; held-out hexagonal prism, wedge, torus-like composite); appearance classes (colour + texture) | Render gallery image |
| P0.4 | Hidden properties | Mass, CoM offset (hidden internal weight geom or inertial offset), sliding/rolling friction (with a **verified** friction-combination configuration), restitution and compliance via contact parameters, environment table-friction and gravity scales, world rules | Property application tests: e.g. "set μ → measured sliding deceleration ≈ μg" |
| P0.5 | Hidden relations | Attached (weld/connect), pinned-to-world (joint at hidden pivot), hinged-pair | Constraint tests: attached objects co-move; pinned rotates about the pivot |
| P0.6 | Experimenter effector | Mocap-driven probe with force/torque sensor site and a switchable "suction" attachment | Sensor reading = weight in static lift (within 2%) |
| P0.7 | Primitive library | `push`, `strike`, `lift`, `drop`, `press`, `nudge_pair`, `observe`, with a parameter schema, safety envelope (force/speed/height/workspace) and cost model | Each primitive executes on every shape; the safety filter rejects out-of-envelope actions |
| P0.8 | Logging & replay | Layered log specified in §2.1: world spec, full-state checkpoints, physics-rate controls, 20 Hz training states, sensors; ground truth isolated from agent-facing logs | HP0-7 tests: re-render parity, exact re-simulation from every checkpoint, full-episode regeneration from spec + seed + controls |
| P0.9 | Counterfactual utility | Branch from a full-state checkpoint and apply a **structure-preserving** intervention (§2.1): change property, cut/add relation, disable-and-park an object, alternative action; returns a *distribution* of outcomes over K perturbed runs | HP0-7 tests: interventions change only their target; counterfactual reproducibility; flip-rate reported |
| P0.10 | Rendering | RGB, depth, segmentation at 96 px (training) and 720p+ (videos) | fps benchmark table |
| P0.11 | First lab video | Ground-truth-only reel: each primitive on objects with different hidden properties, truth overlay (no model) | `reports/p0/lab_reel.mp4` + GIF |
| P0.12 (optional, 1–2 days) | Browser smoke test | Load one generated MJCF in `@mujoco/mujoco` 4.1.0 (npm, same version as Python, verified) under Node/headless browser; simulate 2 s; compare with Python | State divergence report. De-risks the browser demo (D-112) early |

### 2.1 Logging, replay and counterfactual specification (rev. 3)

**Why:** rev. 2 logged only positions and velocities at 20 Hz. That is enough to **re-render** frames, but not to **re-simulate** exactly, and it gave no safe way to "remove an object" for a counterfactual.

**What MuJoCo needs for exact continuation (to verify in P0.8 against the installed version's documentation):**
- positions and velocities;
- actuator activations and controls;
- mocap targets (the probe);
- active/inactive equality constraints (attachments);
- simulation time;
- the solver warm-start (affects contact results slightly).

MuJoCo exposes a full-state get/set facility for this (○: from memory, verify the exact API and flags in P0). Hidden properties live in the **model**, not the state, so the model specification is part of every log.

| Layer | Content | Rate | Purpose | Size (EST, 4 objects) |
|---|---|---|---|---|
| L-spec | `WorldSpec` (seed, generator version, all hidden θ, relations, arrangement) + compiled MJCF hash + MuJoCo version + platform | once per episode | regenerate the exact model | ~2–5 KB |
| L-ckpt | **Full integration state** checkpoint | at the start of every interaction (+ every 1 s inside long ones) | exact re-simulation and counterfactual branch points | ~1–2 KB each → ~20–40 KB/episode |
| L-ctrl | Controls/mocap targets as applied | physics rate during interactions, float32 | exact replay between checkpoints | ~20–60 KB/episode (compressible) |
| L-train | qpos/qvel (+ contacts, support graph, visibility) | 20 Hz | training data and re-rendering | ~156 KB/episode |
| L-sensor | Force/torque traces | full rate in contact windows | sensors | ~20–40 KB/episode |
| L-truth | Ground truth (θ, relations, identities) | per episode | evaluation only; **separate file**, never loaded by agent code | ~1 KB |

**Revised storage:** ~220–300 KB per 15-interaction episode before compression (rev. 2: ~180–200 KB). That is ≈ 7–15 GB uncompressed for 50k episodes and ~4–8 GB compressed. To be measured in E0e.

**Replay guarantees and their scope:**
- (a) **Bitwise** reproducibility is required only on the **same machine, MuJoCo version and build, and thread settings**.
- (b) Across platforms (Mac ↔ Linux ↔ browser WASM) only **tolerance-level** agreement is expected, and it is measured, not assumed. Training data generated on cloud machines is regenerated there from L-spec + L-ctrl, not mixed bitwise with local runs.
- (c) Every log records the version, platform and thread settings.

**Counterfactual interventions (structure-preserving, so the logged state remains valid):**

| Intervention | Implementation (PROP) | Side effects to test |
|---|---|---|
| Change a property | Edit model fields at runtime (mass, inertia, friction, contact params), then recompute derived constants where MuJoCo requires it | Derived quantities updated (e.g. inertia consistent with mass/CoM) |
| Cut / add relation | Toggle a pre-declared equality constraint (every candidate pair's constraint exists in the model but is inactive unless the relation is true) | No impulse artefacts at the toggle |
| "Remove" object | Disable its collisions (contype/conaffinity = 0), make it kinematically parked outside the workspace, zero its velocities; **no change to model structure** | No residual forces or contacts; rendering hides it |
| Alternative action | Replace the control sequence from the branch checkpoint | — |

**Chaos:** contact outcomes can flip under tiny numerical differences (teetering objects, near-ties). Counterfactual ground truth is therefore a **distribution over K = 8–16 runs** with tiny perturbations (placement ±0.1 mm, velocities ±1e-4). Queries whose outcome flips in more than 10% of runs are labelled **chaotic**. They are excluded from accuracy scoring and used only for calibration scoring.

## 3. Studies (the "experiments" of Phase 0)

| ID | Study | Method | Tests hypothesis |
|---|---|---|---|
| E0a | **Simulator fidelity & calibration** | Sweep each property; measure physical behaviour vs elementary mechanics: sliding deceleration vs μg; bounce height vs target restitution; force-indentation vs compliance; weight reading vs m·g; stack stability; interpenetration; energy | HP0-1 |
| E0b | **Identifiability matrix** | Simulation-based posterior contraction and mutual information with two independent posterior estimators, simulation-based calibration, bootstrap CIs, three noise levels, nuisance variation; Fisher information only as a cross-check in smooth regimes (`18_…` §3) | HP0-2 |
| E0c | **Ambiguity catalogue** | Reproduce cases A1–A10 (`18_…` §4; A11 is a memory case, tested in P4); global search for further ambiguous θ pairs via two-sample tests at the expected noise level; test the proposed disambiguating experiments with the E0b machinery | HP0-3 |
| E0g | **Replay & counterfactual integrity** | Tests in §2.1: exact re-simulation from every checkpoint; full regeneration from spec + controls; intervention side-effect tests; flip-rate of counterfactual outcomes across scenes; cross-platform tolerance (Mac vs Linux container, if available) | HP0-7 |
| E0d | **Relevance** | Variance decomposition: fraction of outcome variance (poses, force, events) explained by hidden variables vs observable state/action, per primitive and for the planned downstream tasks | HP0-4 |
| E0e | **Throughput & storage** | Physics steps/s (1–6 objects), render fps (96 px, 720p), bytes per episode at 10/20/50 Hz; on M1 (verified hardware) | HP0-5 |
| E0f (opt.) | **Browser parity** | P0.12 | HP0-6 |

## 4. Hypotheses, success and failure

| ID | Hypothesis | Success criterion (PROP thresholds) | If it fails |
|---|---|---|---|
| **HP0-1** | The simulator can represent each hidden variable controllably and plausibly | Sliding deceleration within 10% of μg; effective restitution controllable over ≥ 0.1–0.6; compliance controllable; weight within 2%; stacks of 3 stable for 10 s; interpenetration < 1 mm; replay deterministic | Re-tune the contact model. If a variable can't be made controllable (likely candidates: restitution vs compliance), **merge or drop it from claims** and document (D-124) |
| **HP0-2** | The theoretical identifiability table (`18_…` §2) holds in our simulator | Every cell gets a pre-registered three-way verdict (`18_…` §3.3) at the expected noise level, with calibrated estimators. **Success = the method yields a verdict (not inconclusive) for ≥ 80% of cells, and each variable in the property space is identifiable (or jointly identifiable) by at least one primitive set**. Agreement with theory is reported per cell, not as a pass percentage | Inconclusive cells: increase samples or refine the summary once, then report as inconclusive. Disagreements with theory are findings: update the table. A variable unidentifiable by all primitive sets stays as nuisance variation and is excluded from identification claims |
| **HP0-3** | Ambiguity cases exist as predicted and are resolvable by the proposed experiments | A1–A8 reproduced (the explanations are statistically inseparable under the ambiguous observation at the expected noise level). For each, ≥ 1 primitive (set) separates them, with explanation-classification accuracy ≥ 0.9 (bootstrap lower CI ≥ 0.8) | Add primitives/sensors (e.g. height-varied push), or keep the case as a documented *irreducible* ambiguity (also a valid benchmark item) |
| **HP0-4** | Hidden variables matter enough for outcomes to make learning them worthwhile | For each retained variable, ≥ 1 primitive where it explains ≥ 25% of outcome variance. For each planned downstream task, hidden variables explain ≥ 30% of success variance | Redesign fixtures/tasks (ramps, ledges, scale plate), widen ranges. **If no redesign works, escalate to the owner: the research direction is at risk** (`16_…` §3) |
| **HP0-5** | Data generation and storage fit the budget | Physics ≥ 2,000 steps/s/core with 4 objects; 96-px rendering ≥ 300 fps on M1; ≤ 200 KB per 15-interaction episode at the chosen logging rate | Lower the logging rate, shorten episodes, generate on cloud CPUs. Re-plan data volume and disk (D-109, D-122) |
| **HP0-7** | Logs support exact replay and valid counterfactuals | 100% of checkpoints re-simulate bitwise on the same machine/build; full regeneration from spec + controls matches; all intervention side-effect tests pass; counterfactual flip-rate measured and the chaotic fraction of benchmark queries < 20% | Fix logging (missing state fields); redesign interventions; if chaos is pervasive, move counterfactual queries to more stable scenarios and score them distributionally |
| **HP0-6** (opt.) | Browser physics matches Python closely enough for a faithful demo | Object pose divergence < 1 mm after 2 s on test scenes | Keep the demo server-side or recordings-only (D-112 fallback); report |

## 5. Deliverables
- `reports/p0/fidelity.md`: calibration curves, thresholds met or not.
- `reports/p0/identifiability_matrix.md` + CSV: measured matrix, joint combinations (null-space directions), comparison with theory.
- `reports/p0/ambiguity_catalogue.md`: reproduced cases, new cases found, disambiguating experiments, irreducible ambiguities.
- `reports/p0/relevance.md`: variance decomposition per variable/primitive/task.
- `reports/p0/replay_and_counterfactuals.md`: replay tests, intervention tests, flip rates, cross-platform tolerance.
- `reports/p0/noise_model.md`: the sensor-noise model and its justification (fixed before E0b runs).
- `reports/p0/performance.md`: measured throughput, storage, extrapolated dataset generation time and disk.
- `reports/p0/lab_reel.mp4` + GIF.
- Updated planning docs: `04_…`, `08_…`, `13_…`, `15_…`, `18_…`, and the decision log, with **measured values replacing estimates**.
- Test suite: lab, properties, relations, primitives, logging/replay, counterfactuals.

## 6. Decisions that depend on Phase 0 results

| Decision | Depends on |
|---|---|
| **D-124** final active property/relation set for training and claims | HP0-1, HP0-2, HP0-4 |
| **D-132** primitive library and sensor set (force/torque, impulse sensing, extra primitives) | HP0-2, HP0-3 |
| **D-133** MuJoCo contact configuration (friction combination rule, solref/solimp ranges, timestep) | HP0-1 |
| **D-109 / D-122** logging rate, dataset size, disk solution | HP0-5, HP0-7 |
| **D-137** logging layers and counterfactual implementation (confirmed or revised) | HP0-7 |
| **D-136** identifiability thresholds and noise levels for later evaluation (K3 labels) | HP0-2 |
| **D-112** demo route confidence | HP0-6 |
| **Go/no-go for P1**, and the re-estimate of the overall timeline (Q-202) | all |
| Ambiguity benchmark content (K3) | HP0-3 |
| Downstream task set (`06_…` §4) | HP0-4 |

## 7. Explicitly out of scope for Phase 0
Any neural network or training; perception; datasets beyond small study outputs; cloud resources; public repository; real-world experiments; the web demo beyond the optional smoke test.

## 8. Effort breakdown (EST)

| Work | Days |
|---|---|
| P0.1 repo/env/CI | 0.5–1 |
| P0.2–P0.5 scene, objects, properties, relations | 3–4 |
| P0.6–P0.7 effector, primitives, safety | 2–3 |
| P0.8–P0.10 layered logging, exact replay, counterfactual interventions, rendering | 2.5–3.5 |
| Noise model + E0a fidelity | 1–1.5 |
| E0b/E0c statistical identifiability + ambiguity (estimators, calibration, CIs) | 2.5–3.5 |
| E0d relevance, E0e throughput, E0g replay integrity + reports | 1–1.5 |
| P0.11 video | 0.5 |
| P0.12 browser smoke (optional) | 0–1 |
| **Total** | **12–18** |

## 9. Approval conditions (binding; owner, 2026-12-16)

**Scope boundary.** This approval covers Phase 0 only: building the simulation laboratory and testing the scientific foundations. It does **not** authorise neural world-model architecture work, large-scale data generation, or model training. (The small posterior estimators used *inside* the identifiability analysis are statistical instruments, not the project's world model, and they are trained only on Phase 0 study samples.) Phase 0 ends with a results review before any next stage.

| ID | Safeguard | How it's implemented |
|---|---|---|
| **S1** | Validate both estimators before trusting identifiability results | Estimator validation suite runs **first** (E0b-0): problems with analytically known answers (linear-Gaussian with known posterior contraction; a deliberately non-identifiable product m·μ; a categorical case; a non-smooth threshold problem). Both estimators must recover the known verdicts with calibrated CIs. Results are reported in `reports/p0/estimator_validation.md`. **If an estimator fails validation, its verdicts are not used** |
| **S2** | 8–16 perturbed runs is a starting sample, not a guarantee | Adaptive sampling: start with K=16; if the outcome-probability CI (Wilson / bootstrap) is wider than the target, double K up to a cap (e.g. 256); report K and the CI for every counterfactual query; queries still unresolved at the cap are reported as unresolved |
| **S3** | Snapshots must support the intended replay level; levels kept distinct | Three explicitly separate, separately tested capabilities: **R-VIS** visual re-rendering (needs pose state only); **R-CONT** restore-and-continue (needs the full integration state + model + controls; tested for bitwise continuation on the same build); **R-CF** counterfactual replay (R-CONT + a validated intervention + distributional outcomes). Each log records which levels it supports |
| **S4** | Scientific discipline in reporting | Every Phase 0 report states: "These results describe what is learnable **in principle** in the simulator under stated noise models, and validate the environment. They are **not** evidence that the Ground Truth model can learn these properties." Results, failures, limitations and unresolved assumptions are documented before the next stage is decided |

## 10. Revision 4 (2026-12-27): Phase 0 serves the ContextWorld goal (D-167)
Frozen results do not change. The scope boundary in §9 is replaced as follows: **Phase 0 itself still trains no world model.** ContextWorld training (`20_…`, CW1 onward) is a separate stage that starts when CW0 has passed, the GPU is confirmed and the owner says go.

### Added
| ID | Study | Question | Success (PROPOSED) |
|---|---|---|---|
| **P0-CW1** | Shortcut check, all nine tasks, Development only | Can anything without learning solve it? | Copy, current-picture-only and action-only scores for every task. Five of nine have the copy score so far |
| **P0-CW2** | Is the clue there? | Can the hidden property be read from the pictures, and from true positions? | A cross-validated best-possible score for each task, or "not shown" |
| **P0-CW3** | Official scorer on the laptop | Do we run the exam correctly? | The copy trick scores the same in the official tool and in our script |
| **P0-CW4** | Harder friction test | Does friction skill survive new pushes? | All checks in `20_…` §5 pass |
| **P0-CW5** | Novelty check and pre-registration | Is the plan fair and fixed in advance? | Independent review done before freezing |

**Progress, 2026-12-30:** all five studies have been run; see `reports/cw/cw0_report.md` §1. The pre-registration is written and reviewed; the owner decided D-171 and D-172 on 2026-12-31 (D-170 can wait until CW3).

### Kept, for Paper 1
- Relations with the richer sensors; the smallest sensor set; one confirmatory test of it (D-160).
- A short ambiguity section covering only the cases Paper 1 discusses.
- Short write-ups of simulator accuracy, exact replay and speed from existing tests.
- HP0-2 failed as pre-registered, and Paper 1 says so.

### Postponed
Full ambiguity catalogue, the full relevance study (E0d), browser check (E0f), simple insides, active choice of actions, bottle flip.

**HP0-4 (do hidden properties matter?)** is not tested by this change. ContextWorld is built so that they matter there; for our own lab the question stays open.
