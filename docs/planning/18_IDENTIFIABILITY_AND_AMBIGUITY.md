# 18 — Identifiability & Ambiguity

**New in revision 2 (owner review point 3); method revised in revision 3 (§3: simulation-based, noise-specified, three-way verdicts); A11 added.** The **full proposed property space stays in the research design**. This document sets out which properties and relations can, in principle, be identified by which experiments, which combinations are **ambiguous** (different physics, near-identical observations), and how Phase 0 measures this in our simulator.
**Status:** theory = standard mechanics (○ unless cited). Every cell is a **hypothesis about our simulator** until Phase 0 measures it (`19_…`).

---

## 1. Property and relation space (kept in full)

| Level | Variable | Symbol | Notes on simulation (MuJoCo) |
|---|---|---|---|
| Environment | Table friction scale | μ_T | Per-world |
| Environment | Gravity scale | g | Per-world (unfamiliar-environment tests) |
| Environment | Appearance→property rule | R | Per-world mapping |
| Object | Mass | m | `mass` / density |
| Object | Sliding friction | μ_s | **Caution ○:** MuJoCo combines the two contacting geoms' friction (by default the element-wise maximum, unless `priority`/explicit contact pairs are set). An object's "own" friction is only meaningful under a defined combination rule. P0 must verify the rule and fix the design (e.g. per-pair friction via explicit `<pair>` or priority) |
| Object | Rolling/torsional friction | μ_r | Matters for spheres/cylinders. Otherwise near-irrelevant |
| Object | Restitution (bounciness) | e | **No native coefficient ○**. Emulated through contact `solref`/`solimp` (stiffness/damping). Mapping to effective e must be calibrated in P0 |
| Object | Centre-of-mass offset | c | Via `inertial` pos or a hidden internal weight geom |
| Object | Compliance (softness) | k | Also via `solref`/`solimp`. **Shares parameters with restitution**, so the two are coupled in the simulator itself (see A6) |
| Relation | Attached (rigid/soft) | ρ=att | weld / connect equality constraints, or tendons |
| Relation | Pinned to world | ρ=pin | joint to world at a hidden pivot |
| Relation | Hinged to another object | ρ=hinge | hinge joint between objects |
| Relation | Support / contact | — | **Observable from geometry + physics**; not hidden, but must be *perceived and represented* |

## 2. Identifiability by experiment (theory; each cell to be measured in P0)

✓ identifiable · J jointly identifiable only as a combination · ~ weakly/partially · ✗ not identifiable (given the stated sensors)

Sensors assumed: vision (object poses over time) and effector force/torque + effector pose.

| Primitive (sensors) | m | μ_s | μ_r | e | c | k | μ_T | g | attached | pinned |
|---|---|---|---|---|---|---|---|---|---|---|
| Slow push, vision only | ✗ | ✗ | ~ | ✗ | ✓ | ✗ | ✗ | ✗ | ✓ (co-motion) | ✓ (rotation about pivot) |
| Slow push + force | J (μ_s·m·g) | J | ~ | ✗ | ✓ | ✗ | J | J | ✓ | ✓ |
| Constant-force push at ≥ 2 force levels | ✓ | ✓ (given g) | ~ | ✗ | ~ | ✗ | J with μ_s | J with m | ✓ | ✓ |
| Strike (kinematic, high-speed effector) + coast, vision | ✗ (post-impact speed ≈ independent of m if the effector is kinematic) | ✓ (deceleration = μ·g) | ✓ (rolling objects) | ~ (effector–object bounce) | ~ | ~ | J | J | ✓ | ✓ |
| Strike + force (impulse) | ✓ (impulse / Δv) | ✓ | ✓ | ~ | ~ | ~ | J | J | ✓ | ✓ |
| Lift & hold + force | ✓ (weight = m·g, given g) | ✗ | ✗ | ✗ | ✓ (tilt/torque) | ✗ | ✗ | J with m | ✓ (other object rises) | ✓ (lift fails) |
| Drop (vision: bounce height, contact duration) | ✗ | ~ (post-bounce slide) | ✗ | ✓ (via calibrated contact params) | ~ (tumble) | J with e | ✗ | ✓ (fall time) | — | — |
| Press + force (force vs indentation) | ✗ | ✗ | ✗ | ~ | ✗ | ✓ | ✗ | ✗ | — | ✓ |
| Nudge pair (push A into B), vision | J (mass ratio) | ~ | ~ | ~ | ~ | ~ | ~ | ✗ | ✓ | ✓ |

**Key theoretical facts behind the table (○, standard mechanics):**
- **Quasi-static pushing:** with uniform Coulomb friction, motion depends on the pressure distribution (CoM) and pusher–object friction, but not on total mass or on the magnitude of μ_s (Mason 1986; Lynch & Mason 1996). So slow-push kinematics cannot give m or μ_s.
- **Sliding deceleration** a = μ·g, independent of mass. A coasting object reveals μ_s (if g is known) but not m.
- **Weight** gives m·g. Mass and gravity separate only when g is known or measured independently (e.g. fall time).
- **A kinematic (infinitely stiff, position-controlled) effector** imposes velocity regardless of mass. Mass only appears in the **force** it needs. Force sensing is essential for mass (D-008 carried over).

## 3. The identifiability matrix as a measurement (Phase 0 method; revised in rev. 3)

**Scope of the question.** Phase 0 measures identifiability **in principle**: what an ideal estimator could learn from a primitive's observations under a stated sensor-noise model. Whether **our learned model** achieves it is a separate question, answered in E2/E5. Results must never conflate the two.

**Why rev. 2's method was revised:** it relied on local Fisher information from finite-difference derivatives. Contact dynamics are **non-smooth** (stick/slip transitions, impacts, toppling thresholds), so derivatives are unreliable exactly where the interesting cases are. Its noise model and decision rules were also unspecified, and MuJoCo is deterministic, so without injected noise everything looks identifiable.

### 3.1 Noise and nuisance model (must be fixed before any measurement)
| Source | Model (PROP, values set from sensor specs used in training data) |
|---|---|
| Object pose (from perception or markers) | Gaussian, σ_pos ∈ {1, 3, 10} mm, σ_rot ∈ {1, 3, 10}° (three noise levels: optimistic / expected / pessimistic) |
| Effector force/torque | Gaussian, σ_F ∈ {0.05, 0.2, 1.0} N, plus a small bias drift |
| Initial conditions | Small jitter of object placement (±1 mm, ±1°) and probe start, to expose chaotic sensitivity |
| Nuisance variation | Shape, size, placement, other objects' properties, sampled from training ranges |

**Every identifiability result is reported at all three noise levels.**

### 3.2 Primary method: simulation-based posterior contraction
For each primitive (and primitive set) P and each shape class:
1. Draw M ≈ 2,000–10,000 samples θ ~ prior (incl. nuisances) and simulate noisy observations y. Observation y is a **fixed, pre-declared summary**: pose trajectory at 10 Hz plus a force-trace summary. Sensitivity to the summary choice is reported with one alternative summary.
2. Fit a posterior estimator q(θ | y). Two independent estimators are used so conclusions don't hinge on one:
   - (a) a small neural posterior estimator (mixture density network), trained on M − holdout;
   - (b) a non-parametric k-nearest-neighbour / rejection posterior. *Implemented as ABC with local-linear regression adjustment, a degrees-of-freedom residual correction, and k chosen by held-out log score (E0b-0, R2-c/d).*
3. Validate the estimators with **simulation-based calibration** (rank statistics of the true θ under q, ○ Talts et al. 2018, to verify before citing). An uncalibrated estimator invalidates the cell. *Calibration is checked per cell, using the criteria validated in E0b-0 (`reports/p0/estimator_validation.md` §1.3 and R2-a).*
4. Per variable θ_j report:
   - **posterior contraction** c_j = 1 − Var_post / Var_prior (averaged over held-out samples);
   - an estimate of the **mutual information** I(θ_j; y);
   - **bootstrap 95% confidence intervals** for both. *For contraction, the verdict interval is the bootstrap CI **widened by δ = 0.05 on each side** to cover estimator approximation bias. The bootstrap alone gave overconfident verdicts in E0b-0 (F-16).*
5. Detect **joint-only** identifiability from the posterior correlation structure: strongly correlated pairs (|corr| > 0.8) with low marginal contraction but high joint contraction (e.g. log m and log μ_s under slow push + force).

### 3.3 Decision rule per cell (pre-registered; three-way verdict; revised 2026-12-17 after E0b-0)
| Verdict | Rule (PROP thresholds; owner approves with D-136) |
|---|---|
| **Identifiable** | lower 95% CI of c_j ≥ 0.75 at the *expected* noise level, with both estimators calibrated in the cell and agreeing |
| **Not identifiable** | upper 95% CI of c_j ≤ 0.25 |
| **Joint only** | marginal lower CI < 0.75; best linear combination lower CI ≥ 0.75; the variable loads ≥ 0.3 on it together with at least one other variable; mean posterior \|corr\| > 0.8 with another variable. *Revised in E0b-0 (F-17): a perfect product ambiguity gives marginal c = 0.50, so the original rule ("marginal not identifiable") could never fire* |
| **Partial** | between the thresholds, CIs not overlapping either |
| **Inconclusive** | CIs straddle a threshold, or the estimators disagree, or calibration fails. Reported as such, never rounded up |

*All CIs above are the δ-widened intervals (§3.2 step 4). Every definite verdict requires both estimators to be calibrated in the cell and to agree (D-139). Order of checks: calibration → identifiable → joint only → not identifiable → partial → inconclusive. Each report gives the inconclusive count per cell and its reason, and states the D-139 limitation: higher inconclusive rates are expected on strongly identified or correlated posteriors.*

Comparison with theory (§2) is reported cell by cell: agree / disagree / inconclusive. Every disagreement gets an explanation, and there is **no single aggregate pass percentage**.

### 3.4 Secondary methods
- **Local Fisher information** (finite differences, F = Jᵀ Σ_y⁻¹ J) only in smooth regimes (e.g. coasting, static weight), and as a cross-check. Cells where it disagrees with §3.2 are flagged, not resolved in favour of the derivative method.
- **Global ambiguity search:** for sampled θ, search for θ′ far apart in the parameter space (> 30% of range on some variable) whose noisy observation distributions overlap. A two-sample test (e.g. classifier two-sample test) fails to separate them at the expected noise level. Found pairs feed the ambiguity catalogue (§4).
- **Set identifiability:** repeat §3.2 for primitive sets ({slow push, lift}, …) to find the smallest sets that make each variable identifiable. This is the reference for the experimenter (E5) and X5-SIM (`06_…` §2.5).

### 3.5 Compute (EST)
~10 primitive/set configurations × 5 shape classes × ~5,000 simulations × ~2 s simulated each → ~500k short simulations ≈ 10–30 CPU-hours on the M1 (to be measured in E0e). Posterior estimators are small (minutes each on CPU).

## 4. Ambiguity catalogue (cases to construct and test)

| ID | Observation | Competing explanations | Disambiguating experiment(s) |
|---|---|---|---|
| A1 | Object doesn't move when pushed with bounded force | (a) heavy, (b) high friction, (c) pinned to table, (d) attached to a heavy/fixed neighbour | Lift (weight; pinned = lift fails; attached = neighbour rises); push a neighbour (attachment); constant-force at two levels separates (a)/(b) |
| A2 | Object rotates while pushed through its centre | (a) CoM offset, (b) pinned at an off-centre pivot, (c) patchy table friction (if enabled), (d) attached to a neighbour on one side | Lift-tilt (CoM); rotation centre consistency across pushes (pivot); push from other sides; move object to another table region |
| A3 | Object slides less far after a strike than another | (a) higher μ_s, (b) higher rolling resistance (round objects), (c) lower environment μ_T for the other's region, (d) mass difference with *force-limited* strike | Strike with force sensing (impulse); swap positions; compare with a known reference object |
| A4 | Every object seems "slippery" | (a) all objects low μ_s, (b) environment μ_T low | Hierarchical inference across many objects; known reference object; R-world prior |
| A5 | Weight reading lower than expected | (a) lower mass, (b) lower gravity scale g | Drop fall time (g) |
| A6 | Drop barely bounces | (a) low restitution, (b) high compliance (soft absorbs energy). **In MuJoCo both come from shared contact parameters** | Press (force vs indentation → compliance); then bounce height → restitution given compliance. If the simulator can't decouple them, merge into one "contact softness" variable and document it |
| A7 | Two objects move together | (a) attached, (b) one simply pushed the other (contact), (c) friction between stacked objects | Pull apart (lift one); push away from contact direction |
| A8 | Object tips/topples under a push | (a) CoM high/offset, (b) high μ_s (sticks and tips), (c) push height | Vary push height; lift-tilt |
| A9 | Identical-looking objects behave differently | Different hidden properties (memory must not trust appearance) | Any informative primitive; tests memory (P-MEM-2) |
| A10 | Behaviour contradicts the appearance prior | (a) misleading world rule R, (b) unusual object within a consistent rule | Test several objects of the same look class (environment-level rule inference) |
| A11 | A remembered-looking object behaves differently than remembered | (a) same object, properties changed, (b) a different, identical-looking object, (c) the memory was wrong (earlier misidentification), (d) noise/insufficient evidence | Compare physical evidence against *other* stored entries and the appearance prior; context (location, continuity); with no alternative candidates and weak evidence, (a) vs (b) may be **irreducible**, and the belief must say so (`07_…` §2.1) |

**How the model handles ambiguity:** the belief module's explaining-away mixture (`03_…` §2.2) must keep several explanations alive until a disambiguating experiment is performed. **Test:** on A-cases, after only the ambiguous observation, the belief should put substantial mass on each true-compatible explanation (measured as posterior coverage of the true explanation, and *not* collapsing to a wrong one). After the disambiguating experiment, it should concentrate correctly. The EIG experimenter should **choose** the disambiguating experiment more often than baselines (H4 sub-test).

## 5. How identifiability enters the evaluation (K3)
- Each world in a test split has a **per-variable identifiability label** given the executed experiments (computed by the §3 method on the true θ).
- Belief accuracy is reported **separately for identifiable vs non-identifiable variables**. For non-identifiable variables the correct behaviour is *calibrated uncertainty*, not accuracy.
- Experimenter evaluation counts how often the chosen experiments make a target variable identifiable.

## 6. Decisions that depend on this document (via Phase 0)
- Final **active property set** for training data (D-124 revised): variables proven unidentifiable by *every* primitive set, or uncontrollable in MuJoCo, are reported and either merged (e.g. A6) or removed from *claims*. They stay in the simulator if useful as nuisance variation.
- Sensor set (force/torque required? yes, expected) and primitive library (does it need constant-force pushes, impulse sensing, height-varied pushes?).
- MuJoCo contact configuration (friction combination rule, solref/solimp ranges).
