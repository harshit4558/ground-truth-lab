# 06 — Interaction & Experimentation Framework

> **Updated 2026-12-27 (D-164 to D-168):** the main goal is now to beat ContextWorld; see [`20_CONTEXTWORLD_PLAN.md`](20_CONTEXTWORLD_PLAN.md), which wins wherever the two disagree. Choosing experiments is postponed. In ContextWorld the history is given.

**Revision 3 (2026-12-16):** EIG redefined as mutual information over explicit target sets (§2), with estimator, validation suite and simulator reference.
**Status:** PROP. The experimenter is a main candidate contribution (K2, `01_…` §4), so it gets the strongest baseline set. **Rev. 2:** EIG covers relation beliefs ρ_ij and the environment latent ψ as well as object properties. Added baselines: FOCUS-style latent-entropy and 2610.34711-style coverage selectors. Ambiguity cases from `18_…` §4 are scored as sub-tests.

---

## 1. Action space: a library of parameterised experiments

| Primitive | Parameters | Duration (EST) | Cost model (PROP) |
|---|---|---|---|
| `push(obj, contact_angle, direction, distance, speed)` | contact point on object perimeter; direction relative to normal; 2–10 cm; 2–10 cm/s | 1–3 s | distance × force |
| `strike(obj, contact, direction, speed)` | 0.2–1.0 m/s, short stroke | 0.5–2 s (incl. coast) | kinetic energy |
| `lift(obj, attach_point, height, hold)` | attach point; 2–8 cm; hold 0.5 s | 2–3 s | work against gravity |
| `drop(obj, height)` | requires the object attached; 3–15 cm | 1–2 s | potential energy; risk ∝ height |
| `press(obj, point, max_force)` | 1–20 N ramp | 1–2 s | force × duration |
| `nudge_pair(obj_a, obj_b)` | push A toward B | 1–3 s | as push |
| `observe()` | — | 0.5 s | ~0 |

Safety: a rejection filter enforces maximum force, speed and height and a workspace box. "Risky" actions (high drops, fast strikes near ledges) carry an extra risk cost. The experimenter optimises **information per unit cost**, which is the original Ground Truth principle (`context/01…` §3: "useful information per unit of risk, time and energy").

## 2. Expected information gain (EIG) over beliefs (ours, applied; EIG itself is classic Bayesian experimental design)

**Revised in rev. 3 (2026-12-16).** Rev. 2 defined EIG as a drop in belief entropy, computed as a Gaussian log-determinant difference. That is wrong for this model:
- (i) **adding** differential entropy (continuous properties) to discrete entropy (relation types, identity) is not meaningful, because differential entropy changes with units (kg vs log-kg) while discrete entropy doesn't, so the experimenter's preferences would depend on an arbitrary parametrisation;
- (ii) the explaining-away and identity **mixtures** have no closed-form entropy;
- (iii) "reduce all uncertainty" spends experiments on variables nobody needs.

### 2.1 Definition
For a candidate action a, a chosen **target set** V of latent variables (any mix of continuous properties, categorical relations, environment latents and identity hypotheses), and the predicted observation y:

  EIG_V(a) = I(V ; y | a, B)  (mutual information under the current belief B)

Why this definition:
- Mutual information is well-defined for mixed discrete–continuous V.
- It is **invariant to reparametrisation** of V.
- It never requires adding differential and discrete entropies.

Equivalent forms: the expected reduction in uncertainty about V, or, in **outcome space**, I = H(y | a, B) − E_{V~B}[ H(y | V, a, B) ]. The outcome-space form asks how much the competing hypotheses disagree about what will happen.

**Nuisance variables** (latents not in V) are marginalised by sampling them from B inside the predictive distributions.

### 2.2 Estimator (PROP; validated before use)
- **Primary:** nested Monte Carlo in outcome space. Sample V^(s) ~ B (s = 1..S), sample nuisances, predict y via the world model (ensemble head and aleatoric noise included), and estimate log p(y | a, B) by averaging the predictive likelihood over an inner set of J samples.
  - This estimator is consistent but **biased for finite J**.
  - Bias and variance are reported for the S, J used, and S, J are chosen by a convergence check.
- **Alternative:** a contrastive lower bound on EIG (e.g. prior-contrastive estimation, Foster et al. ○, to verify before citing), if nested MC is too slow.
- **Shortcut for Gaussian-linear cases:** the closed form is used **only** where V is all-Gaussian and the update is linear-Gaussian, and only as a speed-up checked against the general estimator.
- **Validation suite (before any EIG result is reported):**
  - (1) linear-Gaussian toy, where EIG is analytic;
  - (2) pure categorical toy, where EIG is exact by enumeration;
  - (3) mixed toy ("attached or not" × friction);
  - (4) unit-invariance test: reparametrising mass as log-mass must not change the choice.

### 2.3 Target sets (explicit, per protocol)
| Protocol | V |
|---|---|
| P-ID (identification) | all hidden properties + relations of the objects in scope (identifiable ones per `18_…`) |
| P-REL | relation variables ρ_ij |
| P-MEM | identity hypotheses + properties of the re-met object |
| P-TASK | variables weighted by **decision relevance**: expected value of information for the task (the expected improvement in task success from knowing V) rather than pure information |
| X6 targeted inquiry | a user-specified variable ("which is heaviest?") |

### 2.4 Score and search
Score(a) = EIG_V(a) / Cost(a)^λ, maximised over N candidates (N = 64–512) with CEM over continuous parameters. It is **greedy (one-step)**. A 2-step lookahead variant is tested once (E5), and myopia is reported as a limitation.

### 2.5 Separating "bad idea" from "bad model"
**X5-SIM (reference):** the same EIG computed with the **true simulator** as the predictive model and exact Bayesian posteriors by simulation, i.e. an upper reference on what EIG selection can achieve. If X5-SIM beats baselines but X5 (learned model) doesn't, the failure is the model's estimates, not the selection principle. The gap is also a direct measure of how miscalibration hurts experimentation.

**Why this is more than CEE-US/Plan2Explore disagreement:** disagreement measures *model* uncertainty about dynamics in general, so it is attracted to anything hard to predict. EIG over beliefs measures how much the experiment will teach about **this object's properties**. It should, for example, prefer `lift` for mass and `drop` for restitution (testable via the identifiability matrix, `18_…`). For ambiguity cases such as "didn't move: heavy, high-friction, pinned, or attached?", EIG should pick the disambiguating experiment (e.g. a lift) because it splits the competing explanations in the belief mixture (`03_…` §2.2).

## 3. Selectors compared (baselines are implemented in our framework for fairness)

| ID | Selector | Source |
|---|---|---|
| X0 | Random (uniform over primitives/objects/params) | — |
| X1 | Round-robin fixed protocol ("push, lift, drop each object") | hand-designed baseline, a strong "scientist's checklist" |
| X2 | Model disagreement (ensemble variance of predicted outcomes) | Plan2Explore ○ / CEE-US ✔ style |
| X3 | Prediction-error-seeking (self-model of the world model's errors) | Haber et al. 2018 ✔ style |
| X4 | γ-Progress curiosity | Kim et al. 2020 ✔ |
| **X5** | **EIG over beliefs / cost (ours)** | — |
| X6 | X5 with a target property (goal-directed inquiry) | ours |
| X5-SIM | EIG with the true simulator as model (reference, sim only) | ours |
| ORACLE | Picks actions using true θ to maximally reduce probe error | upper reference (sim only) |

## 4. Protocols

### P-ID: property identification (H4)
New world → T experiments (T ≤ 20) → after each step measure: belief NLL of the true θ (via probes), probe error per property, predictive NLL on a fixed set of held-out query interactions, cumulative cost. Primary metric: **interactions (and cost) to reach the target identification accuracy**.

### P-TASK: property-dependent downstream tasks (H7)
| Task | Depends on | Success |
|---|---|---|
| Slide-to-target: strike an object so it stops inside a target zone | μ, mass | final distance < 3 cm |
| Sort-by-weight: place the heaviest object on the scale plate | mass | correct object |
| Topple-or-slide: push so that a tall object does (or doesn't) topple | CoM, μ | correct outcome |
| Free-the-object: move an object that may be attached/pinned | relations | moved > 5 cm |
Protocol: (a) plan directly with prior beliefs; (b) experiment for budget T, then plan. Planner: CEM/MPPI over the world model, sampling property hypotheses (risk-aware: optimise expected success).

### P-MEM: re-encounter (H5): see `07_…`.

### P-REL: relation discovery (H9)
Worlds with hidden attachments/pivots. Metric: relation-belief AUROC vs truth after T experiments, for selectors X0–X6.

## 5. Implementation notes
- Selection is evaluated in **closed loop** in the lab (the real benefit of having our own environment, as opposed to fixed datasets).
- Imagination cost (EST): N=256 candidates × S=16 hypotheses × 5 heads → ~20k forward passes of a ~5 M-parameter model. Batched on GPU this is ≪ 1 s; on M1 CPU about 1–3 s per decision. Acceptable offline. The browser demo uses N=32, S=8.
- Greedy one-step selection first. Two-step lookahead is a possible extension if greedy is myopic (e.g. "lift before drop").

## 6. Known pitfalls and controls
- **Noisy-TV problem:** model disagreement chases chaotic outcomes. EIG on beliefs should be immune. We include worlds with a "chaotic" fixture (randomised bumper) to test this explicitly (cf. Kim et al. white-noise problem ✔).
- **Distribution shift:** the world model is trained mostly on random interactions, and active selection visits different states. Measure model error on active vs random data. Mitigation: periodically add the agent's own experiments to training (closed-loop data collection, `08_…`).
- **Cost gaming:** an unbounded EIG/cost ratio favours near-zero-cost no-ops. `observe` gets a minimum cost floor.
