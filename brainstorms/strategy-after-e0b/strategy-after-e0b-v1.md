# Strategy after E0b v2: research scan and new ideas

## Quick Context
- **What this is:** a whole-project strategy brainstorm requested by the owner after E0b v2 (2026-12-20), connected to the existing plan (`docs/planning/00–19`) and earlier brainstorms.
- **Inputs:** a scan of late-2025 to Dec-2026 research on hidden-physics world models, active experimentation, simulation-based inference and identifiability, plus what E0b v2 taught us.
- **Goal:** find a better or sharper strategy, using concrete inspiration from recent work.

**Status:** Exploring (v1).

**Success criteria:**
- a ranked shortlist of strategy changes, each with a reason, a cost and a first cheap test;
- the decisions the owner must make, logged as PROPOSED;
- no change to the plan without owner approval.

---

## Session Log

| Version | Date | Duration | Energy | Mode | Methods used | Summary |
|---|---|---|---|---|---|---|
| v1 | 2026-12-20 | ~1 h | Deep | Connected | Literature scan, First Principles, Pre-mortem, Steelman, Weighted Scoring | Closest new work mapped; 14 ideas; ranked shortlist; 4 owner decisions proposed |

**Source reliability.** Every paper below was seen through **abstracts or search snippets only (◐)**, not full text. Numbers quoted from them are as the snippets state them and must be checked before any citation (CLAUDE.md: no unverified claims as facts).

---

## 1. What the latest research says (map)

### 1.1 Closest to us: "does the world model actually contain the hidden physics?"
| Work | What it does (◐) | What it means for us |
|---|---|---|
| **What Can Latent World Models Know?** (arXiv 2607.27017, Jul 2026) | A "certificate-gated" protocol: first confirm each physical parameter is recoverable from the raw observations, then test whether the trained latent contains it. Finding: *inputs limit what can be known; prediction targets decide what is retained*. Adding touch as a prediction target lifted stiffness decoding from ≈ 0 to R² ≈ 0.50. More data only improves parameters already acquired. Sim (POKEWORLD) + real (RH20T) | **Highest relevance, partial scoop risk.** Their "certificate" is what our E0b matrix provides, per action and noise level. The target finding matches E0b: force (F) summaries identify mass and stiffness; vision (V) mostly does not |
| **Understanding the limits of latent world models** (arXiv 2610.37588) | Argues current world-model objectives fail to invert the data-generating process | Supports explicit belief variables over hoping the latent "learns physics" |
| **PhysiCalWorld** (2610.30125; already in `01_…`) | Physics descriptor token from an interaction clip; lists active exploration as future work | Already our main comparator |
| **JaCA** (2612.16033) | Infers hidden conditions from the world model's **own Jacobian** (residual + Jacobian + precisions), with no separate context encoder | An alternative belief-update mechanism to our planned neural-process encoder |
| **IMPULSE** (2610.23968) | Three pushes as a "contact memory" improve a V-JEPA 2-feature predictor's 1 s forecasts by ≈ 12% on new objects (pre-specified held-out test) | **A very cheap baseline that our experimenter must beat:** a few fixed probes plus memory |
| **When does latent prediction error support physical-surprise claims?** (2611.01815, NeurIPS 2026) | Prediction error is **not** a reliable surprise signal: impossible events can give *lower* error than possible ones | **Threat to our planned "surprise-based change detection"** for memory. Use belief-based tests instead of raw error |
| **Diagnose, Recover, Certify** (2609.20304) | Hidden dynamics change; one targeted probe localises the fault before deciding to recover or abstain | Inspiration for the memory and "physics changed" part: diagnose with a targeted experiment |

### 1.2 Choosing experiments
| Work | What it does (◐) | Meaning |
|---|---|---|
| **Kruzliak et al.** (2404.07344, IROS 2024) | A real robot estimates mass, volume and stiffness, choosing actions by EIG over a Bayesian network; code and data public | **Direct prior art for our experimenter.** Must be cited and compared; our difference has to be learned beliefs, relations and memory |
| **Deep Adaptive Design for mechanistic models** (2603.16146, CDC 2026 submission; code github.com/arno-papers/CDC2026) | An amortised experiment-design *policy*: ≈ 30% lower posterior error than the best static design, 24 µs per decision | A learned experimenter can be cheap at run time. A candidate for P3 instead of online EIG planning |
| **RSS 2026** (roboticsproceedings rss22/p137) | EIG via Fisher information, focusing on **identifiable parameter directions** | Matches our "joint only" finding: plan on identifiable combinations |
| **Learning What Matters** (2605.12084) | Classical experiment design needs an expert-chosen parameter set; **nuisance parameters remain open** | Our μ_T and g are exactly nuisance parameters |
| **Physical AI through Touch** survey (2612.00636) | Information-maximising actions can be the wrong choice (fragile objects, risk). Weigh information against task value and cost | **Cost-aware EIG.** Our strike aborts (force limit) are a natural cost |
| **SPI-Active** (2025; secondary source only) | Probe where simulation and reality disagree most; reported 42–63% lower error than passive identification | Real-world track idea (P8) |

### 1.3 Inverse physics through a simulator
| Work | What it does (◐) | Meaning |
|---|---|---|
| **D-REX** (2603.01151) | Mass from robot pushes with a differentiable engine and Gaussian-splat geometry | A "physics-in-the-loop" baseline for real objects |
| **PersistGS** (2606.03479) | Notes that mass and contact stiffness are strictly degenerate in its contact model, so it fixes mass | Independent confirmation that our joint-only cells are real physics, not estimator failure |
| **MOSIV / ReconPhys / MASIV** | Multi-object or single-video property identification via differentiable MPM or spring-mass simulators | A route for P5/P8 perception: video → geometry → simulator inversion |

### 1.4 Agents that do science
| Work | What it does (◐) | Meaning |
|---|---|---|
| **DiscoverPhysics** (2605.26087) | LLM agents design experiments in black-box simulated worlds (N-body, 11 public worlds); scored on prediction and explanation | An **"LLM scientist" baseline/demo** for our lab |
| **Model Discovery Agent** (2608.09696) | LLM-assisted Bayesian experiment design to discover mechanistic world models | Same direction |
| **Interactive Physical Reasoner** (2511.15407); **"Can VLMs learn intuitive physics from interaction?"** (ICML 2026) | Interaction training can teach shortcuts, not physics (towers) | Pre-mortem warning: our model could learn shortcuts too. Held-out probes are essential |

### 1.5 Benchmarks crowding the space
- **PhysicsLENS** (2610.01162): visible plausibility does not equal hidden-property grounding.
- Also: **Physion++**, **CaveBench** (2611.32251), **PhysicsMind** (2601.16007), **World Models' Last Exam in Physics** (2610.08791), **PhyGround** (2605.10806).
- **Gap we can own (PROPOSED; still to verify):** none of these, as far as the snippets show, labels each query with **whether the answer is learnable from the allowed actions at the stated noise level.** That is exactly what E0b produces.

### 1.6 Identifiability theory
- 2026 causal-representation-learning work (2603.14483, 2603.25796, 2610.07028) agrees that **interventions and environment variation are the main lever for identifiability**, and that predictive accuracy alone does not show the latent is the physics.
- **Meaning:** our failures on μ_T and g are fixable by *design* (new interventions), not by more data. E0b v2's re-run confirmed more data does not fix them.

---

## 2. First principles: what is Ground Truth *for*?
Stripped down, the project makes three claims:
1. **What can be known:** which hidden properties each experiment can reveal (E0b: largely done).
2. **Knowing:** a small model holds calibrated, per-object beliefs about those properties (P2).
3. **Finding out:** an agent chooses experiments that reveal them efficiently (P3).

The 2026 literature is converging on claim 2 (PhysiCalWorld, JaCA, IMPULSE, 2607.27017) but treats claim 1 only informally (2607.27017's certificate). Claim 3 has prior art (Kruzliak 2024; DAD), but not with learned per-object beliefs and relations. **Our strongest, least-crowded asset is claim 1 tied to claim 3:** the identifiability map tells the agent which experiments *can* reveal what, and the benchmark tells evaluators which questions are *answerable*.

---

## 3. Ideas (14)

### A. Reposition the contribution
- **I-1: Certified-learnability benchmark (Developing, strong).**
  - Every benchmark query carries an E0b-style certificate: identifiable, partial, joint, not shown, for the actions allowed and the noise level.
  - Models are scored against the certified ceiling, not against "perfect". This answers 2607.27017's question per query and per action budget.
  - *Why it matters:* it is evaluation infrastructure nobody else has (to verify); it converts E0b from a gate into a contribution.
- **I-2: Two-paper strategy (Developing).**
  - **Paper A** (after Phase 0 plus a small extension): "What can be learned by poking?": the identifiability atlas, the ambiguity catalogue, certified benchmark v0, and **experiment-design baselines that need no neural world model** (I-5, I-6).
  - **Paper B** (later): the world model and experimenter evaluated against the certificates.
  - *Why:* de-risks the 116–177-day plan; gives a showable, publishable result months earlier; reduces scoop risk.
- **I-3: Lean into force/touch (Developing).** E0b and 2607.27017 independently say prediction *targets* decide what is learned. Make force/torque a first-class **prediction target** in the world model (P2), not only an input. Cheap to add to the design now.

### B. Fix the E0b failures by design, not by data
- **I-4: Fixture-based primitives to make g and table friction identifiable (Developing, cheap, Phase 0-compatible).**
  - *g:* free-fall time t = √(2h/g) does not depend on mass. From 8 cm, ±20% g changes t by about ±13 ms, invisible at 10 Hz poses (ESTIMATE).
    - Options: a "drop from the ledge" primitive (greater height), or impact timing from a force or contact signal, or a modest camera-rate change.
  - *μ_T:* table friction is confounded with object friction because every surface shares the table scale (`builder.py`: object–fixture μ = μ_obj·table_mu_scale).
    - Add a **reference surface** with a known, different friction (e.g. a rubber mat fixture). Sliding on both separates μ_obj from μ_T.
  - The ramp, ledge and scale plate already exist in every scene but are unused by any primitive.
  - *First test:* a noise-free Fisher/regression check on ~500 objects before any pre-registration.
  - **This is the most direct way to turn HP0-2 (b) into a pass in a v3**, and it follows the CRL lesson that interventions, not data, fix identifiability.
- **I-5: Information-per-action atlas from existing data (Refined, nearly free).**
  - We already have single-primitive and pair contractions per property (E0b v2).
  - Compute a greedy best-next-experiment table: e.g. "lift first (mass 1.00), then push (μ_s), then press (τ)". Compare fixed, random and greedy sequences in bits or contraction gained per action.
  - This is the "Phase 0 experimenter" with **no neural model**, and the yardstick any learned experimenter must beat.
- **I-6: Cost-aware experiment choice (Raw).** Weigh information against risk and cost (aborts, force, time), per the touch survey. A strike that aborts 5% of the time costs something. Gives a more realistic experimenter objective.

### C. Better instruments and baselines
- **I-7: Amortised simulation-based inference as a baseline belief model (Developing).** Our E0b judges *are* amortised posteriors from summaries. Package them as the **"estimated-physics" baseline** PhysiCalWorld recommends. It may already be competitive, which is an honest, important result.
- **I-8: IMPULSE-style "3 probes + memory" baseline (Refined).** Add it to the baseline ladder (`10_…`). It is cheap and the pre-mortem says it is the baseline most likely to embarrass a fancy EIG agent.
- **I-9: Deep Adaptive Design experimenter (Developing).** Train an amortised experiment-design policy on the simulator, then compare against online EIG and greedy (I-5). Inference is cheap enough to run in the browser demo.
- **I-10: JaCA-style belief update as an ablation (Raw).** Update beliefs from the world model's own Jacobian instead of a context encoder. Novel-ish combination with explicit per-object beliefs.
- **I-11: Surprise via beliefs, not prediction error (Developing).** For memory and change detection, test whether *posterior predictive* surprise works where raw error fails (2611.01815). Our certificates say which properties a surprise *could* be about.

### D. Reach and demos
- **I-12: "LLM scientist" baseline (Raw).** An LLM agent picks primitives via tools in our lab and must state beliefs, scored against the certified ceiling (DiscoverPhysics-style).
  - A striking, explainable demo, and a fair test of "do general agents experiment well?".
  - **Cost:** API usage is paid, and Phase 0 forbids paid infra, so later phases only, with owner approval.
- **I-13: Real-object track via video → simulator inversion (Parked).** MOSIV, D-REX and ReconPhys-style pipelines for P8. Heavy; keep as an option.
- **I-14: Multi-part and mesh objects** (= D-145, Parked).

### Eliminated (with reasons)
- **"Let the latent learn physics, probe afterwards" as the main approach.** 2607.27017 and 2610.37588 show this is unreliable; explicit beliefs stay.
- **Raw prediction error as the surprise signal.** 2611.01815.

---

## 4. Steelman of "keep the current plan unchanged"
- The plan already includes the baseline ladder, EIG, beliefs, relations, memory and calibration, and is internally consistent.
- Changing strategy mid-Phase-0 costs time and risks scope creep (owner rule: reliability before features).
- **Partial concession:** I-4 and I-5 are inside Phase 0's own goals (HP0-2, and E0c reuses the machinery), and I-1 and I-2 are framing, not new building. Only I-9, I-10 and I-12 add work, and they are later-phase options.

## 5. Pre-mortem: "it's mid-2027 and Ground Truth failed. Why?"
1. **Scooped on the model:** a 2027 PhysiCalWorld or 2607.27017 follow-up does per-object beliefs with active probes first. *Guard:* I-2 (publish the certified atlas and benchmark early) and I-1 (a contribution they don't have).
2. **The EIG agent doesn't beat three fixed pushes** (IMPULSE). *Guard:* I-5 and I-8 measure this before building the expensive experimenter.
3. **The world model learns shortcuts, not properties** (ICML 2026 towers). *Guard:* certified held-out probes and property-level belief evaluation.
4. **Memory and change detection is built on prediction-error surprise and fails** (2611.01815). *Guard:* I-11.
5. **The timeline (116–177 days) runs out before anything is shown.** *Guard:* I-2.
6. **Real-world claims don't transfer.** Already scoped as small-scale validation; keep it that way.

---

## 6. Ranking (Weighted Scoring)
Criteria (weights): scientific value 3, novelty/defensibility 3, cost (cheap = high) 2, fits current phase and rules 2, de-risks the project 2. Scores 1–5; max 60.

| Idea | Value | Novelty | Cost | Fit | De-risk | **Total** |
|---|---|---|---|---|---|---|
| I-1 certified-learnability benchmark | 5 | 5 | 3 | 4 | 4 | **52** |
| I-5 information-per-action atlas | 4 | 3 | 5 | 5 | 5 | **51** |
| I-2 two-paper strategy | 4 | 3 | 5 | 4 | 5 | **49** |
| I-4 fixture primitives (g, μ_T) | 4 | 3 | 4 | 5 | 4 | **47** |
| I-8 three-probe baseline | 3 | 2 | 5 | 4 | 5 | **43** |
| I-3 force/touch as a prediction target | 4 | 3 | 4 | 3 | 4 | **43** |
| I-11 belief-based surprise | 4 | 4 | 3 | 2 | 4 | **42** |
| I-7 amortised SBI baseline | 3 | 2 | 4 | 4 | 4 | **39** |
| I-9 DAD experimenter | 4 | 4 | 2 | 2 | 3 | **38** |
| I-6 cost-aware EIG | 3 | 3 | 3 | 2 | 2 | **32** |
| I-12 LLM-scientist baseline | 3 | 4 | 2 | 1 | 2 | **31** |
| I-10 Jacobian belief update | 3 | 4 | 2 | 1 | 2 | **31** |

**Shortlist:**
1. I-1;
2. I-5 and I-2;
3. I-4;
4. I-8, I-3 and I-11.

---

## 7. Where we're headed (proposed, not decided)
**"Certify first, then learn."** The core vision is unchanged, but the order and framing change:
1. **Finish Phase 0 with two additions:**
   - I-5, the information-per-action atlas from existing E0b data, almost free;
   - I-4, a small fixture-primitive pilot for g and table friction, which could turn HP0-2 (b) into a pass in a pre-registered v3.
   - Then E0c (ambiguity), as planned.
2. **Make the certified-learnability benchmark (I-1) the headline of a first paper (I-2)**, with the experiment-design baselines (greedy atlas, three-probe, SBI) that need no neural model.
3. **Feed the lessons into P2/P3 design now:**
   - force as a prediction target (I-3);
   - IMPULSE-style and SBI baselines in the ladder (I-7, I-8);
   - belief-based surprise for memory (I-11);
   - DAD as the experimenter candidate (I-9).

## 8. Decisions for the owner (log as PROPOSED; D-147)
1. Adopt "certify first, then learn" and the two-paper plan (I-1, I-2)?
2. Add I-5 (atlas from existing data) to Phase 0 now? It is cheap and needs no new simulation.
3. Run an I-4 pilot (fixture primitives for g and table friction), pre-registered, as a possible E0b v3?
4. Update the P2/P3 design docs with I-3, I-7, I-8, I-9 and I-11 (doc changes only)?

## 9. Open questions
1. Is the "certified benchmark" gap real? This needs a full-text check of PhysicsLENS, Physion++, CaveBench and 2607.27017 before claiming it.
2. Does 2607.27017 already provide per-action certificates? If so, our angle narrows to *actions × noise × relations × experiment design*.
3. How much of the planned P2–P5 work still matters if the SBI baseline (I-7) is already near the certified ceiling?

**Overnight question:** *If a simple "push three times and remember" baseline gets within 10% of the certified ceiling, what is the world model for?*

## 10. Next steps
- Owner reads section 8 and decides.
- If approved: compute I-5 from the E0b v2 JSON (hours, no simulation), and full-text-verify the five closest papers before any wording enters `01_…`.

---

## Sources (abstract or snippet level, ◐)
- [What Can Latent World Models Know? (2607.27017)](https://arxiv.org/pdf/2607.27017) · [alphaXiv listing](https://www.alphaxiv.org/abs/2607.27017)
- [Understanding the limits of latent world models (2610.37588)](https://arxiv.org/pdf/2610.37588)
- [PhysiCalWorld (2610.30125)](https://arxiv.org/html/2610.30125)
- [JaCA: The Answer Lies Within (2612.16033)](https://arxiv.org/html/2612.16033)
- [IMPULSE (2610.23968)](https://arxiv.org/pdf/2610.23968)
- [When does latent prediction error support physical surprise claims? (2611.01815)](https://arxiv.org/pdf/2611.01815)
- [Diagnose, Recover, Certify (2609.20304)](https://arxiv.org/pdf/2609.20304)
- [Kruzliak et al., interactive learning of object properties (2404.07344)](https://arxiv.org/pdf/2404.07344)
- [Deep Adaptive Model-Based Design of Experiments (2603.16146)](https://arxiv.org/pdf/2603.16146)
- [RSS 2026 paper p137](https://www.roboticsproceedings.org/rss22/p137.pdf)
- [Learning What Matters (2605.12084)](https://arxiv.org/pdf/2605.12084)
- [Physical AI through Touch (2612.00636)](https://arxiv.org/html/2612.00636)
- [Randomize, Identify, or Dream (SPI-Active summary)](https://atomsfrontier.substack.com/p/randomize-identify-or-dream)
- [D-REX (2603.01151)](https://arxiv.org/html/2603.01151) · [PersistGS (2606.03479)](https://arxiv.org/pdf/2606.03479) · [MOSIV (2603.06022)](https://arxiv.org/html/2603.06022) · [ReconPhys (2604.07882)](https://arxiv.org/html/2604.07882v1)
- [DiscoverPhysics (2605.26087)](https://arxiv.org/html/2605.26087v1) · [Model Discovery Agent (2608.09696)](https://arxiv.org/pdf/2608.09696)
- [IPR-1 (2511.15407)](https://arxiv.org/html/2511.15407) · [Can VLMs learn intuitive physics from interaction? (summary)](https://lacuna.tiptreesystems.com/work/can-vision-language-models-learn-intuitive-physics-from-interaction/wrk_f796cba3c71dcfac9db8f8d311b116fa)
- [PhysicsLENS (2610.01162)](https://arxiv.org/pdf/2610.01162) · [CaveBench (2611.32251)](https://arxiv.org/pdf/2611.32251) · [PhysicsMind (2601.16007)](https://arxiv.org/pdf/2601.16007) · [World Models' Last Exam in Physics (2610.08791)](https://arxiv.org/pdf/2610.08791) · [PhyGround (2605.10806)](https://arxiv.org/pdf/2605.10806)
- [Parameter identifiability from trajectories (2603.14483)](https://arxiv.org/pdf/2603.14483) · [Beyond identifiability (2603.25796)](https://arxiv.org/pdf/2603.25796) · [Identifiable world models from diffusion representations (2610.07028)](https://arxiv.org/html/2610.07028)
