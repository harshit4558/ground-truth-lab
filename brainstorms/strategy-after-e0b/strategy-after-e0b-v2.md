# Strategy after E0b v2: deep research on I-1 and I-2, and a gap check (v2)

## Quick Context
- **Owner request:** "idea table 1 and 3":
  - **I-1:** a certified-learnability benchmark;
  - **I-2:** a two-paper strategy.
- Research both deeply **before locking**, and check what other researchers are doing that we may be missing.

**Status:** Converging. Nothing is locked; D-147 stays PROPOSED until the owner decides.

---

## Session Log

| Version | Date | Duration | Energy | Mode | Methods used | Summary |
|---|---|---|---|---|---|---|
| v1 | 2026-12-20 | ~1 h | Deep | Connected | Lit scan, First Principles, Pre-mortem, Steelman, Weighted Scoring | 14 ideas, shortlist, D-147 proposed |
| v2 | 2026-12-20 | ~1 h | Deep | Connected | Targeted search + full-text reads (3 papers, 1 survey repo), Gap analysis, Pre-mortem | I-1 gap is real but narrower than v1 claimed; I-2 venues and constraints; 9 gaps found |

**Reading levels.**
- **Full text, partly verbatim (✔P):** 2607.27017; WorldScope 2609.32456; TRAPSBench 2608.13167; the README of the "Seeing Is Not Feeling" survey repo. In each case the first ~40% was read verbatim and the rest as a model summary.
- **Abstract or snippet only (◐):** everything else.

---

## 1. I-1, the certified-learnability benchmark: is the gap real?

### 1.1 Closest work, read in full where possible
| Work | What they actually have | What they do not have |
|---|---|---|
| **"Seeing Is Not Feeling: Identifiability and Uncertainty of Physical Properties for World Models and Embodied AI"** (Y. Lee, RIT; under review; no preprint yet; repo `yangminglee/Awesome-Physical-Property-Perception`) ✔P (README) | **The same core idea as ours, stated as a framework**, "Intervene-to-Identify (I2I)":<br>• "Looking is not enough": from passive video, stiffness, damping and mass are fixed only up to a common scale.<br>• "One known force fixes the scale": pressing, pushing or weighing makes parameters identifiable, and **the chosen action sets the best achievable error**.<br>• "Some errors never average out": e.g. a 5 ms force–position delay can halve an estimated damping.<br>Field statistics: of 192 property-estimation papers, only 13% report any uncertainty and 10% check against an instrument reference | No measured action × property table, no certificates, no benchmark released (a coded paper table and scripts only) |
| **What Can Latent World Models Know?** (Tan et al., Columbia / NYU Shanghai / NYU / CMU; arXiv 2607.27017 v4, Sep 2026; preprint) ✔P | PokeWorld: a 2D arena, one object pushed by a force-controlled finger; hidden mass, drag and stiffness; vision, proprioception and touch.<br>A **"recovery reference"** (a GRU's R² from raw streams), explicitly "*not an information-theoretic upper bound*", per parameter.<br>Then latent readout and forecast dependence. Key result: touch as a *target*, not an input, makes stiffness decodable. Their stated next step: "*world models with explicit episode-level latent variables*" | **No certificate (the word is not used), not active (fixed behaviour policy), single object, no relations, no calibration or uncertainty, no per-action map, no answerability labels.** Code "will be released" (unconfirmed) |
| **WorldScope** (Wang et al., Zhejiang; arXiv 2609.32456, Sep 2026) ✔P | **The same label semantics as ours:** a question is "*determined true … determined false … non-identifiable*" given the observations. Partial conclusions are allowed (bounds). Labels come from privileged simulator metadata plus sampled counter-worlds, explicitly *not* exhaustive proof. "Active disambiguation" means choosing among supplied views | Domain is counts and layouts in tabletop scenes: **no physical properties, no dynamics**; agents do not act |
| **TRAPSBench** (Meta; arXiv 2608.13167, Aug 2026) ✔P | MuJoCo videos paired as answerable vs unanswerable (occlusion, chaos, ill-posed question). Metric **PECS = accuracy × max(0, abstention recall − false abstention)**, so always-abstain and never-abstain both score 0. Code at `facebookresearch/TRAPS-Benchmark` | Unanswerability comes from *occlusion or chaos*, not hidden properties; no actions |
| **Physion++** (NeurIPS 2023 D&B) ◐ | Inference phase then prediction phase; mass, elasticity, friction, deformability; finds models mostly do *not* infer properties | No answerability labels, passive |
| **PhyPush** (IROS 2026; 2605.26284) ◐ | Mass and friction from **one push** with velocity only, using a physics-guided loss | Estimator, not benchmark |

### 1.2 Verdict on the gap
- **Not novel:** the *idea* that actions decide identifiability and set the best achievable error. Lee's survey states it, and it is classic system identification.
- **Not novel:** the *label semantics* (determined vs non-identifiable). WorldScope has them for counting and layout questions.
- **Not novel:** *answerable/unanswerable pairs with an abstention-aware metric.* TRAPSBench has them for occlusion and chaos.
- **Appears unoccupied (as of 2026-12-20; from what we found):** a **benchmark of hidden physical properties and relations** in which:
  1. every question is labelled by **statistical certificates measured per action set and noise level** (our E0b machinery);
  2. the agent may **choose actions**;
  3. models are scored **against the certified ceiling**, with calibration and abstention.
- **Honest framing:** "a measured, certified instantiation of the intervene-to-identify idea, as an interactive benchmark", not "a new idea".

### 1.3 What the research changes in the design
1. **Certificates must be one-sided** (our O-6 finding, and WorldScope's own caution):
   - **"Answerable" is certified statistically.** The guess test is a lower bound, so "≥ c" is robust.
   - **"Unanswerable" needs a separate kind of certificate:** an **analytic degeneracy proof**, e.g. μ_s and μ_T enter only as a product, or mass and stiffness are degenerate in passive video (Lee; PersistGS). Otherwise the label is "**not shown**", not "impossible".
   - So, three label types: *certified answerable (with a bound)*, *proven unanswerable (degeneracy)*, *not shown*.
2. **Adopt a TRAPSBench-style abstention metric.** A model should say "can't know" on proven-unanswerable questions and answer on certified ones. Always-abstain and never-abstain should both score 0.
3. **Ceiling-normalised scores:** report a model's contraction as a fraction of the certified lower bound per question. Exceeding the bound is allowed, since the bound is not tight.
4. **Add systematic sensor errors before certifying anything** (Lee's third claim). Our noise model has force bias and drift but **no force–pose time offset** (`noise.py`). Certificates computed without it may be optimistic.
5. **Interactive and multi-object are our real differentiators.** Neither 2607.27017 nor WorldScope lets the agent act or has relations. Keep relations (attached, pinned) in the benchmark.

### 1.4 Pre-mortem of I-1
- **Lee's survey appears on arXiv with a benchmark.**
  - *Guard:* move fast on a short "atlas + certificates" preprint; cite I2I generously; our measured map would complement their framework, not compete with it.
- **Reviewers say "a benchmark of a toy simulator".**
  - *Guard:* E0a fidelity checks, a real-data spot check later (P8), and the fact that certification is the method, not the scenes.
- **Nobody uses it.**
  - *Guard:* a simple API, a leaderboard of simple baselines, and a browser demo (P7).
- **Certificates are wrong in places** (O-6).
  - *Guard:* the three-type labelling above, and "not shown" by default.

---

## 2. I-2, the two-paper strategy: what the research says

### 2.1 Venues (as found; verify dates before planning)
- **NeurIPS "Evaluation and Datasets" track:** the former Datasets & Benchmarks track, renamed with an expanded scope for 2026 ◐. This is the natural home for Paper A. The NeurIPS 2027 deadline is not yet known (ESTIMATE: around May 2027, by analogy).
- **Workshops:**
  - ICLR, ICML, RSS and CoRL 2027 workshop calls are not announced yet ◐.
  - AAAI-27's "Agentic Laboratories" workshop (Feb 2027) exists, but its deadline has likely passed ◐.
  - CVPR 2027 "Agents in Digital Worlds" is only a proposal ◐.
- **arXiv preprint:** possible any time; it may need endorsement for first-time authors (known from `14_…`).

### 2.2 What Paper A would need (and the constraints)
- **Have:** E0b atlas (v2, with re-run), sentinels, a validated estimator suite, a reproducible simulator.
- **Need:**
  - E0c (ambiguity catalogue: the proven-unanswerable side);
  - the noise-model timing fix;
  - an analytic degeneracy list;
  - a benchmark API and splits;
  - baselines.
- **Constraint (important):** Phase 0 forbids model training (CLAUDE.md, S-conditions). Paper A's baselines must therefore be:
  - **non-neural or statistical instruments:** SBI judges, guess regressors, a greedy experiment atlas, a fixed "three probes" policy;
  - or wait for owner approval of the next stage.
  - A benchmark paper with only these baselines is acceptable for a D&B-style track (ESTIMATE). Stronger with one small learned baseline, which needs approval.
- **Release prerequisites already in the decision log:**
  - D-116 licence (open);
  - D-117 patent/disclosure (owner);
  - D-121 public release.
  - The repo is already public on GitHub, so licence and disclosure need settling before a paper.
- **Extra effort (ESTIMATE):** 3–6 weeks beyond Phase 0 for benchmark packaging, the API, baselines and writing.

### 2.3 Pre-mortem of I-2
- **Paper A delays Paper B by a month or two.** Acceptable if it reduces scoop risk.
- **Splitting makes each paper weaker.** Paper A stands only if certification is clearly the contribution; Paper B must still beat strong cheap baselines.
- **Owner time:** two write-ups.

---

## 3. What other researchers are doing that we are missing (gap check)

| # | Others are doing | We have | Gap and proposal | Cost |
|---|---|---|---|---|
| G-1 | **Systematic errors:** time offsets between force and position, calibration bias (Lee) | Force bias and drift; no time offset | **Add a force–pose latency to the noise model.** Check its effect on E0b certificates (especially ζ, τ, strike) | Small, Phase 0 |
| G-2 | **Appearance/language priors refined by touch:** Phys2Real (VLM prior → online estimation), L2A (VLM prior with a floor, touch overrides), ViTacPhys (text prior alone weak: mass 54%), PhysGuide (LLM agent calls an estimator) | Visually identical objects; priors are uniform | Plan a **"prior from appearance" condition** for P5: beliefs start from a visual/semantic prior and experiments refine it. Measure *how much interaction adds beyond the prior* | Design only now |
| G-2a | **Looking-only mass estimation:** PhysQuantAgent (U. Tokyo et al.; arXiv 2603.16958, Mar 2026; ✔P). A VLM is prompted with depth-derived size, detection and generated cross-sections to guess mass from RGB-D video (VisPhysQuant, ~300 objects, median 0.08 kg). Gemini 3.1 Pro MnRE 0.78 → 0.81 with tools. No interaction, no uncertainty, mass only | Uniform priors; mass from lift ≈ exact | A ready **"vision-only prior" baseline** for G-2. A natural benchmark case for *proven unanswerable from looks alone*: visually identical objects of different mass (our setup by design) |
| G-3 | **Touch and tactile:** surveys, ViTacPhys; 2607.27017 shows touch as a target matters | Wrist force at the probe only | Keep force as a *prediction target* (v1 I-3). Consider a tactile-array option later | Design only |
| G-4 | **Single-interaction estimators:** PhyPush (one push → m, μ), IMPULSE (three pushes) | E0b singles and pairs | Add **"one push" and "three probes" baselines** to the ladder (consistent with E0b O-1: mass from push) | Small |
| G-5 | **Relations from world models:** PSI (2606.00439: parts that move together, Visual Jenga), FORCE (2611.00023: explicit per-pair relation latents from video) | Attached/pinned relation beliefs (planned), E0b-R | **New competitors for our relation claims.** Cite them; our difference is active probing plus calibrated relation beliefs | Doc only |
| G-6 | **Uncertainty is rare** (13% of 192 papers, Lee) | Calibration is central | **A strength:** make it the headline of Paper A ("certified and calibrated") | – |
| G-7 | **Abstention metrics** (TRAPSBench PECS, EgoIDK) | None planned | Add an **abstention-aware score** to `10_…` evaluation | Doc only |
| G-8 | **Simulator contact artifacts** confound benchmarks (a 2026 audit paper; title only ◐) | D-133 restitution investigation; E0a fidelity | Include a **simulator-validity section** in the benchmark (E0a results) | Already planned |
| G-9 | **Compositional/multi-object world models** (2612.07233; FORCE) | Planned relational model (P2) | Monitor; no change | – |

---

## 4. Updated recommendation (PROPOSED; owner decides)
**Lock I-1 and I-2, with these modifications:**
1. **I-1 becomes a "certified, calibrated, interactive hidden-physics benchmark"** with three label types (certified answerable with a bound; proven unanswerable by degeneracy; not shown), a ceiling-normalised score and an abstention-aware score. It is framed as a measured instantiation of intervene-to-identify (cite Lee), adopting WorldScope's semantics and TRAPSBench's metric style.
2. **I-2: Paper A** = E0b atlas + E0c (with degeneracy proofs) + benchmark v0 + non-neural baselines, aimed at the NeurIPS 2027 Evaluation & Datasets track or a 2027 workshop (dates to verify), with an arXiv preprint first. **Paper B** = the world model and experimenter, later.
3. **Before certifying,** fix G-1 (the latency in the noise model) in a small, pre-registered check of its effect on E0b.
4. **Before any release,** the owner decides D-116 (licence) and D-117 (disclosure).
5. G-2, G-4, G-5 and G-7 go into the design docs as notes (doc changes only).

## 5. Open questions
1. Is there a newer Lee-survey preprint with a benchmark? Re-check before writing Paper A.
2. Does 2607.27017's released code include a parameter-recovery "reference" others will treat as a certificate? Re-check at release.
3. Should Paper A include one small learned baseline? That needs owner approval of the next stage, which Phase 0 forbids.

**Overnight question:** *If Lee's survey publishes I2I with a benchmark next month, is our contribution still worth a paper? (Proposed answer: yes, if ours is measured, certified, interactive and calibrated, which theirs, from what is visible, is not.)*

## 6. Sources
**Read in part at full-text level (✔P):**
- [Awesome-Physical-Property-Perception / "Seeing Is Not Feeling" survey repo](https://github.com/yangminglee/Awesome-Physical-Property-Perception)
- [What Can Latent World Models Know? (2607.27017)](https://arxiv.org/html/2607.27017)
- [WorldScope: Seeing Parts, Reasoning about Worlds (2609.32456)](https://arxiv.org/html/2609.32456v1)
- [TRAPSBench (2608.13167)](https://arxiv.org/html/2608.13167)

**Abstract or snippet only (◐):**
- [Physion++ (2306.15668)](https://arxiv.org/abs/2306.15668)
- [PhyPush (2605.26284)](https://arxiv.org/pdf/2605.26284)
- [Phys2Real (2510.11689)](https://arxiv.org/html/2510.11689)
- [Open-World Law-to-Action (2610.33705)](https://arxiv.org/pdf/2610.33705)
- [ViTacPhys (2608.21355)](https://arxiv.org/pdf/2608.21355)
- [PhysGuide (2612.13239)](https://arxiv.org/html/2612.13239)
- [Can Visual World Models See Force? (2611.34422)](https://arxiv.org/pdf/2611.34422)
- [PSI: Physical Object Understanding with a Physically Controllable World Model (2606.00439)](https://arxiv.org/html/2606.00439.pdf)
- [FORCE (2611.00023)](https://arxiv.org/pdf/2611.00023)
- [Compositional Embodied World Models via Implicit Coupling (2612.07233)](https://arxiv.org/pdf/2612.07233)
- [EgoIDK (2612.11598)](https://arxiv.org/pdf/2612.11598)
- [GRIP-V / Watch, Don't Glance (2611.38033)](https://arxiv.org/pdf/2611.38033)
- [World Models' Last Exam in Physics (2610.08791)](https://arxiv.org/html/2610.08791.pdf)
- [NeurIPS 2026 Evaluations & Datasets](https://neurips.cc/virtual/2026/loc/sydney/events/evaluations-datasets-2026)
- [NeurIPS track rename announcement](https://x.com/NeurIPSConf/status/2036184924001022405)
- [Agentic Laboratories, AAAI 2027](https://siavashhkh.github.io/agentic-labs-aaai27/)
- [AIDW 2027 (CVPR proposal)](https://aidw-workshop.github.io/)
- [AAAI 2027 workshop list](https://qrsntu.org/service/workshops/aaai-2027/)
