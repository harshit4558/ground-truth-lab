# 00 — Ground Truth: Master Plan (Vision, Objectives, and How Everything Fits)

> **Updated 2026-12-27 (D-164 to D-168):** the main goal is now to beat ContextWorld; see [`20_CONTEXTWORLD_PLAN.md`](20_CONTEXTWORLD_PLAN.md), which wins wherever the two disagree. The order of work is in `15_…`. The wider vision below stands, but the parts beyond ContextWorld wait until it is finished. §6 (milestones) and §9 (first milestone) are replaced by `15_…`.

**Project:** Ground Truth, an experimental world model
**Status:** Planning package v2, **revision 2 (2026-12-16) after the owner's six-point review**, plus **revision 3** (same day) addressing four design weaknesses: object identity in memory, Phase 0 identifiability statistics, logging/replay for counterfactuals, and EIG over mixed continuous/categorical beliefs (§10.8). Awaiting owner review. Owner decisions 1, 2, 3, 4 and 6 are provisionally approved (D-101, D-105, D-106, D-107, D-120/D-121). No code, training, downloads or infrastructure. It supersedes the tabletop-pushing plan (archived at `docs/archive/2026-12-16_v1_tabletop_pushing_plan/`).
**Date:** 2026-12-16
**Labels used throughout:** FACT · LIT (published finding) · PROP (proposal) · HYP (hypothesis) · EST (estimate) · OPEN · NEEDS APPROVAL. Citation marks: ✔ verified this session · ◐ abstract/partial only · ○ prior knowledge, to verify.

---

## 1. Vision (owner) and research objective (proposed)

**Vision (owner):** a relatively small AI system that develops a useful internal model of an unfamiliar environment through observation, interaction and experimentation, and uses it to predict, experiment, learn and generalise. It must be an original, trained model, with its own pipeline, rigorous benchmarks and a compelling, honest visual demonstration, published on GitHub and Hugging Face.

**Research problem (D-101, provisionally approved; broadened in rev. 2):**
> Can a small world model learn, from pixels and its own interactions, a **structured internal model of its environment**, covering objects, their spatial arrangement, their relations and their hidden physical properties, with calibrated uncertainty? Can it **choose experiments** that most efficiently resolve that uncertainty, **remember** what it learned, and use it to predict, plan and transfer, including to the real world?

The internal model is a **belief over a latent scene graph** (environment ψ, object nodes φ_i, relation edges ρ_ij; `03_…` §1). The belief cards in the demo are one view of it.

**Why this framing (rev. 2, after full-text comparisons; `01_…` §2–4):**
- **PhysiCalWorld** (✔F) infers one deterministic **scene-level** physics token per scene from random/scripted interaction clips. It has single-object scenes, no uncertainty, no relations and no memory. Its authors list *active/curiosity-driven prompt collection* and *online updates for changing physics* as future work.
- **FOCUS** (✔F) explores by **object-latent entropy** in a pixel world model. It has no properties, relations, uncertainty or memory.
- **CEE-US** (✔F) plans with **GNN-ensemble disagreement** on ground-truth states. Its relations are implicit edges; it has no explicit property/relation beliefs and no calibration.
- **NRI** infers latent interaction graphs passively. **2610.34711** discovers causal DAGs with rule-based (coverage) interventions on scalar variables.

**None of these is a contribution of ours.** Combining them is not one either. What remains **open**, and what the project tests, is:
- (K1) whether a structured, uncertainty-aware environment/object/relation belief beats scene-level and raw-context alternatives;
- (K2) whether belief-targeted experiment selection beats disagreement, entropy, progress and coverage heuristics on identifying properties *and* relations;
- (K3) identifiability-aware evaluation;
- (K4) property memory with change detection;
- (K5) an open benchmark;
- (K6) small real-world validation.

These are hypotheses, re-checked in literature passes at P1, P6 and before release.

## 2. Objectives → capabilities → where they live

| # | Owner capability | Mechanism | Docs | Hypothesis |
|---|---|---|---|---|
| 1 | Observe & perceive | RGB-D + force → object slots (L1 supervised, L2 unsupervised) | 05 | H8 |
| 2 | Internal representation | **Latent scene graph:** environment latent, object nodes (state, identity, property belief), relation edges (spatial, contact/support, hidden structural relations), relational events, counterfactual queries | 03, 05 | H1, H9, H11 |
| 3 | Learn from interaction | World model trained on self-generated interactions | 03, 08, 09 | H2 |
| 4 | Multiple futures | Futures sampled from property hypotheses × ensemble × noise | 03 | H3 |
| 5 | Experiment | Expected information gain over beliefs / cost, primitive library | 06 | H4, H9 |
| 6 | Uncertainty | Belief covariance (about objects) vs ensemble disagreement (about the model); calibrated | 03, 10 | H3 |
| 7 | Memory & reuse | Object memory keyed by identity; appearance prior; change detection | 07 | H5 |
| 8 | Transfer | New shapes, counts, property ranges, appearance rules, environment physics | 07, 08 | H6 |
| 9 | Improve when wrong | Fast belief updates; slow consolidation with replay | 07 | H10 |
| + | Usefulness | Planning with beliefs on property-dependent tasks | 06 | H7 |
| + | Control | Choose and carry out manipulation with an arm and hand; target demo: bottle flip with an unknown amount of water (D-162) | 06, 15 | to be written |
| + | Reality | Small real-world validation (MIT Push offline; owner tabletop, human-in-the-loop) | 04 §7 | H12 |

## 3. Document map

| # | Document | Topic(s) from brief |
|---|---|---|
| 00 | **Master Plan** (this) | 1 Vision & objectives; consistency review |
| 01 | [Research Problem & Novelty](01_RESEARCH_PROBLEM_AND_NOVELTY.md) | 2 (+ literature review) |
| 02 | [System Architecture](02_SYSTEM_ARCHITECTURE.md) | 3 |
| 03 | [World Model Design](03_WORLD_MODEL_DESIGN.md) | 4 |
| 04 | [Environment & Simulation](04_ENVIRONMENT_AND_SIMULATION.md) | 5 |
| 05 | [Perception & Representation](05_PERCEPTION_AND_REPRESENTATION.md) | 6 |
| 06 | [Interaction & Experimentation](06_INTERACTION_AND_EXPERIMENTATION.md) | 7 |
| 07 | [Memory & Transfer](07_MEMORY_AND_TRANSFER.md) | 8 |
| 08 | [Data Strategy](08_DATA_STRATEGY.md) | 9 |
| 09 | [Training & Experiment Plan](09_TRAINING_AND_EXPERIMENT_PLAN.md) | 10 |
| 10 | [Evaluation & Benchmarking](10_EVALUATION_AND_BENCHMARKING.md) | 11 |
| 11 | [Visualisation & Demo](11_VISUALISATION_AND_DEMO.md) | 12 |
| 12 | [Repository & Engineering](12_REPOSITORY_AND_ENGINEERING.md) | 13 |
| 13 | [Infrastructure & Cost](13_INFRASTRUCTURE_AND_COST.md) | 14 |
| 14 | [Research & Publication](14_RESEARCH_AND_PUBLICATION.md) | 15 |
| 15 | [Execution Roadmap](15_EXECUTION_ROADMAP.md) | 16 |
| 16 | [Risk & Assumptions](16_RISK_AND_ASSUMPTIONS.md) | 17 |
| 17 | [Decision Log](17_DECISION_LOG.md) | 18 |
| 18 | [Identifiability & Ambiguity](18_IDENTIFIABILITY_AND_AMBIGUITY.md) | Rev. 2: owner point 3 |
| 19 | [Phase 0 Specification](19_PHASE_0_SPECIFICATION.md) | Rev. 2: owner point 6 |
| **20** | **[ContextWorld Plan](20_CONTEXTWORLD_PLAN.md)** | **Main goal (2026-12-27)** |

## 4. System in one picture

```mermaid
flowchart LR
    LAB["Ground Truth Lab<br/>(MuJoCo; hidden properties,<br/>relations, world rules)"] -->|RGB-D, force| PER[Perception<br/>slots + identity]
    PER --> WM[Relational world model<br/>scene graph · message passing<br/>states + relational events]
    BEL[Beliefs over latent scene graph<br/>environment ψ · objects φ · relations ρ<br/>explaining-away] <--> WM
    MEM[(Memory: objects,<br/>relations, environments)] <--> BEL
    WM & BEL --> EXP[Experimenter<br/>EIG / cost]
    WM & BEL --> PLAN[Planner<br/>CEM/MPPI]
    EXP & PLAN -->|primitive action| LAB
    WM -. surprise .-> CONS[Consolidation] -.-> WM
    LAB -. hidden truth (eval only) .-> EVAL[Evaluation & visual 'reveal truth']
```

## 5. Model development strategy
1. **Build the Lab and measure what is knowable** (Phase 0: fidelity, identifiability matrix, ambiguity catalogue, relevance; `19_…`).
2. **Prove hidden properties matter** (E1 oracle gap) before building beliefs.
3. **Develop the science on ground-truth state (L0)** fast and locally: beliefs (E2), uncertainty and futures (E3), structured vs scene-level (E4), relational events and counterfactuals (E14), experimentation incl. ambiguity cases (E5), tasks (E6), memory/transfer/continual (E7–E9), relations (E10).
4. **Move to pixels in parallel on free cloud GPUs:** supervised object perception (L1), then unsupervised slots (L2), re-running the key experiments (E11/E12).
5. **Harden against baselines** (monolithic, object-centric, scene-level, CEE-US-style, curiosity variants, oracles) with seeds and ablations.
6. **Visualise continuously** (Rerun from P2), then build the browser demo.
7. **Validate in the real world** at small scale (E13).
8. **Release** one coherent v1.0.0.

## 6. Milestones (effort EST, revised bottom-up; `15_…`)

| Phase | Content | P50 | P90 | Gate |
|---|---|---|---|---|
| P0 | Foundations, Lab, identifiability & ambiguity, exact replay (`19_…`) | 14 | 21 | HP0-1..7 verdicts |
| P1 | Data engine | 6 | 10 | QA, re-render parity, splits |
| P2 | Structured world model on L0 (E1–E4, E14) | 18 | 28 | oracle gap; belief verdicts |
| P3 | Experimentation, tasks, relations (E5, E6, E10) | 15 | 22 | H4/H7/H9 verdicts |
| P4 | Memory, transfer, continual (E7–E9) | 10 | 14 | H5/H6/H10 verdicts |
| P5 | Perception L1 → L2 (E11, E12) | 18 | 28 | H8; L2 pass or documented fallback |
| P6 | Benchmark hardening | 8 | 12 | all primary comparisons, ≥ 3 seeds |
| P7 | Visualisation (rolling) + browser demo | 12 | 18 | parity; 3 browsers |
| P8 | Real-world validation (E13) | 7 | 12 | H12 verdict reported |
| P9 | Report & release | 8 | 12 | ready-to-publish criteria |
| | **Sum / elapsed with overlap** | **116 / ≈102** | **177 / ≈158** | rev. 1's 80–126 was optimistic |

## 7. Critical dependencies
1. **E0 + E1** (identifiable *and* relevant hidden properties). If these fail, the research direction itself must change (`16_…` §3).
2. **Disk:** 13 GiB free (VERIFIED). Enough for Phase 0 (< 2 GB EST), not for P1 onward (~6–15 GB local EST). Owner action D-122 before P1.
3. **Free GPU (UNCERTAIN 3RD-PARTY):** the Kaggle quota (~30 h/week) is unverified because the official docs were unreadable; Colab officially publishes no limits. Need ≈ 80–230 GPU-h (EST), only for the pixel track. Fallback: paid GPU ≈ £40–230 (EST, D-119).
4. **HF hosting (VERIFIED 2026-12-16):** Static Spaces are free. Gradio/Docker Spaces need PRO ($9/month) for personal accounts. Free private storage is 100 GB; public storage is best-effort. The design uses a static browser demo.
5. **Literature:** three closely related papers appeared in Oct–Dec 2026. Two more literature passes are scheduled (P1, P8).
6. **Owner availability** (Q-201): there is no calendar yet.

## 8. Outstanding decisions (owner)

**Provisionally approved (rev. 2):** D-101 direction, D-105 MuJoCo, D-106 floating probe, D-107 representation ladder, D-120 `uv`, D-121 local git.

**Needed before implementation starts (P0):**
- **D-130 Phase 0 specification** (`19_…`, rev. 3): the gate
- **D-136** identifiability method · **D-137** logging/replay/counterfactual spec (both used in Phase 0)
- **D-135** identity-as-belief memory · **D-138** EIG as mutual information (design corrections; code comes in P3/P4)
- **D-126** hierarchical latent scene-graph representation
- **D-127** revised contribution statement
- **D-124** full property space, final claimed set from Phase 0 evidence
- **D-129** identifiability & ambiguity as a research component
- **D-128** real-world validation retained (P8)
- Final confirmation of the provisional approvals

**Needed later:**
- D-122 disk (before P1)
- D-104, D-115, D-118 (before P2)
- D-123 + Q-206 Kaggle quota (before P5)
- D-112/D-113 (before P7)
- D-116/D-117 (before release)
- D-119 paid GPU
- Questions Q-201..Q-207

## 9. Recommended first implementation milestone
**Phase 0 as specified in `19_PHASE_0_SPECIFICATION.md`.** No GPU, no data downloads, no training; Python packages only (< 0.5 GB). It tests hypotheses HP0-1..HP0-7 (fidelity, identifiability, ambiguity, relevance, throughput, optional browser parity, replay/counterfactual integrity), and its results decide D-124, D-132, D-133, D-109/D-122 and the go/no-go for P1.

---

## 10. Consistency review (2026-12-16, updated for rev. 2)

### 10.1 Cross-document checks performed
| Check | Result |
|---|---|
| Hypotheses H1–H12 (01) ↔ experiments E0–E14 (09) ↔ metrics (10) | Consistent; H11→E14, H12→E13 added with metrics in 10 |
| Model sizes (03, 05) ↔ compute (09, 13) ↔ browser targets (11, 13) | Consistent (7–30 M total; ~80–230 GPU-h; < 50 ms browser prediction target) |
| Data volumes (08, recomputed) ↔ disk (13) ↔ logging spec (19 §2.1) | Consistent (4–8 GB compressed incl. replay layers) **only if** D-109 and D-122 are adopted |
| Primitive library (04, 06) ↔ identifiability/ambiguity (18) ↔ Phase 0 studies (19) ↔ selector evaluation (10) | Consistent |
| Baselines named in 03 ↔ 09 ↔ 10 ↔ 12 | Consistent (rev. 2 ladder: CTXFREE, PREFIX, LONGHIST, SCENE, SCENE-U, NRI, MONO, OC, EST, GNN-ENS, ORACLE-θ, REF-SYSID; selectors incl. entropy and coverage) |
| Roadmap dependencies (15) ↔ decision log (17) | Consistent after rev. 2 (P8 = real world, P9 = release; D-130 is the P0 gate) |
| Representation (02, 03, 05, 07, 11) | Updated to the scene-graph state: architecture, probes, memory stores and demo overlay |
| Representation ladder in 02 ↔ 05 ↔ 09 | Consistent (L0/L1/L2; D-108 decided after P5) |

### 10.2 Contradictions and tensions requiring the owner
| # | Tension | Where | Status |
|---|---|---|---|
| T-1 | Earlier "train on sim and real" vs a 3-D lab without matching real data | 04 §7, D-128 | **Addressed:** sim primary, real-world validation retained as P8 with two tracks. Owner to approve D-128 |
| T-2 | "No restricted versions" vs a P50 ≈ 100 / P90 ≈ 155 elapsed-day project | 15, Q-202 | Owner: accept, and optionally pre-agree a *deferral* order |
| T-3 | Interactive HF Space vs paid server Spaces | 11, 13 | Static Space route (D-112); facts now verified |
| T-4 | Pixel perception vs slot risk | 05, 09 | Ladder approved provisionally; fallback documented |
| T-5 | MIT Push has no stated licence | 08 §7, 14 | Local research use only; no weights trained on it released unless clarified (Q-204) |
| T-6 | MuJoCo contact model couples restitution and compliance; friction combines across geoms | 18 §1, D-133 | Resolved by Phase 0 evidence; variables merged or reframed, never silently dropped |

### 10.3 Unsupported assumptions (all registered in 16 §2)
Throughput, model size sufficiency, GPU-hours, Kaggle quota, browser latency, MuJoCo WASM ↔ Python physics parity, sim fidelity of restitution/compliance, trainability of explaining-away beliefs (R-22), and the absence of prior work testing K1+K2. All are labelled EST/◐ and have a verification point.

### 10.4 Scientific claims checked
- The slow-push invariance (mass and uniform-friction magnitude don't affect quasi-static motion) is standard mechanics ○ and is **re-tested empirically** in E0 before anything depends on it.
- Claims about prior work were checked against arXiv/proceedings pages (✔) or marked ◐/○. No novelty is claimed for borrowed components (`03_…` §7).
- Facts about tools/services (MuJoCo WASM, Rerun licence, Genesis/ManiSkill macOS support, HF Space tiers, Kaggle quota) carry their verification level. The HF and Kaggle facts are partly from secondary sources and conflicting docs.

### 10.5 Missing research dependencies
- PhysiCalWorld appendices (implementation/environment details) were read only in summary. The project page and any code release should be checked at P1. JaCA full text is still unread (◐).
- 2610.34711 and Causal-JEPA appendices were read only in summary.
- Code licences for CEE-US and FOCUS are not stated (code is available).
- A deeper search on active system identification with learned world models and on 2026 CoRL/NeurIPS proceedings (P1 literature pass).

### 10.6 Is the visual demonstration achievable?
- **Videos and recordings (V1, V2): yes, high confidence.** They rely only on MuJoCo rendering, our logs and Rerun (permissive licence ✔).
- **Live browser demo (V3): likely, medium confidence.** The building blocks exist (official MuJoCo WASM ✔; community MuJoCo-WASM + ONNX Runtime + three.js projects ✔), but integration, latency and physics parity must pass a feasibility spike. The recordings fallback is built first.

### 10.8 Revision 3: design weaknesses found in review and how they're addressed
| Weakness (owner/ChatGPT review) | Verdict | Fix | Where |
|---|---|---|---|
| Identity of identical-looking objects across encounters | Real. Rev. 2 had a mixture fallback but used a similarity threshold, no physical evidence, and no changed-vs-different distinction | Identity as a probabilistic belief (appearance + context + **physical** likelihoods); confident-only write-back; A11; P-MEM-5; ORACLE-ID and MEM-NN baselines | 07 §2, 18 §4, D-135 |
| Statistical method for Phase 0 identifiability | Real. Derivative-based method fragile for contact; noise and decision rules unspecified | Simulation-based posterior contraction + MI with two calibrated estimators, bootstrap CIs, three noise levels, pre-registered three-way verdicts incl. "inconclusive"; Fisher only as a cross-check | 18 §3, 19 HP0-2/3, D-136 |
| Logging/replay for reconstruction and counterfactuals | Real. 20 Hz positions/velocities can't support exact re-simulation; "remove object" undesigned; chaos ignored | Layered log (spec, full-state checkpoints, physics-rate controls); structure-preserving interventions; distributional counterfactual truth with a chaos label; HP0-7 | 19 §2.1, 08 §2, D-137 |
| EIG over continuous + categorical beliefs | Real. Rev. 2's entropy-sum was unit-dependent and undefined for mixtures | EIG = mutual information over explicit target sets; nested-MC estimator with bias checks; validation toys incl. unit-invariance; X5-SIM reference | 06 §2, D-138 |

### 10.7 Recommended end-to-end execution sequence
P0 Lab + identifiability/ambiguity → P1 data engine → P2 structured beliefs on state (with a rolling visual pipeline) → P3 experimentation & tasks ‖ P5 perception on cloud GPU → P4 memory/transfer/continual → P6 benchmark hardening + literature pass → P7 browser demo → P8 real-world validation → P9 report & release (v1.0.0).

**No implementation will begin until the owner explicitly approves.**
