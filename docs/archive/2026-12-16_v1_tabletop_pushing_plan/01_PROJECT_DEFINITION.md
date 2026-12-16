# 01 — Project Definition

**Project:** Ground Truth — Physical Prediction v0.1 (working name, from `context/05_Research_and_Publication_Plan.md`)
**Status:** Planning. Nothing is implemented. No results exist.
**Last updated:** 2026-12-16

### Status labels used across all planning documents

| Label | Meaning |
|---|---|
| **FACT** | Established, verifiable (published source, measured local environment) |
| **AGREED** | Decided by the project owner in conversation |
| **PROPOSED** | Recommended by the planner; **needs owner approval** |
| **HYPOTHESIS** | A research claim to be tested; may turn out false |
| **OPEN** | Unresolved question; listed in `12_TECHNICAL_DECISION_LOG.md` |

---

## 1. One-sentence definition

A small, **action-conditioned physical world model** for tabletop pushing. From a few pushes, it infers an object's **hidden physical properties**, predicts **several possible outcomes with honest uncertainty**, and **chooses its own next push** to learn as fast as possible. It is trained on simulated data we generate, and tested on real robot pushing data.

## 2. Context and motivation

- Ground Truth began as a startup idea, a "physical intelligence layer" for robots (`context/01_Ground_Truth_Master_Vision.md`). **AGREED:** the startup is paused. The idea is being built as an **open research and portfolio project**, published on Hugging Face.
- The core startup thesis was *observe → estimate → predict → select experiment → interact → measure → update → reuse*. That thesis carries over unchanged. Everything commercial (hardware device, quadruped, £250k raise, SDK) is **out of scope**.
- The owner chose six capabilities to combine (conversation, 2026-12-16). See §5.

## 3. The problem, in plain terms

A robot can recognise a box but not know **how heavy it is, where its weight sits, or how slippery the table is**. Those hidden properties decide what a push will do. A camera cannot see them. They can only be **inferred by interacting**.

Three gaps this project targets:
1. **Inference gap:** a model has to infer hidden properties from a handful of interactions, not thousands.
2. **Honesty gap:** a model should know when it *doesn't* know, and should represent several plausible futures instead of one confident guess.
3. **Curiosity gap:** a model should *choose* interactions that teach it the most, instead of waiting for whatever data arrives.

## 4. Goals and non-goals

### Goals (v0.1)
- G1. A reproducible simulator and data engine for tabletop pushing with randomised hidden physics. **AGREED** (own sim data), **PROPOSED** (MuJoCo, exact design).
- G2. A world model that improves its predictions **in-context** as it sees more pushes of the same object.
- G3. Uncertainty that is **measured** for calibration, not just reported.
- G4. A multi-outcome (multimodal) predictive distribution.
- G5. An active experiment selector that beats random pushing on a pre-registered metric, **if the evidence supports it.** A negative result is still publishable.
- G6. Evaluation on **held-out objects**, **out-of-range physics**, and **real robot data**. **AGREED:** train on both sim and real, splitting by object.
- G7. A public release: code, dataset, model card, technical report and an interactive demo on Hugging Face. **AGREED** (HF), **PROPOSED** (exact artefact list).

### Non-goals (v0.1)
- Pixel or video generation, and training a large or foundation model.
- Real robot hardware, or autonomous experimentation in the physical world.
- Multi-object scenes, cross-embodiment transfer, deformables, tipping and 3-D stacking (deferred to v0.2+).
- Claims of "understanding physics", "general world model" or "state of the art" (see claim discipline in `10_RESEARCH_PUBLICATION_STRATEGY.md`).

## 5. The six capabilities and how v0.1 covers them

| # | Owner's idea | v0.1 realisation | Primary test | Status |
|---|---|---|---|---|
| 1 | Learns through experiments | Context of past pushes conditions every prediction | H4 | Core |
| 2 | Internal physics engine | Object-centric low-dimensional state plus a latent "physics belief" per object. Full multi-object graph dynamics deferred | H1, H7 | Partial (v0.2 full) |
| 3 | Understands what it can't see | Infers mass, friction, centre of mass (CoM) and pusher friction. Probes test whether the belief encodes them | H2, H4 | Core |
| 4 | Multiple possible futures | Mixture-density output plus ensemble | H3, H6 | Core |
| 5 | Learning across environments | Out-of-range physics, unseen shapes, sim→real, unseen real surfaces | H7 | Core |
| 6 | Curiosity | Acquisition function over candidate pushes (epistemic uncertainty / information gain) | H5 | Core, and the **main differentiator** |

Owner's extra questions, and how they are handled:
- *Persistent internal world:* per-object belief memory. **PROPOSED, stretch** (see `03_MODEL_DESIGN.md` §8).
- *Cause and effect:* every push is an intervention. The data is interventional by construction. No separate causal module is planned.
- *Curiosity, instincts, survival:* curiosity yes (idea 6). Instincts and survival have no operational meaning here and are **excluded**.
- *Imagination:* the model can evaluate pushes it has not executed. The experiment selector depends on this.

## 6. Research questions and hypotheses

| ID | Hypothesis (HYPOTHESIS: all untested) | Maps to |
|---|---|---|
| **H1** | An action-conditioned model beats persistence and a no-context MLP on held-out objects (final-pose error, mm/deg). | Blueprint H1 |
| **H2** | Adding a pusher-force channel improves hidden-property inference and prediction, specifically where §7 says kinematics alone is insufficient. | Blueprint H2 |
| **H3** | Predictive uncertainty is useful: (a) interval coverage within ±5 percentage points of nominal on held-out data; (b) predicted uncertainty ranks errors (AUROC > 0.7 for detecting top-10% error cases). *Thresholds PROPOSED.* | Blueprint H3 |
| **H4** | Prediction error falls as the number of context pushes *k* rises, closing ≥50% of the gap between k=0 and a true-parameter oracle by k=5. *Threshold PROPOSED.* | Blueprint H4 |
| **H5** | Selecting pushes by epistemic uncertainty reaches a target error with ≥25% fewer pushes than random selection, averaged over held-out objects. *Threshold PROPOSED.* | Blueprint H5 |
| **H6** | A mixture output improves negative log-likelihood over a single Gaussian when context is small (k ≤ 2). | Idea 4 |
| **H7** | (a) Performance degradation on out-of-range physics and unseen shapes is quantified. (b) Sim pre-training followed by real fine-tuning beats real-only training on held-out real objects. | Idea 5 |

Each hypothesis has a pre-registered metric in `06_EVALUATION_BENCHMARKING.md`. Negative results will be reported.

## 7. A key physics finding that shapes the whole design (identifiability)

**FACT (standard Coulomb friction mechanics; Mason 1986; Goyal et al. 1991; Lynch & Mason 1996).** Take slow (quasi-static) pushing with uniform friction. The object's **motion is independent of its total mass and of the surface friction coefficient's magnitude**. Both scale the friction "limit surface" uniformly. Motion depends on the **pressure distribution (centre of mass)**, the **pusher–object friction**, shape and contact geometry.

Consequence: a model that sees only slow-push kinematics **cannot** infer mass or table friction, however good it is. To make these properties inferable, the experiment must change:

| Experiment type | Reveals (theory; to be confirmed in experiment E0) |
|---|---|
| Slow position-controlled push, kinematics only | CoM / pressure distribution, pusher–object friction |
| + pusher force sensing | Product μ_surface · m (friction force) |
| Fast strike, object coasts after release | μ_surface (deceleration ≈ μg) |
| Constant-force pushes at two force levels | m and μ_surface separately |

This turns idea 6 (curiosity) into something concrete and testable: **different experiments reveal different hidden properties, and a good selector should learn which experiment to run.** It is also the main scientific risk (R-01 in `11_RISK_ASSUMPTIONS_REGISTER.md`).

## 8. Positioning against prior work (summary; details in `10_…` and `03_…`)

| Work | What it does | What it does *not* do (our space) |
|---|---|---|
| JaCA, arXiv 2612.16033 (Dec 2026) | Infers hidden physics in-context from a visual world model's Jacobian; four sim tasks incl. PushT | No active experiment selection, no calibration evaluation, no real data, no code release (as read 2026-12-16, partial access) |
| PhyPush, arXiv 2605.26284 | Mass/friction from a single push with a transformer | Passive, no choice of pushes |
| HyperDynamics, arXiv 2103.09439 | Meta-learned dynamics for pushing with randomised mass/friction | No active selection or calibrated multimodal outputs |
| Active tactile perception, arXiv 2312.00215 | Info-gathering controller pushes to estimate mass/height | Tactile, single property, not a general dynamics model |
| Omnipush benchmark (arXiv 1910.00618) | Real data; meta-learning baseline (ANP) with NLPD | Data currently unavailable; no active selection |
| ConfAL-WM, arXiv 2608.25572 | Confidence-guided *dataset* selection for video world models | Selects training data, not physical experiments; no hidden physics |
| Plan2Explore (2005.05960), PETS (1805.12114) | Ensemble disagreement for exploration / uncertainty-aware models | RL / control focus, not hidden-property inference in pushing |

**Working contribution claim (PROPOSED; to be revised after results):** *a small, open, reproducible benchmark and model for curiosity-driven physical inference in pushing, with calibrated multimodal predictions, an identifiability-aware experiment design, and sim-to-real evaluation.*

## 9. Success definition for v0.1

v0.1 is successful if **all** of the following hold:
1. The pipeline (sim → data → train → evaluate → release) runs end to end from a clean checkout with one documented command per stage.
2. H1 is tested on a leak-free split, with results reported against all baselines.
3. H3, H4 and H5 are tested and reported, **whether positive or negative**.
4. At least one real-data evaluation (MIT Push, or Omnipush if recovered) is reported.
5. The artefacts are published with licences and a model card.

It is **not** required that every hypothesis is confirmed.

## 10. Stakeholders and constraints

- Owner/researcher: Harshit Sharma. Planner/engineer: Claude Code.
- **FACT (measured 2026-12-16):** Apple M1, 8 GB RAM, 4 performance and 4 efficiency cores, macOS 26.0, Python 3.12.7 (Anaconda), PyTorch 2.8.0 with MPS available, MuJoCo not installed, **12 GB free disk**.
- **AGREED:** no paid hardware. Free-tier tools only unless the owner approves otherwise.
- **OPEN:** time available per week, and target completion date (Q-01).
