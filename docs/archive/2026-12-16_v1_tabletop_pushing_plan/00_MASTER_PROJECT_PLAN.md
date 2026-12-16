# 00 — Master Project Plan

**Project:** Ground Truth — Physical Prediction v0.1
**Status:** Planning complete, **awaiting owner review**. No implementation has started. Nothing has been downloaded, trained or provisioned.
**Date:** 2026-12-16

---

## 1. Overview

Ground Truth began as a startup idea: robots that learn how unfamiliar objects behave by experimenting with them. The startup is paused. The idea is now being built as an **open research project, published on Hugging Face**.

**What we're building:** a small **probabilistic, action-conditioned world model for tabletop pushing** that:
1. **infers hidden physics** (mass, centre of mass, table friction, pusher friction) from a few pushes of an object;
2. **predicts several possible outcomes** with **calibrated uncertainty**;
3. **chooses its next push** to learn as fast as possible (curiosity);
4. is trained on **our own MuJoCo simulation** and tested on **held-out objects, unseen physics and real robot data**.

**Single most important finding from planning:** in slow pushing, **an object's motion does not depend on its mass or the table's friction**. Those properties can only be learned with force sensing or different kinds of pushes (`01_…` §7). That is a risk (R-01), and it is also the scientific core of the curiosity story: *different experiments reveal different hidden properties, and the model must learn which experiment to run.*

## 2. Planning documents

| # | Document | Purpose |
|---|---|---|
| 01 | [Project Definition](01_PROJECT_DEFINITION.md) | Problem, goals/non-goals, six capabilities → v0.1, hypotheses H1–H7, identifiability, positioning |
| 02 | [System Architecture](02_SYSTEM_ARCHITECTURE.md) | Components, closed loop, interfaces, data flow |
| 03 | [Model Design](03_MODEL_DESIGN.md) | Formulation, architecture, uncertainty, multimodality, selector, v0.2 path |
| 04 | [Data Strategy](04_DATA_STRATEGY.md) | Sim spec, θ ranges, action modes, schema, splits, real-data audit, licences |
| 05 | [Training & Experiment Plan](05_TRAINING_EXPERIMENT_PLAN.md) | Experiments E0–E11, pass criteria, compute, stop rules |
| 06 | [Evaluation & Benchmarking](06_EVALUATION_BENCHMARKING.md) | Metrics, baselines B0–B7, statistics, report templates |
| 07 | [Repository & Engineering Plan](07_REPOSITORY_ENGINEERING_PLAN.md) | Layout, tooling, tests, reproducibility |
| 08 | [Infrastructure & Cost Plan](08_INFRASTRUCTURE_COST_PLAN.md) | Hardware, disk, free services, £0 budget |
| 09 | [Execution Roadmap](09_EXECUTION_ROADMAP.md) | Milestones M0–M7, acceptance criteria, critical path |
| 10 | [Research & Publication Strategy](10_RESEARCH_PUBLICATION_STRATEGY.md) | Artefacts, framing, related work, licensing, claim discipline |
| 11 | [Risk & Assumptions Register](11_RISK_ASSUMPTIONS_REGISTER.md) | R-01…R-17, A-01…A-11, invalidation conditions |
| 12 | [Technical Decision Log](12_TECHNICAL_DECISION_LOG.md) | D-001…D-017, open questions Q-01…Q-17 |

## 3. Architecture summary

```mermaid
flowchart LR
    SIM[MuJoCo push sim<br/>hidden θ] --> DATA[Data engine<br/>schema · QA · splits]
    REAL[MIT Push / Omnipush adapters] --> DATA
    DATA --> WM[World model<br/>set encoder → belief → mixture head<br/>× 5-member ensemble]
    WM <--> SEL[Curiosity selector<br/>epistemic uncertainty / BALD]
    SEL -->|chosen push| SIM
    WM --> EVAL[Evaluation<br/>accuracy · calibration · AL curves · sim→real]
    WM --> HF[HF release<br/>dataset · model · Space demo]
```

## 4. Model development strategy
1. **Prove the physics is learnable** (E0 identifiability) before any model.
2. **Establish floors and ceilings:** persistence, no-context MLP, oracle-with-true-θ (E1–E2). The oracle gap tells us how much hidden physics matters.
3. **In-context world model** (E3): improves with each observed push, with no gradient updates at test time.
4. **Honest uncertainty** (E4): ensemble + mixture, evaluated for calibration and sharpness.
5. **Curiosity** (E5): compare 6 selectors + oracle on pushes-to-threshold. This is the main contribution.
6. **Transfer** (E7, E8): unseen physics/shapes; sim-only vs real-only vs sim→real on real data.
7. **v0.2:** images, multi-object, object memory, JaCA-style baseline.

## 5. Research objectives (hypotheses; all untested)
H1 beats simple baselines · H2 force helps where theory says it should · H3 calibrated, useful uncertainty · H4 improves with more pushes · H5 curious pushing beats random · H6 multiple-futures output helps at low context · H7 transfers (OOD, sim→real). Details and thresholds: `01_…` §6, `06_…`.

## 6. Milestones

| ID | Milestone | Effort (focused days) | Gate |
|---|---|---|---|
| M0 | Planning approved | — | Owner sign-off |
| M1 | Sim + identifiability (E0) | 4–6 | E0 pass |
| M2 | Data engine + sim dataset v0.1 | 3–5 | QA + leak-free splits |
| M3 | Baselines (E1–E2) | 3–4 | Meaningful oracle gap |
| M4 | World model + uncertainty (E3, E4, E6, E7) | 6–10 | H1/H3/H4 verdicts |
| M5 | Active selection (E5) | 4–6 | H5 verdict |
| M6 | Real data (audit, E8, E9) | 6–10 | Sim→real table |
| M7 | Release on HF + report | 5–8 | Reproducible from a clean clone |
| | **Total** | **31–49** | |

## 7. Critical dependencies
1. **E0 identifiability:** gates everything downstream.
2. **Oracle gap (E2):** gates the value of in-context inference and curiosity.
3. **Disk space:** only 12 GB free. Resolve before M2 (Q-16).
4. **Real data:** MIT Push available (licence unstated). Omnipush has a CC BY 4.0 licence but its data was corrupted in 2021 and its server is unreachable.
5. **Owner decisions** listed in §8.

## 8. Outstanding decisions (needs owner approval)

**Blocking M1:**
- **D-004 / Q-02:** single-object tabletop pushing in MuJoCo.
- **D-007 / Q-03:** state-based v0.1; images in v0.2.
- **D-008 / Q-05:** include a pusher-force channel (with ablation).
- **Q-04:** which hidden parameters are in scope (default: CoM, pusher friction, mass, table friction, subject to E0).
- **Q-06:** push modes (default: slow + constant-force).
- **Q-12 / Q-13:** Python env tool; local git only vs a public repo now.

**Needed later:**
- Q-01 time per week · Q-16 disk space (before M2) · Q-11 W&B · D-015/Q-17 thresholds (before M3) · Q-07 object memory scope · Q-08 email Omnipush authors · Q-09 real split · Q-10 licences · Q-14 MIT Push weight release · Q-15 IP/disclosure (before release).

## 9. Recommended first implementation milestone

**M1: environment, simulator and E0 identifiability study** (4–6 focused days).
- Set up the repo (local git) and a fresh Python env. Install MuJoCo.
- Build the push scene with ≥ 4 shapes, randomised θ, slow and constant-force pushes, and force readout.
- Run E0: a sensitivity table showing which hidden parameters each push type reveals. Check determinism and failure rates.
- No downloads (beyond Python packages), no training.
- Output: `reports/e0_identifiability.md` plus rendered example pushes. This confirms or overturns the main design assumption before anything is built on it.

---

## 10. Consistency review (performed 2026-12-16)

### 10.1 Contradictions found and resolved in the documents
| # | Issue | Resolution |
|---|---|---|
| C-1 | `09_…` listed D-005/D-006 (already agreed) as blocking approvals | Corrected to D-004, D-007, D-008, D-017, Q-04, Q-06 |
| C-2 | MIT Push shape replicas (incl. hex/butterfly) in sim training variant C′ could leak into held-out shape splits | Leakage rule added in `04_…` §2.2 |
| C-3 | Model input wording implied absolute pose is used | Clarified: object-frame quantities only (`03_…` §1) |

### 10.2 Contradictions with earlier conversation (flagged for the owner)
| # | Earlier statement | Correction |
|---|---|---|
| C-4 | "A fixed dataset can't answer a push nobody recorded, so active learning needs a simulator." | Still true for *closed-loop* experimentation. But **pool-based** active selection over recorded pushes is possible on real data (E9). The earlier statement was too strong. |
| C-5 | The earlier outline said the model would learn "mass, friction and centre of mass" from pushes | Only true with force sensing or non-slow pushes (`01_…` §7). Slow-push kinematics cannot reveal mass or table friction. |
| C-6 | The pitch's "physical-experience device" and quadruped | Explicitly out of scope; this is a sim + public-data project. |

### 10.3 Remaining tensions (not resolvable by the planner)
| # | Tension | Needs |
|---|---|---|
| T-1 | Owner's "OBSERVE: images, video, depth" vs. the proposed state-based v0.1 | Owner approval of D-007 |
| T-2 | "Train on both sim and real" (agreed) vs. the unstated MIT Push licence | Q-14 decision on publishing real-trained weights |
| T-3 | Combining all six ideas vs. finishing v0.1 (scope risk R-10) | Owner to accept the v0.1/v0.2 split (`01_…` §4–5) |
| T-4 | Public release of the core startup idea vs. a possible future revival | Q-15 |

### 10.4 Missing dependencies
- Owner's time budget (Q-01), so no calendar dates exist.
- Disk space (Q-16) before data generation.
- A **full literature review** is not done. Only targeted searches were run this session. Several references are cited from planner knowledge and flagged `[prior knowledge]` in `10_…` §3, to be verified before the report.
- JaCA was only partially read (no code release). E11 depends on reimplementation from the paper.

### 10.5 Unsupported assumptions (all in `11_…` §2)
- Sim throughput, training times and demo latency are **estimates** (A-02, A-03, A-09), to be replaced by measurements at M1/M4/M7.
- MIT Push contents (A-05, A-06) come from the project page and papers, **not from inspecting files**.
- The quasi-static invariance (A-04) is standard theory, but our simulator's behaviour is unverified until E0.
- The H3/H4/H5 thresholds (D-015) are judgement calls, not derived from data.

### 10.6 Decisions requiring human approval
See §8. Nothing marked PROPOSED will be implemented until approved. **Implementation will not begin without explicit approval.**
