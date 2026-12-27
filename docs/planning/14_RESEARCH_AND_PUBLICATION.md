# 14 — Research & Publication Strategy

> **Updated 2026-12-27 (D-164 to D-168):** the main goal is now to beat ContextWorld; see [`20_CONTEXTWORLD_PLAN.md`](20_CONTEXTWORLD_PLAN.md), which wins wherever the two disagree. Two papers. Paper 1: which touches reveal which hidden properties (Phase 0). Paper 2: the world model and ContextWorld. COJA and every borrowed idea are credited. "Best known result" is claimed only per task, after a fresh search. Trained weights now use third-party data (CC BY 4.0, and MIT for the original sets as listed), so attribution is required.

**Status:** AGREED: public GitHub + Hugging Face model/dataset (subject to licensing), and a Space if feasible (owner brief). PROP: everything else.

---

## 1. Release artefacts (single coherent release, v1.0.0)

| Artefact | Where | Notes |
|---|---|---|
| Code (Lab, model, experiments, eval, viz, web demo) | GitHub (public at release; D-121) | Licence D-116 |
| **Ground Truth Lab Benchmark** (generator, splits, protocols, identifiability matrix) | GitHub + HF Datasets | Contributions K3/K5 |
| State-level datasets + rendered preview subset | HF Datasets | CC BY 4.0 PROP |
| Trained weights (L0, L1, and L2 if successful) + model card | HF Hub | Trained only on our own data, so no third-party data licence issues (FACT by design) |
| Interactive demo | HF Static Space + GitHub Pages | `11_…` |
| Video reel + Rerun recordings | README, HF, report | Honesty rules `11_…` §1 |
| Technical report | `docs/report/` → PDF; optional arXiv | Structure from `context/05…` §6 |

## 2. Framing

**Working title (placeholder):** *Ground Truth: An Experimental World Model that Learns What Objects Are Like by Testing Them*

**Abstract skeleton (to fill only with measured results):** We introduce (i) an interactive lab benchmark with ground-truth hidden physical properties and relations, and an identifiability map of which experiments reveal which properties; (ii) a small object-centric world model that maintains per-object, persistent and calibrated property beliefs; and (iii) an experimenter that selects actions by expected information gain over those beliefs. We evaluate prediction, calibration, identification efficiency, memory, transfer and downstream task success against [baselines]…

**Claims we will not make:** "understands physics"; "general world model"; "state of the art" (without fair comparisons); "novel" for any borrowed component (`03_…` §7); real-world capability beyond what the small P8 validation (D-128) actually measures. Real-world results are described as "small-scale validation", with exact n.

## 3. Claim discipline
Evidence-state wording from `context/05…` §7. Every README/report statement is tagged Implemented / Run / Measured / Planned / Hypothesis (`context/03…` §10).

## 4. Literature verification backlog (before writing the report)
Everything marked ◐ or ○ in `01_…` must be verified from the primary source:
- ◐ full texts: PhysiCalWorld (2610.30125), JaCA (2612.16033), DreamSAC (2603.07545), PhyPush (2605.26284), HyperDynamics (2103.09439), active tactile perception (2312.00215), *Tracking Is Not Permanence* (2610.07355), MemoBench (2606.27537), *How Many Exposures…* (2611.12324), OneWorld (2609.30946), ConfAL-WM (2608.25572).
- ○ prior-knowledge citations: Ha & Schmidhuber 2018; C-SWM; Interaction Networks; Plan2Explore; ICM; RND; BALD; Bohg et al. survey; PETS; Neural Processes; ANP; Volpp et al. Bayesian aggregation; EWC; PSRs (Littman, Sutton & Singh 2002); Mason 1986; Lynch & Mason 1996; DINOSAUR; MuJoCo licence; DINOv2 licence; MuJoCo Menagerie.
- A **fresh search** in Phase 1 and within 4 weeks of release (the field moves monthly; three directly relevant papers appeared in Oct–Dec 2026).

## 5. Licensing and IP checklist
| Item | Status | Action |
|---|---|---|
| Code licence | OPEN (Apache-2.0 recommended: patent grant, permissive) | D-116 |
| Data/benchmark licence | PROP CC BY 4.0 | D-116 |
| Weights | Our data only → same licence as code/data | D-116 |
| Dependencies (MuJoCo, PyTorch, Rerun, ONNX Runtime, three.js) | Permissive (Rerun ✔ MIT/Apache; others ○ to verify) | NOTICE file |
| Any pretrained component used in an ablation (e.g. DINOv2) | ○ verify licence | Only ablations; not in the shipped model unless licence-clear |
| Public disclosure of the original startup idea | `context/05…` §8 flags patent considerations | **D-117: owner must confirm** |

## 6. Venues (optional; only if results justify)
Workshop tracks on world models, embodied AI or robot learning at major ML/robotics conferences. A full-paper attempt only if H1/H4 results are strong. arXiv may require endorsement for first-time submitters ○. Deadlines must be checked when results exist.

## 7. Portfolio presentation (owner goal: CS/AI-ML CV)
- README top: a 10-second hero GIF of the agent experimenting with "reveal truth" on, a one-paragraph summary, a link to the live demo, and a results table.
- A "What I built" section that separates original implementation from borrowed methods (from `03_…` §7). This is the most credible signal for reviewers.
- Short write-up/blog with the identifiability insight and the honest negative results.

## 8. Release sequence
Freeze → full evaluation → literature re-check → licence review → secrets scan → clean-clone reproduction → publish code, data, weights, demo → tag v1.0.0 → announce → track issues without silently changing reported results (`context/05…` §9).
