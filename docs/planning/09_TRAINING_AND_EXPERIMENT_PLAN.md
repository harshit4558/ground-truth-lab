# 09 — Training & Experimentation Plan

> **Updated 2026-12-27 (D-164 to D-168):** the main goal is now to beat ContextWorld; see [`20_CONTEXTWORLD_PLAN.md`](20_CONTEXTWORLD_PLAN.md), which wins wherever the two disagree. Training follows stages CW1 to CW4 (`20_…` §6). E1 to E14 are postponed. The rules in §3 (seeds, selection, logging) still apply.

**Revision 2 (2026-12-16):** E0 expanded into Phase 0 studies (`19_…`); E4 uses the PhysiCalWorld-style baseline ladder; E13 (real-world) and E14 (relational/counterfactual) added; compute in `13_…` §4.
**Status:** PROP. Experiments are ordered by dependency and by **how early they can falsify the plan**. Each has a pass criterion set before training. "Fail" means report it and adapt, not silently drop it.

---

## 1. Experiment map

```mermaid
flowchart TD
    E0[E0a–f Phase 0: fidelity, identifiability, ambiguity, relevance] --> E1[E1 Baselines on state L0]
    E1 --> E2[E2 Belief world model on L0]
    E2 --> E3[E3 Uncertainty + multiple futures]
    E2 --> E4[E4 Object vs scene beliefs H1]
    E3 --> E5[E5 Active experimentation H4]
    E5 --> E6[E6 Downstream tasks H7]
    E3 --> E7[E7 Memory H5]
    E3 --> E8[E8 Transfer H6]
    E7 --> E9[E9 Continual consolidation H10]
    E5 --> E10[E10 Relations H9]
    E2 --> P1[P1 Perception L1]
    P1 --> E11[E11 Pixel system: rerun E2/E3/E5/E7 at L1 — H8]
    P1 --> P2[P2 Unsupervised slots L2]
    P2 --> E12[E12 Rerun key experiments at L2]
    E2 --> E14[E14 Relational events + counterfactuals H11]
    E5 --> E13[E13 Real-world validation H12]
    E7 --> E13
```

## 2. Experiments

| ID | Question | Protocol | Pass criterion (PROP; owner approves thresholds, D-115) | Compute (EST) |
|---|---|---|---|---|
| **E0a–f** | Is the lab sane? Which experiments reveal which properties/relations? Which cases are ambiguous? Do hidden variables matter? | Phase 0 studies, fully specified in `19_…` §3–4 | HP0-1..HP0-6 | CPU, hours–days |
| **E1** | How good are simple and strong-structure baselines? | Persistence; constant velocity; BL-OC (object dynamics without beliefs); BL-MONO; **ORACLE-θ** (true properties as input) on L0 | ORACLE-θ clearly beats BL-OC (gap ≥ 30% error reduction on property-dependent events), otherwise hidden properties don't matter enough and the lab must be redesigned | M1, hours |
| **E2** | Do in-context beliefs work? | Belief model; error vs number of interactions k on test-ID | Closes ≥ 50% of the BL-OC→ORACLE-θ gap by k=5 (random experiments) | M1 or GPU, ~5–20 h total |
| **E3** | Is uncertainty honest? Are futures sensible? | Calibration (coverage, PIT), sharpness, error-uncertainty AUROC; hypothesis-sampled futures collapse with k | 90% interval coverage within ±5 pp; AUROC > 0.7; predictive entropy decreasing in k | light |
| **E4** | Structured (object+relation+environment) vs scene-level beliefs (H1) | Same budget and context: belief model vs the ladder BL-CTXFREE, BL-PREFIX, BL-LONGHIST, BL-SCENE (PhysiCalWorld-style), BL-SCENE-U, BL-NRI, BL-EST, ORACLE-θ (`03_…` §9) on multi-object scenes with heterogeneous θ and relations | Object-level significantly better (object-level bootstrap CI) on scenes with ≥ 2 differing objects; parity on 1-object scenes (sanity) | ~5 h |
| **E5** | Does EIG experimentation identify properties and relations faster? (H4) | **Prerequisite:** EIG estimator validation suite passes (`06_…` §2.2). P-ID with selectors X0–X6 + X5-SIM + latent-entropy (FOCUS-style) + coverage (2610.34711-style), ORACLE; includes the ambiguity cases A1–A10 (`18_…` §4): does the agent pick the disambiguating experiment? Accuracy scored only on identifiable variables | X5 needs ≥ 25% fewer interactions **or** ≥ 25% less cost than the best non-oracle baseline to reach the target probe accuracy; chooses primitives consistent with the identifiability matrix | eval-heavy, ~10–30 h CPU/GPU |
| **E6** | Does knowing help doing? (H7) | P-TASK: plan with prior beliefs vs after T experiments vs ORACLE-θ | Success after experimenting significantly higher than without; report gap to oracle | ~10 h |
| **E7** | Does memory help? (H5) | P-MEM-1..4 | ≥ 30% fewer experiments on re-encounter; change detection F1 ≥ 0.8 | light |
| **E8** | What transfers? (H6) | All transfer splits; report performance and uncertainty response | Reported per axis; uncertainty higher on OOD than ID for ≥ 4 of 6 axes | light |
| **E9** | Can it improve without forgetting? (H10) | P-CONT with replay vs naive fine-tuning vs frozen | Replay: forward gain with backward-transfer loss < 10% relative | ~10 h |
| **E10** | Can hidden relations be discovered? (H9) | P-REL | Relation AUROC > 0.85 within T=10 with X5 | ~5 h |
| **E13** | Does sim-trained belief inference and experiment selection transfer to reality? (H12) | Track R1 (MIT Push offline: friction/material belief + push prediction vs context-free) and Track R2 (owner tabletop, human-executed EIG vs checklist) (`04_…` §7) | R1: belief model beats context-free baseline on real push prediction; R2: hidden-mass ranking accuracy and CoM-side accuracy above chance with calibrated uncertainty; EIG ≤ checklist pushes-to-confidence. Small n: exact counts reported, no overstated significance | light |
| **E14** | Does the model capture how objects affect one another? (H11) | Relational event prediction (contact, support change, co-motion) and counterfactual queries (remove/alter/cut) vs simulator counterfactual truth | Event F1 > 0.8 (EST); counterfactual outcome error within 1.5× factual error; beats BL-MONO and BL-SCENE | light |
| **P1** | L1 perception quality | Train segmenter + object encoder; evaluate pose error, mask mIoU, identity retrieval | Pose error < 5 mm / 5°; mIoU > 0.9 on test-ID (EST thresholds) | GPU 3–8 h |
| **E11** | Pixel system (H8) | Re-run E2/E3/E5/E7 with L1 perception, world model fine-tuned on L1 outputs | Retains ≥ 70% of L0 gap-closure (D-115) | GPU 10–20 h |
| **P2/E12** | Unsupervised slots | SAVi-style slots; then re-run key experiments | Decomposition FG-ARI > 0.85 (EST); otherwise fallback documented | GPU 20–60 h |

## 3. Training protocol (all learned components)
- Config-driven runs. The resolved config, commit, data manifest hash and environment are saved.
- **Seeds:** 3 per reported configuration (5 for headline comparisons, if compute allows).
- **Model selection on val only.** Test evaluated after a `freeze-*` tag.
- Hyper-parameter search: small grids, budget-capped (≤ 20 runs per component), documented.
- Early stopping on val predictive NLL. Checkpoints: best + last.
- Logging: local JSONL + TensorBoard. W&B optional (external account, D-118).

## 4. Ablations (each answers "is this component necessary?")
| Ablation | Tests |
|---|---|
| AB-AGG: mean-pool / RNN aggregation vs Bayesian aggregation | Uncertainty shrinkage, calibration |
| AB-ENS: no ensemble / full ensemble / shared-trunk heads | Model uncertainty value, cost |
| AB-FORCE: no force/torque input | Identifiability claims |
| AB-DEPTH: RGB-only | Perception |
| AB-PRIOR: no appearance prior | Transfer and memory |
| AB-SUP: R2 supervised beliefs vs R1 unsupervised | Value of privileged labels |
| AB-DIM: d_φ ∈ {4, 8, 16} | Capacity |
| AB-PRETRAIN: frozen pretrained visual features vs own encoder | Perception choice |

## 5. Compute budget summary
Recomputed in `13_…` §4 with verified/estimate/uncertain labels: **~80–230 GPU-hours (central ≈ 130)**. The L0 science needs no cloud GPU.

## 6. Stop / redesign rules
- Phase 0: a variable no primitive set can reveal → add a primitive/sensor, or keep it as nuisance variation and exclude it from identification claims (D-124). Document.
- E1: the ORACLE-θ gap is small → hidden properties don't matter. Widen ranges, add property-sensitive fixtures (ramp, ledge, scale) before continuing.
- E2: no improvement with k after a 1-week debugging budget → fall back to the scene-level descriptor (Option B in `01_…` §6) and report it.
- E5: EIG ≤ baselines → keep it as a negative result, with analysis (identifiability, distribution shift, myopia). Try 2-step lookahead once.
- P2 fails its threshold → final system on L1 (documented fallback; pixels are still the input).
