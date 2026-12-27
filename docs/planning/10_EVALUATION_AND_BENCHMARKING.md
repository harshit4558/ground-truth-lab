# 10 — Evaluation & Benchmarking

> **Updated 2026-12-27 (D-164 to D-168):** the main goal is now to beat ContextWorld; see [`20_CONTEXTWORLD_PLAN.md`](20_CONTEXTWORLD_PLAN.md), which wins wherever the two disagree. ContextWorld is the main exam, with the targets in `20_…` §2 and the harder friction test in §5. Our own lab benchmark comes later.

**Status:** PROP. Metrics are pre-registered. Changes after a `freeze-*` tag are logged in `17_…` and disclosed in the report.

---

## 1. Principles
- Ground truth exists for everything (that's the point of the Lab). Every claim is checked against it.
- Unit of analysis = **world/object**, not frame. Bootstrap CIs over worlds (2,000 resamples), ≥ 3 seeds.
- Primary comparisons are declared up front (§5). Everything else is labelled exploratory.
- Report physical units (mm, degrees, kg, N) alongside normalised metrics.
- Failures get as much attention as successes (failure galleries).

## 2. Metric families

| Family | Metrics | Hypotheses |
|---|---|---|
| **Prediction** | Object position error (mm), orientation error (°), ADE/FDE over the horizon, sensor (force) error (N), contact-event F1; split into *property-dependent events* vs all | H2, H6, H8 |
| **Probabilistic quality** | NLL; 50/90/95% coverage; PIT/calibration error; sharpness; error-detection AUROC | H3 |
| **Belief quality** | Probe R²/error per property; belief NLL of true θ (via probe-calibrated Gaussian); belief coverage | H2, H4 |
| **Experimentation** | Interactions-to-target and cost-to-target; area under the identification curve; primitive-choice profile vs identifiability matrix; disambiguation rate on ambiguity cases A1–A10; noisy-TV robustness. **Accuracy scored only on variables identifiable under the executed experiments; calibration scored on all** (`18_…` §5) | H4 |
| **Relational / counterfactual** | Relational event F1 (contact, support, co-motion); relation-type AUROC; counterfactual outcome error vs the simulator's counterfactual **distribution**. Chaotic queries (outcome flips in > 10% of perturbed runs) are scored only for calibration (`19_…` §2.1) | H9, H11 |
| **Identity & memory** | Identity accuracy and calibration per distinguishability class; harmful-merge rate; changed/same/different classification (P-MEM-5) | H5 |
| **Reality** | Track R1 real push prediction error; Track R2 hidden-mass ranking, CoM-side accuracy, relation detection, calibration, pushes-to-confidence | H12 |
| **Memory** | Experiments saved on re-encounter; retrieval accuracy; look-alike confusion; change-detection precision/recall/latency | H5 |
| **Transfer** | Degradation ratio per axis; uncertainty response (OOD vs ID epistemic) | H6 |
| **Usefulness** | Downstream task success; success gap to ORACLE-θ | H7 |
| **Perception** | Pose error; mask mIoU; FG-ARI (L2); identity retrieval accuracy | H8 |
| **Relations** | Relation-belief AUROC/accuracy vs truth | H9 |
| **Continual** | Backward/forward transfer, forgetting | H10 |
| **Efficiency** | Params, train GPU-hours, inference latency (CPU, browser) | reporting |

## 3. Baselines

| ID | Baseline | Type | Implementation |
|---|---|---|---|
| BL-PERSIST | Persistence / constant velocity | trivial | ours |
| BL-MONO | Monolithic latent dynamics (RSSM-/JEPA-style, scene vector) | structure ablation | ours, following DreamerV3/LeWM designs ✔ |
| BL-OC | Object-centric dynamics without beliefs (SlotFormer-/C-SWM-style, recent-history window) | structure ablation | ours |
| Rev. 2 ladder | BL-CTXFREE, BL-PREFIX, BL-LONGHIST, BL-SCENE-U, BL-NRI, BL-EST (definitions in `03_…` §9; ladder adopted from PhysiCalWorld ✔F, credited) | H1 | ours |
| BL-SCENE | Scene-level in-context physics descriptor (PhysiCalWorld-style ◐) | closest recent method | ours (re-implementation from paper; code availability OPEN) |
| BL-JAC | JaCA-style Jacobian condition inference ◐ | recent method | optional; ours from appendix |
| BL-GNN-ENS | CEE-US-style GNN ensemble with disagreement exploration ✔ | curiosity method | ours |
| X0–X4 | Random, round-robin, disagreement, error-seeking, γ-progress | selectors | ours |
| ORACLE-θ | World model given true properties | upper bound | ours |
| REF-SYSID | Simulator-in-the-loop parameter fitting | identification reference | ours (uses MuJoCo + optimiser) |

**External code (if available and licensed):** DINO-WM (open-sourced per paper ✔) and LeWM (GitHub repo listed ✔) may be run on our Lab renders as **external** pixel-world-model baselines for prediction quality (not experimentation). Licences and code must be checked before use (task in Phase 6).

## 4. Benchmark: "Ground Truth Lab Benchmark" (contribution C4)
A public suite: generator + fixed evaluation seeds per split + protocols (P-ID, P-TASK, P-MEM, P-REL, P-CONT, P-CF counterfactual) + identifiability matrix + ambiguity catalogue + per-episode identifiability labels + reference results for all baselines. Others can plug in their world model via a small Python interface (`predict`, `update_beliefs`/`observe`, `select`).

## 5. Primary pre-declared comparisons
1. **H1:** belief model vs BL-SCENE on multi-object heterogeneous scenes (prediction NLL).
2. **H2:** belief model vs BL-OC (property-dependent event error), and gap closure to ORACLE-θ.
3. **H4:** X5 (EIG) vs the best of X0–X4 (interactions-to-target).
4. **H5:** memory vs no memory (experiments on re-encounter).
5. **H8:** pixel system (L1/L2) vs L0 (gap-closure retention).

## 6. Reporting templates
- Main prediction table per split × model × k.
- Identification curves (probe error vs interactions) per selector, with CIs.
- Calibration plots.
- Memory and transfer tables with uncertainty columns.
- Task success bar charts with the oracle line.
- **Failure gallery:** worst 10 + random 10 cases per protocol, rendered as videos with overlays (`11_…`).

## 7. "Ready to publish" criteria
All primary comparisons are on frozen configs with ≥ 3 seeds; calibration is reported for every probabilistic model; the failure gallery has been reviewed; every figure regenerates from a script and a commit; the literature check has been repeated within 4 weeks of release.
