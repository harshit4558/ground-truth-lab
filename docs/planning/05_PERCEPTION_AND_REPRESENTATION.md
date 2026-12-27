# 05 — Perception & Representation Learning

> **Updated 2026-12-27 (D-164 to D-168):** the main goal is now to beat ContextWorld; see [`20_CONTEXTWORLD_PLAN.md`](20_CONTEXTWORLD_PLAN.md), which wins wherever the two disagree. Pictures now come first, not after a state-based model. Object slots wait.

**Status:** PROP. The perception route is **D-107/D-108 (needs approval)**.

---

## 1. Goal
Turn raw sensor input (RGB-D frames + effector force/proprioception) into **object slots**. Each slot carries:
- **state:** 3-D position, orientation, linear/angular velocity (estimated over 2–3 frames);
- **identity embedding e_i:** appearance-based, stable across time and across encounters, used for memory;
- **mask/support:** which pixels belong to it (for visualisation and debugging);
- **existence/visibility** flag (for occlusion and object permanence).

The world model (`03_…`) consumes slots. It never sees ground-truth state at levels L1/L2.

## 2. The representation ladder (from `02_…` §6)

| Level | Perception | Training signal | Claim it supports |
|---|---|---|---|
| **L0** | none: ground-truth state + noise | — | "dynamics/belief/experiment science works given perfect perception" (oracle) |
| **L1** | RGB-D → instance segmentation → per-object encoder → state + e_i | Sim masks and states as **supervised** labels during training; predicted masks at test | "the agent perceives from pixels using a learned, supervised perception module" |
| **L2** | RGB-D → **SAVi-style slots** (unsupervised) → state readout + e_i | Reconstruction/feature-prediction loss; optional first-frame centre hints (as SAVi allows) | "object decomposition is learned without labels" |

## 3. Options per level

### 3.1 L1: supervised object perception (recommended first pixel level)
| Choice | Options | Recommendation |
|---|---|---|
| Segmenter | (a) small U-Net trained on sim masks; (b) Slot-Attention with mask supervision; (c) pretrained segmenter (e.g. SAM-family ○) | **(a)**: small, fast, fully ours. Pretrained segmenters are heavy and unnecessary in synthetic scenes |
| Object encoder | (a) CNN on masked RGB-D crops; (b) frozen pretrained features (DINOv2-small ○, licence to verify) + head | **(a) main, (b) ablation**. The owner requires our own model. (b) tests whether pretrained features improve identity robustness |
| State readout | regression heads (position from depth + mask centroid refinement; orientation via 6-D rotation representation) | Regression supervised by sim state |
| Identity embedding | contrastive (InfoNCE) across views/time of the same object vs others, with augmentation | Ours, standard technique ○ |
| Velocity | finite differences of 2–3 consecutive estimates, smoothed | — |

**Gap closure:** the world model is fine-tuned on L1 outputs (not just ground truth), so it learns to tolerate perception noise. Ablation: trained on L0 only vs fine-tuned on L1.

### 3.2 L2: unsupervised slots (research objective, higher risk)
- **Borrowed:** Slot Attention (✔ arXiv 2006.15055), SAVi (✔ arXiv 2111.12594, code open). Feature-reconstruction targets (as in DINOSAUR ○) are an option if pixel reconstruction gives poor decompositions.
- **Ours:** linking slots to persistent identity embeddings and property beliefs; action-conditioned slot dynamics (SlotFormer ✔ is passive).
- Known difficulties (LIT, general knowledge ○): slot models struggle with textured/realistic scenes and need hints. Our lab is visually simple **by design**, which suits them.
- **Fallback:** if L2 decomposition quality (FG-ARI/mIoU, `10_…`) is below threshold after its time budget, the final system uses L1, and L2 results are reported as a finding. This is a fallback for that component only. Pixels remain the input.

### 3.3 Depth and force
- Depth is cheap in sim and makes 3-D pose estimation much easier. RGB-only is an ablation.
- Force/torque and proprioception are first-class observations, not extras. Several properties are only identifiable through force (`04_…` §4).

## 4. Occlusion and object permanence
- Objects can be occluded by other objects or by the effector, or leave the camera view (e.g. fall off a ledge).
- Slots carry a visibility flag. The world model keeps predicting state for invisible objects, and the belief/identity persists in memory.
- Evaluation: permanence probes inspired by *Tracking Is Not Permanence* (◐ arXiv 2610.07355) and MemoBench (◐): hide an object, then test the predicted reappearance location and the retained belief.

## 5. Internal representation analysis (owner requirement: "investigated and evaluated")

| Question | Method |
|---|---|
| Do beliefs encode physical properties? | Linear/MLP probes μ_i → θ_i (R², per property), with held-out objects. Compare with a probe on BL-MONO's latent |
| Are beliefs disentangled? | Probe each property from each latent dimension. Mutual information gap ○ |
| Do beliefs respect identifiability? | Probe accuracy for property X should rise **only** after experiments that reveal X (matrix in `18_…`); on ambiguity cases the belief should keep competing explanations |
| Does the model represent relations and arrangement? | Probe relation type / support / contact from edge latents; relational event F1; counterfactual tests (`03_…` §5) |
| Does perception supply the scene graph? | Perceived contact/support edges vs simulator contacts; relative-pose error on edges |
| Does identity embedding support memory? | Retrieval accuracy for the same object across encounters vs look-alikes with different properties |
| Do slot states track objects? | Position/orientation error vs ground truth; FG-ARI/mIoU of masks |
| What does the model "imagine"? | Render predicted object states as ghost objects in the true scene (`11_…`) |

## 6. Image resolution and budget (EST)
- Training frames: 96×96 RGB-D (PROP; ablate 64 and 128).
- L1 perception params ≈ 2–6 M; L2 ≈ 5–15 M.
- Training: L1 ≈ 3–8 GPU-hours (T4-class); L2 ≈ 10–30 GPU-hours per configuration (EST; LeWM ~15 M reported trainable in hours on one GPU ✔ gives a sanity anchor).
- Frames are **re-rendered on the fly** from logged sim states during training (`08_…`), so disk use stays small.

## 7. Risks specific to perception
- R-P1: L2 slots fail to decompose touching/stacked objects → fallback L1 (documented).
- R-P2: identity embeddings confuse identical-looking objects → that's intended. The memory must use evidence, not only appearance (`07_…`). It is measured explicitly.
- R-P3: perception error dominates dynamics error → report error decomposition (L0 vs L1 vs L2).
