# 03 — World Model Design

> **Updated 2026-12-27 (D-164 to D-168):** the main goal is now to beat ContextWorld; see [`20_CONTEXTWORLD_PLAN.md`](20_CONTEXTWORLD_PLAN.md), which wins wherever the two disagree. The first model follows `20_…` §3 and §4: a small LeWM-type picture model with a belief about hidden physics. The scene-graph design below waits.

**Revision 2 (2026-12-16).** In response to owner review point 2: the internal model is a **structured world state** of objects, spatial arrangement, relations, interactions and hidden physics. Property "cards" are only one *view* of it.
**Status:** PROP. Components marked **borrowed** are established methods we implement ourselves. Components marked **ours** are design contributions under test (`01_…` §4).

---

## 1. The internal world state

At time t the agent maintains a **belief over a latent scene graph**:

  W^t = ( ψ, {o_i}, {r_ij} )

| Level | Content | Uncertainty representation | Example |
|---|---|---|---|
| **Environment ψ** | World-wide physics and regularities: table friction scale, gravity scale, appearance→property rule of the current world | Gaussian over a d_ψ latent (PhysiCalWorld-style scene latent, but probabilistic) | "This table is slippery everywhere"; "in this world, metal-look objects are light" |
| **Object node o_i** | Observable state s_i (pose, velocity, extent/shape), identity embedding e_i, visibility, and **hidden property latent φ_i** | Gaussian over φ_i; pose uncertainty from perception | "Blue cylinder at (x,y), probably heavy, CoM uncertain" |
| **Relation edge r_ij** | **Spatial relation** (relative pose, distance, which faces are near), **contact/support state** (touching, A rests on B), **hidden structural relation** ρ_ij ∈ {none, attached, pinned-to-world, hinged} with continuous parameters (e.g. attachment stiffness, pivot location) | Categorical distribution over relation type + Gaussian over relation parameters | "Red block sits on green block"; "yellow and blue are probably attached (p=0.8)" |

**Spatial arrangement** is explicit: relative poses live on edges, so the model can answer "what is on what", "what is behind what" (with occlusion/visibility) and "what will hit what".
**Interactions** are explicit: the dynamics model is relational (messages along edges), and it predicts **relational events** (contact begins/ends, support changes, attachment-induced co-motion) as well as states.

```mermaid
flowchart TB
    subgraph W["Internal world state W (belief)"]
        PSI["Environment ψ<br/>(table friction, gravity, world rule)"]
        O1["Object 1<br/>s₁, e₁, φ₁~N"]
        O2["Object 2<br/>s₂, e₂, φ₂~N"]
        O3["Object 3<br/>s₃, e₃, φ₃~N"]
        O1 ---|"spatial + contact<br/>+ ρ₁₂ ~ Cat(attached?)"| O2
        O2 ---|"supports"| O3
        O1 ---|"ρ₁₃: none"| O3
        PSI -.-> O1 & O2 & O3
    end
    V1["View: belief cards (properties)"]
    V2["View: scene graph (relations, support, contacts)"]
    V3["View: imagined futures (ghost rollouts)"]
    V4["View: counterfactuals ('remove object 2 → ?')"]
    W --> V1 & V2 & V3 & V4
```

## 2. Model components

### 2.1 Relational interaction dynamics (borrowed structure: Interaction Networks ○, NRI ✔ arXiv 1802.04687, CEE-US GNN ✔; ours: belief- and relation-type conditioning, event heads)
- Graph transformer / message-passing network over object nodes + effector node + environment node. Edges are fully connected but **gated and typed by sampled relation beliefs ρ_ij**, as in NRI where the latent edge type selects the edge function (borrowed).
- Node input: [s_i, sampled φ_i, e_i, visibility]. Edge input: [relative pose, distance, contact features, sampled ρ_ij]. Global input: [sampled ψ, action/effector token].
- Depth: 4–6 message-passing/attention layers, width 192–256 (EST 3–8 M parameters).
- **Outputs (heads):**
  - per-object Δstate trajectory over the primitive's window (10 Hz, H ≈ 10–30) + final settled state (Gaussian);
  - effector force/torque trace summary (Gaussian);
  - **relational events per edge:** contact start/end, support relation after the action, "moved-together" indicator (Bernoulli);
  - visibility/occlusion of each object at the end (Bernoulli).
- Rollouts: autoregressive. Teacher forcing with scheduled sampling during training.

### 2.2 Belief inference (ours, built on borrowed neural-process and Bayesian-aggregation methods)
- **Evidence tokens.** Each executed interaction yields, per object and per edge, an evidence token: (action relative to it, observed state change, observed relational events, sensor summary, neighbours' states).
- **Object properties φ_i:** an evidence encoder maps each token to a Gaussian factor. Factors are combined with the prior by **precision-weighted product (Bayesian context aggregation, Volpp et al. ICLR 2021 ○)**. Properties: order-invariant, uncertainty shrinks with informative evidence, uninformative evidence (e.g. a slow push for mass) learns large variance.
- **Relations ρ_ij:** categorical beliefs updated by summing evidence logits (a Dirichlet-style count update). Relation parameters are Gaussian as above. Candidate edges are restricted to pairs that are in contact or within a radius, plus any pair showing correlated motion. This keeps cost O(N·k) rather than O(N²) for larger N.
- **Environment ψ:** aggregated over *all* objects' evidence (the hierarchical part). This is what separates "everything is slippery here" (environment) from "this object is slippery" (object). The ambiguity between them can only be resolved with several objects or with a known reference object (`18_…` §4).
- **Explaining away:** because evidence is attributed jointly (e.g. "the block didn't move" could be heavy, high-friction, pinned, or attached to a heavy neighbour), the evidence encoder outputs **joint** factors over (φ_i, ρ_ij for neighbours) for interactions that involve several objects. These are approximated as Gaussian × categorical with a learned mixture over explanations (K_expl = 4 components). This is how the model represents *competing physical explanations* (owner review point 3). **Hardest part of the design (R-22).**

### 2.3 Perception interface
Perception (`05_…`) provides s_i, e_i, visibility and masks. Spatial/contact edge features are computed from perceived states and shapes (geometry), not from the simulator.

### 2.4 Memory interface
Object memory stores (e_i → φ_i belief) and relation memory stores ((e_i, e_j) → ρ_ij belief). **Rev. 3:** retrieval is probabilistic. A belief over identity hypotheses (stored entry / new / changed), updated by appearance, context **and physical evidence**, enters as extra mixture components of the property prior (`07_…` §2.1). Environment memory stores (world-context descriptor → ψ). Retrieval provides priors, and fusion uses the same aggregation rule (`07_…`).

## 3. Uncertainty (four sources, kept separate)

| Source | Meaning | Mechanism | Used for |
|---|---|---|---|
| Property / relation / environment belief | "I don't know what this object is like or how these objects are connected" | Covariances of φ, ψ; categorical entropy of ρ | **EIG experimentation**, belief views |
| Model (epistemic) | "My dynamics model hasn't learned situations like this" | Ensemble of M dynamics heads (M=5, shared trunk; full-ensemble ablation) | OOD flags, curiosity baselines, risk-aware planning |
| Perception | "I'm not sure where the object is" | Pose variance heads in perception | Propagated into dynamics inputs |
| Aleatoric | Chaotic contact, sensor noise | Output variances | Calibrated intervals |

## 4. Multiple futures
Sample (ψ, {φ_i}, {ρ_ij}) from the belief, pick an ensemble head, roll out. Each future is tied to a **physical hypothesis** ("if 1 and 2 are attached → both slide; if not → only 1 slides"). Futures collapse as experiments resolve the hypotheses. The visual demo shows this directly (`11_…`).

## 5. Counterfactual and relational queries (H11)
Because the world state is structured, the model supports **imagined interventions** that the simulator can verify exactly:
- *remove* object j → predict others' motion ("does B fall if A is removed?");
- *change* a property ("if this were twice as heavy, would the strike still reach the target?");
- *cut* a relation ("if they weren't attached…").
The Lab computes counterfactual ground truth by re-simulating the same state with the intervention applied (`04_…` §5). This gives a rigorous test that the internal model captures how objects affect one another, not just their properties.

## 6. Training objective
For an episode (one world, several objects, a sequence of interactions), split interactions into context and target:

  L = E_{q(W | ctx ∪ tgt)} [ −log p(τ_tgt, events_tgt | s, a, W) ] + β · KL( q(W | ctx ∪ tgt) ‖ q(W | ctx) ) + λ_f L_force + λ_c L_counterfactual(optional)

- Neural-process ELBO (borrowed), applied hierarchically (ours). Context size per world sampled from {0,1,2,3,5,8,12}.
- **Counterfactual auxiliary loss (optional, ablated):** train on simulator-generated counterfactual pairs. This is cheap with the Lab and may strengthen relational structure. Default **off** for the main model, so that H11 tests emergent counterfactual ability. A variant with it **on** is reported separately.
- **Label-free option (adopted from PhysiCalWorld ✔F):** context and target drawn from *different episodes of the same world configuration*, which removes leakage and needs no labels.
- β annealing, free-bits per latent group (avoid posterior collapse), AdamW, cosine decay, gradient clipping. Normalisation stats from the training split only.

## 7. Readable beliefs (D-104)
- Main model (R1): beliefs learned only from prediction. Linear/MLP **probes** decode physical quantities (mass in kg, μ, restitution, CoM offset; relation type) for evaluation and for the card view, labelled "decoded estimate".
- Ablation (R2): auxiliary supervision of φ/ρ with simulator labels (an "Estimated Physics"-style comparison, as in PhysiCalWorld).
- PSR-style readout (○ Littman et al. 2002): describe an object by its predicted outcomes on standard tests ("predicted slide distance under a standard strike").

## 8. Size and compute (EST; profiled in P2)

| Part | Params |
|---|---|
| Relational dynamics trunk | 3–8 M |
| Belief encoders (object/relation/environment) | 0.5–1 M |
| Ensemble heads (5) | ~1 M |
| Perception L1 / L2 | 2–6 M / 5–15 M |
| **Total** | **~7–30 M** (anchor: LeWM ~15 M, trainable on one GPU in hours ✔) |

## 9. Baselines and ablations defined by this design

| ID | Description | Tests |
|---|---|---|
| BL-CTXFREE | Same dynamics, no beliefs (current state + short history only) | value of beliefs |
| BL-PREFIX | Raw interaction frames/tokens prepended as context (PhysiCalWorld "Context Prefix") | compressed beliefs vs raw context |
| BL-LONGHIST | Long history window (PhysiCalWorld "Long History") | beliefs vs memory length |
| BL-SCENE | Single deterministic scene descriptor (PhysiCalWorld-style) | **H1** |
| BL-SCENE-U | Scene descriptor with Gaussian uncertainty | isolates "object-level" from "uncertainty" |
| BL-NRI | Relational dynamics with NRI-style latent edges but no property beliefs | value of properties given relations |
| BL-MONO | Monolithic latent (RSSM/JEPA-style) | value of structure |
| BL-GNN-ENS | CEE-US-style GNN ensemble (no beliefs) | curiosity baseline |
| BL-EST | Beliefs supervised with true θ (R2) | value of labels |
| ORACLE-θ | True properties/relations given | upper bound |
| REF-SYSID | Simulator-in-the-loop fitting (MuJoCo 4.1 ships a `sysid` extra ✔ per PyPI metadata; suitability to check in P0) | identification reference |
| AB-AGG, AB-EXPL, AB-ENV, AB-REL, AB-CF | mean-pool aggregation; no explaining-away mixture; no environment level; no relation level; counterfactual loss on | component necessity |

## 10. Borrowed vs ours

| Borrowed (implemented by us, cited) | Ours (under test) |
|---|---|
| Message passing / attention over objects (Interaction Networks, CEE-US, SlotFormer) | Hierarchical environment–object–relation **belief state** with explicit uncertainty inside the world model |
| Latent edge types (NRI) | Physical relation types (attached/pinned/hinged) inferred jointly with properties, with explaining-away |
| Neural-process ELBO; Bayesian context aggregation | Persistence across encounters (memory) using the same aggregation |
| Deep ensembles | Separation of belief vs model uncertainty and its use in experimentation |
| PhysiCalWorld grouped context training; baseline ladder | Extension of the ladder to object/relation level |
| CEM/MPPI | Planning over belief samples (risk-aware) |
