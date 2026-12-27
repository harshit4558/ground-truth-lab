# 02 — System Architecture

> **Updated 2026-12-27 (D-164 to D-168):** the main goal is now to beat ContextWorld; see [`20_CONTEXTWORLD_PLAN.md`](20_CONTEXTWORLD_PLAN.md), which wins wherever the two disagree. This describes the later, wider system. The ContextWorld model needs only pictures, actions, a history belief and a predictor.

**Revision 2 (2026-12-16):** the internal world state is a **hierarchical latent scene graph** (environment, objects, relations; `03_…` §1), not a set of per-object cards. World model and belief rows updated below.
**Status:** PROP unless labelled. The architecture is modular so that each capability can be evaluated alone (ablations) and swapped (baselines).

---

## 1. The big picture

```mermaid
flowchart TB
    subgraph LAB["Ground Truth Lab (3-D physics environment)"]
        ENV[MuJoCo scene<br/>objects with hidden properties<br/>hidden relations · world rules]
        EFF[Experimenter effector<br/>primitive actions]
        SENS[Sensors<br/>RGB-D camera(s) · effector force/torque · proprioception]
    end

    subgraph AGENT["Ground Truth Agent"]
        PER[Perception<br/>pixels → object slots]
        WM[World Model core<br/>object tokens · interaction dynamics]
        BEL[Belief module<br/>per-object & per-relation property beliefs]
        MEM[(Object memory<br/>identity → belief)]
        EXP[Experimenter<br/>information-gain action selection]
        PLAN[Planner<br/>MPC for tasks]
        CONS[Consolidation<br/>online fine-tuning + replay]
    end

    subgraph OUT["Outputs"]
        VIS[Visualisation & recording<br/>videos · Rerun · browser demo]
        EVAL[Evaluation harness<br/>ground truth comparison]
    end

    SENS --> PER --> WM
    WM <--> BEL
    BEL <--> MEM
    BEL --> EXP
    WM --> EXP
    WM --> PLAN
    BEL --> PLAN
    EXP -->|experiment| EFF
    PLAN -->|task action| EFF
    EFF --> ENV --> SENS
    WM -. surprise .-> CONS --> WM
    AGENT --> VIS
    ENV -. hidden truth .-> EVAL
    AGENT --> EVAL
```

## 2. The agent's loop (one step)

```mermaid
sequenceDiagram
    participant L as Lab (hidden truth)
    participant P as Perception
    participant B as Beliefs + Memory
    participant W as World model
    participant X as Experimenter
    L->>P: RGB-D frame(s), force, proprio
    P->>W: object slots (state + identity embedding)
    W->>B: identify objects; retrieve memory priors
    X->>W: imagine K candidate experiments × N property hypotheses
    W-->>X: predicted outcome distributions
    X->>X: score = expected information gain / cost (safe set only)
    X->>L: execute best experiment
    L->>P: observation of outcome
    P->>W: observed outcome
    W->>B: belief update (fast, in-context); surprise check
    B->>B: write memory; flag change if surprise high
    Note over W: periodic slow consolidation on replay (weights)
```

Mapping to the original Ground Truth loop (`context/01…` §3): Observe → Perception. Estimate → Belief. Predict → World model. Select → Experimenter. Interact → Lab. Measure → Perception/sensors. Update → belief update + consolidation. Reuse → Memory + Planner.

## 3. Components and responsibilities

| Component | Responsibility | Built by us? | Doc |
|---|---|---|---|
| **Lab environment** | Procedurally generated tabletop worlds; hidden properties and relations; primitive actions; ground-truth logging; deterministic re-rendering | Yes (on MuJoCo) | `04_…` |
| **Perception** | RGB-D → K object slots: pose/velocity estimates + appearance identity embedding (+ masks) | Yes (own encoder; optional frozen pretrained features as an ablation) | `05_…` |
| **World model core** | Relational, action-conditioned dynamics over the scene graph (object nodes, typed relation edges, environment node, effector); predicts object states, sensor readings and **relational events** (contact, support, co-motion); supports **counterfactual queries** | Yes | `03_…` |
| **Belief module** | Amortised inference of the belief over the latent scene graph: environment ψ (Gaussian), object properties φ_i (Gaussian), relations ρ_ij (categorical + parameters), with an explaining-away mixture over competing explanations | Yes | `03_…`, `18_…` |
| **Memory** | Persistent stores for objects (identity → φ belief), relations (identity pair → ρ belief) and environments (context → ψ); retrieval, fusion, change detection | Yes | `07_…` |
| **Experimenter** | Candidate generation over primitive library; expected information gain; cost and safety filtering | Yes | `06_…` |
| **Planner** | CEM/MPPI over the world model for downstream tasks | Yes (standard algorithm, our implementation) | `06_…` |
| **Consolidation** | Replay buffer; surprise-weighted online fine-tuning; forgetting measurement | Yes | `07_…` |
| **Evaluation harness** | Metrics against hidden ground truth; protocols for all hypotheses | Yes | `10_…` |
| **Visualisation** | Recording (Rerun), offline video compositing, browser demo | Yes (on Rerun / MuJoCo WASM / ONNX Runtime Web) | `11_…` |

## 4. Interfaces (sketch)

```python
# Lab
class Lab(Protocol):
    def reset(self, world: WorldSpec, seed: int) -> Obs: ...
    def act(self, action: Primitive) -> tuple[Obs, ActionLog]: ...      # executes one primitive to completion
    def truth(self) -> GroundTruth: ...                                  # evaluation only; never passed to the agent
    def render_state(self, state: SimState, cam: str, size: int) -> RGBD: ...

# Agent-side
class Perception(Protocol):
    def encode(self, obs: Obs) -> Slots: ...                             # states, identity embeddings, masks

class WorldModel(Protocol):
    def predict(self, slots: Slots, beliefs: Beliefs, action: Primitive,
                n_hypotheses: int) -> OutcomeDist: ...
    def update_beliefs(self, beliefs: Beliefs, evidence: Evidence) -> Beliefs: ...

class Experimenter(Protocol):
    def select(self, wm: WorldModel, slots: Slots, beliefs: Beliefs, budget: Cost) -> Primitive: ...
```

**Hard rule:** `Lab.truth()` is only reachable from `gt.eval` and the visualiser's "reveal truth" overlay. A unit test asserts that no agent module imports it.

## 5. Operating modes

| Mode | Description | Used for |
|---|---|---|
| Offline pre-training | Random/scripted interaction data → train perception, dynamics, belief module | Phases 2–5 |
| Closed-loop experimentation | Agent chooses experiments in the lab | H4, H5, demos |
| Task mode | Planner solves property-dependent tasks, optionally after an experimentation budget | H7 |
| Continual mode | Sequence of worlds with shifting rules; consolidation on | H10 |
| Oracle modes | (a) ground-truth state instead of perception; (b) ground-truth properties instead of beliefs | Upper bounds; debugging; H8 |

## 6. Representation ladder (de-risking strategy)

The same world-model core runs on three input levels. This lets the science proceed before pixel perception is solved, without dropping pixels from the final system.

| Level | Input to world model | Purpose |
|---|---|---|
| L0 State | Ground-truth object poses/velocities + shapes (with noise) | Develop and validate dynamics, beliefs, experimentation, memory quickly |
| L1 Mask-guided pixels | RGB-D + instance masks (sim-provided in training; predicted at test, see `05_…`) → per-object encoder | Realistic perception with a reliable object decomposition |
| L2 Unsupervised slots | RGB-D → SAVi-style slots, no masks | The strongest "learned from pixels" claim |

The final reported system is L1 or L2 (owner decision D-108 after the Phase 5 results). L0 results are always reported, labelled as oracle-perception results.

## 7. Cross-cutting concerns
- **Determinism and replay:** the lab logs the full simulator state per step, so any frame from any episode can be re-rendered exactly (storage strategy, `08_…`).
- **Units/frames:** SI units; world frame for the lab; object-relative frames inside the model where useful.
- **Configuration:** every world, model and experiment is defined by versioned config. Runs record commit, config hash, seeds and data manifest.
- **Honest visualisation:** visual overlays read only from recorded agent outputs and logged truth. No hand-authored animation (`11_…`).
