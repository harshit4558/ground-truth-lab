# 02 — System Architecture

**Status:** PROPOSED unless marked otherwise. Component boundaries are designed so that individual parts (model, selector, data source) can be swapped without touching the others.

---

## 1. Overview

The system has two operating modes:

- **Offline mode:** generate or load data → train the world model → evaluate on fixed splits.
- **Online (closed-loop) mode:** the world model and experiment selector drive the simulator one push at a time. This is the "curiosity loop." It can run only in simulation, or in *pool-based* form on recorded real data (choosing among pushes that were already recorded).

```mermaid
flowchart LR
    subgraph Sources
        SIM[MuJoCo push simulator<br/>randomised hidden physics]
        REAL[Real-data adapters<br/>MIT Push / Omnipush]
    end
    subgraph DataEngine[Data engine]
        GEN[Episode generator]
        SCHEMA[Unified episode schema<br/>Parquet + manifest]
        SPLIT[Split builder<br/>by object / param range / surface]
        QA[Data QA checks]
    end
    subgraph Model[World model]
        CTX[Context encoder<br/>set of past pushes → belief]
        DYN[Dynamics head<br/>belief + state + action → mixture over outcomes]
        ENS[Ensemble of M members]
    end
    SEL[Experiment selector<br/>acquisition functions]
    MEM[(Object memory<br/>stretch)]
    EVAL[Evaluation harness<br/>metrics, calibration, AL curves]
    DEMO[HF Space demo]

    SIM --> GEN --> SCHEMA
    REAL --> SCHEMA
    SCHEMA --> QA --> SPLIT --> Model
    Model --> EVAL
    Model <--> SEL
    SEL -- chosen push --> SIM
    SIM -- outcome --> Model
    Model <--> MEM
    Model --> DEMO
```

## 2. The closed loop (online mode)

```mermaid
sequenceDiagram
    participant S as Simulator (hidden θ)
    participant W as World model
    participant A as Selector
    Note over S: new object, θ ~ prior (unknown to W)
    loop k = 0..K-1
        A->>W: score N candidate pushes (imagine outcomes)
        W-->>A: predictive distributions + uncertainty
        A->>S: execute best push a_k (within safety/cost limits)
        S-->>W: observed outcome o_k (+ force if enabled)
        W->>W: add (a_k, o_k) to context → updated belief
    end
    Note over W: evaluate on held-out query pushes for this object
```

Mapping to the original Ground Truth loop (`context/01…` §3): Observe = state/outcome; Estimate = context encoder belief; Predict = dynamics head; Select = selector; Interact = simulator step; Measure = outcome/force; Update = belief update by re-encoding the context (no gradient steps); Reuse = object memory (stretch).

## 3. Components

### 3.1 Simulator (`gt.sim`)
- **Responsibility:** a tabletop scene with one object and a kinematic pusher. It samples hidden parameters θ, executes a parameterised push, and returns the outcome plus optional force trace.
- **Engine:** MuJoCo (PROPOSED, D-004). Alternatives are in the decision log.
- **Interface (sketch):**
  ```python
  class PushSim(Protocol):
      def reset(self, obj: ObjectSpec, theta: HiddenParams, seed: int) -> State: ...
      def push(self, action: PushAction) -> PushOutcome: ...   # pose after settle, force trace, flags
      def render(self, size: int = 64) -> np.ndarray: ...       # v0.2 only
  ```
- **Safety/cost model:** every action has a cost (distance × force) and must satisfy limits (max force, workspace bounds). This mirrors the "safe experiment" constraint of the original vision. In sim it is a cost term, not a physical safety system.

### 3.2 Data engine (`gt.data`)
- Episode generator (multiprocess), unified schema, manifests with content hashes, split builder, and QA checks. See `04_DATA_STRATEGY.md`.
- The **unified schema** is the integration point. Sim and real adapters both emit it, so the model never knows the source except through an explicit `source` field.

### 3.3 Real-data adapters (`gt.data.real`)
- `mit_push`: convert JSON/H5 pushes to the schema. Frame conversion is to the object frame, and units become metres and radians.
- `omnipush`: same, if the data becomes available (see R-05).
- Adapters never redistribute raw data. They read from a user-local path.

### 3.4 World model (`gt.models`)
- **Context encoder:** a permutation-invariant set encoder over the past (action, outcome[, force]) tuples of the current object. It outputs a belief vector *b* (and optionally a belief variance).
- **Dynamics head:** (state, action, *b*) → mixture-of-Gaussians over outcome Δpose (object frame).
- **Ensemble:** M independently initialised members, which gives epistemic uncertainty.
- **Probes (analysis only):** linear or MLP heads that predict θ from *b*. These test whether hidden physics is encoded. They are *not* used for prediction in the main model unless D-010 decides otherwise.
- Details: `03_MODEL_DESIGN.md`.

### 3.5 Experiment selector (`gt.active`)
- Generates N candidate pushes (random within limits, or a grid), scores each with an acquisition function, and returns the argmax subject to cost.
- Acquisition functions: random, fixed-sequence, total predictive variance, ensemble disagreement (epistemic), mutual-information approximation (BALD-style), and cost-normalised variants.
- Pure function of (model, context, candidates), so it is easy to test.

### 3.6 Evaluation harness (`gt.eval`)
- Static evaluation over splits, k-shot curves, calibration, active-learning curves, sim-to-real tables, failure-case dumps. See `06_EVALUATION_BENCHMARKING.md`.

### 3.7 Object memory (`gt.memory`), stretch goal
- Key: object identifier (or appearance/shape descriptor in v0.2). Value: the final belief *b* and its context set.
- Use: warm-start the context when an object is met again. Test: pushes needed with and without memory.

### 3.8 Demo (`app/`)
- A Hugging Face Space (Gradio, PROPOSED). The user picks a hidden-physics object, chooses pushes or presses "curious mode", and watches predicted outcome distributions and belief uncertainty update.
- Must run on the free CPU tier. That means the inference model is small, and the demo shows recorded or lightweight sim rollouts (see `08_…`).

## 4. Data flow and artefacts

| Stage | Input | Output artefact | Stored where |
|---|---|---|---|
| Generate | config, seed | `data/sim/<version>/episodes-*.parquet`, `manifest.json` | local; published to HF Datasets |
| Adapt real | raw files (user path) | `data/real/<name>/episodes-*.parquet` | local only (licence-dependent) |
| Split | manifest | `splits/<version>.json` (object IDs per split) | git |
| Train | config + split | checkpoint, metrics log, resolved config | local; selected weights published to HF Hub |
| Evaluate | checkpoint + split | `reports/results/<run>.json`, figures | git (small JSON/figures) |

## 5. Cross-cutting concerns

- **Reproducibility:** every run records git commit, resolved config, seeds, package versions, data manifest hash.
- **Determinism:** sim generation is seeded per episode (`episode_seed = hash(global_seed, episode_index)`), so any episode can be regenerated alone.
- **Units and frames:** SI units internally (m, rad, N, kg, s). Outcomes are expressed in the **object frame at push start**, which matches the Omnipush benchmark convention.
- **Separation of concerns:** the model never sees θ except in explicitly marked auxiliary or oracle experiments.

## 6. v0.2 architectural extensions (not built in v0.1)

| Extension | Change |
|---|---|
| Images | Rendered 64×64 RGB(-D) → small CNN/ViT encoder → object-centric state; replaces ground-truth state input |
| Multi-object | Graph network dynamics over object nodes (Interaction Networks style) |
| JaCA-style adaptation | Alternative belief update via Jacobian of a condition-conditioned predictor |
| Real closed loop | Only with a physical robot and a separate deterministic safety controller (`context/02…` §11); not planned |

## 7. Open architectural questions
- Q-05: is force sensing part of the default observation (affects sim, model and real-data compatibility)?
- Q-06: action modes in v0.1 — slow pushes only, or also strikes / constant-force pushes (see identifiability, `01_…` §7)?
- Q-07: is object memory in v0.1 scope?
