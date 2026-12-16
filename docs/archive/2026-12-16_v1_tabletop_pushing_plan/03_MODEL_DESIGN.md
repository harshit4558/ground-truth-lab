# 03 — Model Design

**Status:** PROPOSED. The architecture is deliberately small and justified against simpler baselines. Nothing here is final until experiments E2–E5 (`05_…`) say so.

---

## 1. Problem formulation

For one object with hidden parameters θ (unknown to the model), let the context be the set of k previous interactions

  C_k = {(s_i, a_i, o_i[, f_i])}_{i=1..k}

where s = object state before the push, a = push action, o = outcome (Δpose in the object frame), and f = optional force summary.

The model predicts a distribution over the outcome of a new query push:

  p_φ(o_q | s_q, a_q, C_k)

This is the meta-learning / neural-process formulation (Garnelo et al. 2018; Kim et al. 2019). It matches the Omnipush benchmark protocol (arXiv 1910.00618) and the general form in `context/02_Technical_Research_Blueprint.md` §4. With k = 0, it reduces to a prior model that has not seen this object.

### Inputs (v0.1)

| Field | Content | Dim |
|---|---|---|
| s | shape descriptor (shape ID and dimensions). Absolute pose is not needed because all quantities are expressed in the object frame at push start | ~4–8 |
| a | contact point on perimeter (side index or arc-length, normalised), push direction relative to surface normal, push distance, speed; mode flag (slow / strike / constant-force) | ~5–7 |
| o | Δx, Δy, Δθ in object frame at push start (after object settles) | 3 |
| f (optional) | pusher force summary: mean/peak normal and tangential force, impulse | ~4 |

Shape is **observable** (a camera can see it). Mass, CoM, friction and pusher friction are **hidden**.

### Output
A K-component mixture of Gaussians over o ∈ ℝ³ (diagonal or full 3×3 covariance; D-012). K = 3 is PROPOSED.

## 2. Proposed architecture

```mermaid
flowchart LR
    subgraph Context["Context set (k pushes)"]
        c1["(a1,o1,f1)"]
        c2["(a2,o2,f2)"]
        ck["(ak,ok,fk)"]
    end
    c1 & c2 & ck --> E[Per-element MLP encoder]
    E --> SA[Self-attention over set<br/>2 layers, no positional enc.]
    SA --> P[Attention pooling with learned query]
    P --> B["Belief b (d=64)"]
    Q["Query (s_q, a_q)"] --> QE[Query MLP]
    QE --> X[Cross-attention to context tokens]
    SA --> X
    B --> H
    X --> H[Dynamics MLP]
    H --> MDN["Mixture head:<br/>π_j, μ_j, Σ_j  (j=1..K)"]
```

- **Permutation invariance:** no positional encoding, so the order of pushes doesn't matter. JaCA notes this property too.
- **Belief vector b:** a global summary (the "internal physics" of idea 2/3). Cross-attention lets the query attend to the *most relevant* past pushes (ANP-style).
- **Empty context (k=0):** a learned "null" token, so the model degrades gracefully to a prior.
- **Size:** width 128, 2 self-attention layers, 1 cross-attention layer, dynamics MLP 2×256. That is about 0.5–1 M parameters per member. **ESTIMATE**, to be confirmed in the M4 profile.
- **Ensemble:** M = 5 members (PROPOSED; D-011), giving about 2.5–5 M parameters total. Bootstrapped minibatches with different seeds.

### Why this design (vs alternatives)

| Alternative | Pros | Cons | Verdict |
|---|---|---|---|
| **No-context MLP** (s,a → o) | Simplest | Cannot adapt to hidden θ | **Baseline B2** |
| **Per-object Gaussian Process** (Bauza & Rodriguez 2017, arXiv 1704.03033) | Strong small-data uncertainty | Needs many pushes per object; no cross-object transfer | **Baseline B4** |
| **Attentive Neural Process** (Kim et al. 2019) | Omnipush's published baseline; same formulation | Single Gaussian output | **Baseline B5.** Our model is ANP + mixture + ensemble + force channel |
| **History encoder → latent (RMA, Kumar et al. 2021)** | Simple, works for adaptation in locomotion | Order-dependent if recurrent | Our set encoder is the order-invariant version |
| **Gradient fine-tuning per object (TTT / MAML)** | Expressive | Slow, fragile with k ≤ 5, no closed-form uncertainty | Optional baseline B6 |
| **JaCA Jacobian adaptation** (arXiv 2612.16033) | Recent, no context encoder, closed-form Gaussian posterior over condition | Code not released; built for visual latent WM | **Stretch baseline B7** — reimplement on our state model |
| **Simulator-in-the-loop system ID** (fit θ by optimisation through the simulator) | Physically exact in sim | Requires the simulator at test time; unfair "oracle-ish" | **Reference R2** (upper-bound style) |
| Pixel world model (Dreamer, diffusion) | Closest to "world model" in public perception | Compute far beyond an 8 GB M1; crowded | Out of scope v0.1 |

## 3. Uncertainty design

We separate two kinds of uncertainty, because only one should drive curiosity:

| Type | Meaning | Source in model | Used for |
|---|---|---|---|
| **Aleatoric** | Irreducible noise, or genuine multiple outcomes given θ | Mixture spread within one member | Honest predictive intervals |
| **Epistemic** | "I don't know θ / the dynamics here" | Disagreement **between** ensemble members, plus the multimodality that shrinks as k grows | **Experiment selection** |

- Total predictive = uniform mixture of the M members' mixtures.
- Epistemic score per candidate push (PROPOSED primary): variance of member means, and a BALD-style mutual-information estimate I ≈ H[mean predictive] − mean H[member predictive]. Entropies of Gaussian mixtures are estimated with Monte Carlo (e.g. 64 samples) (Houlsby et al. 2011, arXiv 1112.5745; Lakshminarayanan et al. 2017, arXiv 1612.01474).
- **Trap to avoid:** selecting by *total* variance chases noisy, unlearnable pushes (aleatoric). Total-variance selection is therefore included as a baseline acquisition, not the default.
- **Calibration:** evaluated (not assumed) via interval coverage and PIT histograms (Kuleshov et al. 2018, arXiv 1807.00263). Optional post-hoc temperature/variance scaling is fitted on the **validation** split only.

## 4. "Multiple futures": what multimodality actually means here

In simulation with known θ, a push is close to deterministic. Multiple futures arise mainly because **θ is unknown**. For example, with k = 0 the CoM could be left or right of centre, so the object might rotate clockwise *or* anticlockwise. The predictive distribution should be **bimodal** at small k and **collapse** as context grows. This makes idea 4 testable (H6) and links it to idea 3. Added sim noise (§ `04_…`) and real-data noise contribute genuine aleatoric spread.

## 5. Losses and training objective

- Main: negative log-likelihood of the observed outcome under the predicted mixture, averaged over queries. Context size k is sampled per episode from {0,1,2,3,5,8} (curriculum: PROPOSED).
- Episode construction: an episode = one object with fixed θ. For each training sample, pushes are randomly split into context and query sets.
- Mixture stability: log-sum-exp likelihood, variance floor (σ_min, e.g. 0.5 mm / 0.2°), gradient clipping, entropy regulariser on π only if mode collapse is observed.
- Normalisation: per-dimension standardisation using **training-split statistics only** (as required by `context/04_…` §8).
- Optional auxiliary loss (D-010, OPEN): predict θ from b in sim. This can speed learning but is unavailable on real data, and it may bias b toward sim-specific parameters. Default: **off**. Probes are trained post-hoc for analysis only.

## 6. Optimisation (starting values; tuned on validation only)

| Hyper-parameter | Start |
|---|---|
| Optimiser | AdamW, lr 3e-4, weight decay 1e-4, cosine decay, 1k warm-up steps |
| Batch | 64 episodes × (k context + 8 queries) |
| Steps | ~50k–100k per member (ESTIMATE; early stopping on val NLL) |
| Precision | float32 on MPS (bf16 support on MPS is not relied upon) |
| Seeds | 3 seeds per configuration for reported results |

## 7. Experiment selector (the "curiosity" component)

Given the current context C_k, sample N candidate pushes (N = 64–256) within limits.

  a* = argmax_{a ∈ A_safe} Score(a | C_k) / Cost(a)^λ

with λ ∈ {0, 1} (λ = 0 ignores cost). This is the conceptual objective from `context/02…` §7, made concrete.

| Selector | Score |
|---|---|
| S0 Random | uniform over candidates |
| S1 Fixed | pre-defined diverse sequence (e.g. spread over sides/angles) |
| S2 Total variance | trace of total predictive covariance |
| S3 Epistemic disagreement | variance of member means |
| S4 Mutual information (BALD) | MC estimate (above) |
| S5 Mode-aware | S4 restricted to modes (slow / force / strike) to test "choosing *which kind* of experiment" |
| Oracle (reference) | uses true θ to pick the push that most reduces query error (sim only; upper bound) |

Greedy one-step selection is used in v0.1. Non-myopic planning over sequences of experiments is deferred.

## 8. Object memory (stretch, idea "persistent internal world")

After an episode, store (object key → context set or b). On re-encounter, prepend the stored context (capped at k_mem) to the new context. Test: pushes-to-threshold with vs without memory, and the failure mode when the stored object's θ has *changed* (e.g. a weight was added). A model that trusts stale memory should show rising surprise (NLL), which is a measurable "something changed" detector.

## 9. v0.2: from states to images (not built in v0.1)

- Render 64×64 top-down RGB (and depth) from MuJoCo.
- Encoder options: (a) small CNN trained jointly; (b) frozen pretrained encoder (e.g. a DINO-family ViT) with a trained head; (c) object-centric slots (Slot Attention, Locatello et al. 2020, arXiv 2006.15055; C-SWM, Kipf et al. 2019, arXiv 1911.12247).
- Recommended order: first predict object state from images (perception head), then reuse the v0.1 dynamics model. This avoids mixing perception errors with physics-inference errors.
- Constraint: disk space (see `08_…`).

## 10. Model card fields to fill at release
Architecture, parameter count, training data version/hash, splits, metrics with variation across seeds, calibration, known failure modes, out-of-scope uses (safety-critical robot control, real-world autonomous experimentation, claims of general physical understanding). Template: `context/05_Research_and_Publication_Plan.md` §5.
