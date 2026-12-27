# 07 — Memory & Knowledge Transfer

> **Updated 2026-12-27 (D-164 to D-168):** the main goal is now to beat ContextWorld; see [`20_CONTEXTWORLD_PLAN.md`](20_CONTEXTWORLD_PLAN.md), which wins wherever the two disagree. Long-term object memory is postponed. The first model only uses the short history it is shown.

**Revision 3 (2026-12-16):** identity treated as a probabilistic belief with physical evidence (§2); changed-vs-different case A11; new protocol P-MEM-5.
**Status:** PROP. Memory (contribution K4, `01_…` §4) is a candidate contribution and the least supported by prior work, so its claims are kept narrow and measurable.

---

## 1. Three kinds of memory (and three timescales of "improving when wrong")

| Kind | What is remembered | Timescale | Mechanism |
|---|---|---|---|
| **Working memory** | Evidence from the current encounter | seconds–minutes | Belief update (in-context, no weight change) |
| **Object memory** (episodic) | Per-object beliefs from past encounters | across episodes/worlds | Key–value store: identity embedding → (μ, Σ, evidence count, timestamp, world id) |
| **Semantic memory** | General regularities (how pushes work; appearance→property priors) | long-term | Network weights, updated by **consolidation** |

**Rev. 2 note:** memory has three keyed stores that share the same retrieval/fusion/change-detection machinery: **object** (identity → φ), **relation** (identity pair → ρ, e.g. "these two were attached last time"), and **environment** (world-context descriptor → ψ, e.g. "this table is slippery"). The design below is described for objects.

## 2. Object memory design (ours; revised in rev. 3: identity is a belief, not a lookup)

**Why it was revised (rev. 3, 2026-12-16):** rev. 2 retrieved memories by thresholded nearest-neighbour similarity of an appearance embedding. It did fall back to a mixture when several candidates passed the threshold. But it had three gaps:
- (i) with truly identical-looking objects, appearance carries **no** identity information, so any threshold makes an unjustified hard guess;
- (ii) identity was not updated by **physical evidence**;
- (iii) "the remembered object changed" and "this is a different, identical-looking object" both appear as surprise and were not separated.

A wrong hard match loads another object's properties with false confidence, which is the worst failure for a calibrated-belief system.

### 2.1 Identity hypotheses (probabilistic data association; borrowed concept from multi-target tracking ○, applied to physical-property memory)
For each perceived object o, the agent keeps a distribution over identity hypotheses

  h ∈ { m_1, …, m_K (stored memory entries), NEW, CHANGED(m_k) }

with

  P(h | data) ∝ P(h) · L_app(h) · L_ctx(h) · L_phys(h)

| Factor | Meaning | Source |
|---|---|---|
| P(h) | Prior: base rate of re-encounters, of new objects, and of changes (per world type; learned or set) | protocol statistics |
| L_app | Appearance likelihood: identity-embedding similarity under a **calibrated** likelihood model (fit on validation pairs of same/different objects), not a threshold | perception |
| L_ctx | Context likelihood: spatio-temporal continuity (tracked within an encounter means identity is near-certain), location/world plausibility | tracker, world metadata |
| L_phys | **Physical likelihood:** predictive likelihood of observed interaction outcomes under memory entry m_k's stored belief vs under the appearance prior (NEW) vs under a broadened "changed" prior | world model |

- **Within an encounter**, continuous tracking makes identity effectively known (L_ctx dominates). Identity uncertainty matters **across encounters**.
- **The prior for the object's properties** is the identity-weighted mixture of the hypotheses' beliefs. It enters the belief module as extra mixture components, the same machinery as explaining-away (`03_…` §2.2). Hypotheses below a small posterior mass are pruned (top-H, H≈4).
- **Physical evidence updates identity:** "it behaves like memory 3, not memory 5" shifts P(h). Experiments can therefore be chosen to **resolve identity** when that matters (the identity variable is a valid EIG target, `06_…` §2).
- **Changed vs different (ambiguity case A11, `18_…` §4):**
  - CHANGED(m_k) means appearance and context fit m_k, but physics fits neither m_k nor any other stored entry.
  - "Different look-alike" means physics fits another stored entry m_j, or the NEW prior.
  - With no other candidates and weak evidence, the two can be **genuinely indistinguishable**, and the belief must say so.
- **Write-back:** memory is updated only when the identity posterior is confident (P(h) > 0.9, PROP). Otherwise the evidence is kept as a pending, unattributed record, so a wrong identity guess can't overwrite a correct memory. Fusion uses the same Bayesian aggregation with **forgetting inflation** Σ ← Σ + λ·age.

```mermaid
flowchart LR
    O[Perceived object<br/>appearance e, context] --> H[Identity hypotheses<br/>m_1..m_K, NEW, CHANGED]
    H --> PR[Property prior =<br/>identity-weighted mixture]
    PR --> U[Belief update<br/>with interaction evidence]
    U -->|physical likelihood per hypothesis| H
    U --> D{Identity posterior<br/>confident?}
    D -- yes --> W[Write back / revise entry]
    D -- no --> Q[Keep pending;<br/>optionally run an identity-resolving experiment]
```

### 2.2 Ground truth and scoring
The simulator knows true identity, so each re-encounter is labelled:
- **Distinguishable by appearance:** different looks.
- **Distinguishable only physically:** look-alikes with different properties.
- **Indistinguishable:** look-alikes with identical properties, or a change with no evidence to separate it.

Scoring:
- identity accuracy and calibration (Brier/ECE) **per class**;
- property-belief quality after identity errors;
- **harmful-merge rate** (a wrong identity written into memory);
- for indistinguishable cases, only calibration is scored.

### 2.3 Baselines and ablations
- **MEM-NN:** rev. 2 thresholded nearest-neighbour retrieval.
- **MEM-APP:** identity posterior from appearance + context only, no physical likelihood.
- **No memory.**
- **ORACLE-ID:** true identity given.

These separate "memory helps" from "identity inference helps".

## 3. Appearance → property prior network (semantic memory)
A small network p(φ | appearance features) trained across worlds. In worlds with a consistent rule, it gives a strong prior ("metal-look is usually heavy"). In misleading-rule worlds, evidence must override it. That is exactly the "transfer vs re-learn" question.

## 4. Consolidation (slow learning; owner capability 9)
- **Replay buffer** of interactions, prioritised by surprise.
- **Online fine-tuning** of dynamics/prior networks during continual mode, with experience replay (borrowed: standard continual-learning practice ○; EWC ○ as an ablation).
- **Forgetting measurement:** after training on a world sequence W1→W2→W3 with shifted rules or parameters (e.g. table friction scale, gravity scale 0.8–1.2 as an "unfamiliar environment" shift), evaluate on all earlier worlds. Report backward and forward transfer (standard continual-learning metrics ○).

## 5. Transfer: what generalises and what must be relearned (H6)

| Transfer axis | Test split / protocol | Expected (HYP) |
|---|---|---|
| Unseen shapes | held-out shapes | Dynamics mostly transfer; uncertainty rises |
| More objects | 5–6 objects (trained ≤ 4) | Attention-based model degrades gracefully (cf. CEE-US ✔ generalisation to unseen object numbers) |
| Out-of-range properties | mass/μ beyond training range | Beliefs saturate; uncertainty should flag it |
| New appearance rule | rule never seen in training | Prior wrong → more experiments needed → evidence wins |
| New environment physics | table friction scale, gravity scale | Needs consolidation; in-context alone partially adapts |
| New fixtures | unseen fixture arrangement | Mostly transfers |

Every transfer result is reported **with** the matching uncertainty behaviour (does the model *know* it's in unfamiliar territory?).

## 6. Protocols and metrics

| Protocol | Measure |
|---|---|
| **P-MEM-1 Re-encounter:** object seen in world A (T experiments), re-met in world B | Experiments-to-identification with memory vs without; prior quality (NLL of first prediction) |
| **P-MEM-2 Look-alikes:** identical-looking objects with different θ, met across encounters | Identity accuracy and calibration per distinguishability class; harmful-merge rate; experiments needed to resolve identity |
| **P-MEM-3 Silent change:** object properties altered between encounters | Change-detection precision/recall; time-to-detect |
| **P-MEM-5 Changed vs different (A11):** a re-encounter where the object is either the same but altered, or a look-alike substitute | 3-way classification (same / changed / different) accuracy and calibration; abstention on indistinguishable cases |
| **P-MEM-4 Capacity:** 10 → 1,000 stored objects | Identity accuracy vs store size (more look-alike candidates); latency of hypothesis scoring |
| **P-CONT Continual worlds** | Backward/forward transfer, forgetting |

## 7. Limits we will state up front
- Identical-looking objects can't be told apart *before* interacting, and some (same looks, same properties, no context) can never be. That is a property of the problem, not a bug. The system must represent it as identity uncertainty, and it is scored on calibration there.
- Identity reasoning scales with the number of candidate memories. Candidates are pre-filtered by appearance and context (top-k), so cost is bounded, but very large stores of look-alikes are out of scope.
- Memory is not "lifelong learning" in general. It is scoped to object-property beliefs and environment-level regularities.
