# 05 — Training & Experiment Plan

**Status:** PROPOSED. The experiments are ordered so that cheap experiments that could invalidate the direction run first. Each has a hypothesis, a protocol, a pass/fail criterion and a compute estimate. "Fail" does not stop the project unless stated. It is reported and the plan adapts.

---

## 1. Experiment overview

```mermaid
flowchart TD
    E0[E0 Identifiability & sim sanity] -->|pass| E1[E1 Trivial baselines]
    E0 -->|fail| FIX[Redesign actions / sim params]
    FIX --> E0
    E1 --> E2[E2 No-context learned baseline]
    E2 --> E3[E3 In-context world model]
    E3 --> E4[E4 Uncertainty & multimodality]
    E4 --> E5[E5 Active experiment selection]
    E3 --> E6[E6 Force channel ablation]
    E4 --> E7[E7 Generalisation: OOD θ, unseen shapes]
    E4 --> E8[E8 Sim→real: A / B / C table]
    E5 --> E9[E9 Pool-based active selection on real data]
    E5 -.stretch.-> E10[E10 Object memory]
    E3 -.stretch.-> E11[E11 JaCA-style baseline]
```

## 2. Experiments

### E0 — Identifiability and simulator sanity (gate)
- **Question:** in our sim, which hidden parameters affect which observations under which push modes? Is the sim stable and deterministic?
- **Protocol:** fix shape, contact and action. Sweep one θ component at a time (5 values each). Record outcome Δpose and force for each mode. Repeat at 3 shapes. Also compare slow-push rotation direction with qualitative quasi-static predictions (e.g. pushing off-CoM rotates away from the CoM side).
- **Pass:** (a) slow-push kinematics vary with CoM and μ_p, and are ~invariant (< 1 mm / 0.5° change) to m and μ_s; (b) constant-force (or force-sensed) pushes vary measurably with m and μ_s; (c) regenerated episodes match; (d) failure flags < 5%.
- **Fail handling:** adjust timestep, contact solver parameters and push speed, or add modes. Document in the decision log.
- **Compute:** minutes, CPU.

### E1 — Trivial baselines
- B0 persistence (Δpose = 0). B1 "mean outcome given action bucket" (k-NN regression over the training set, no context).
- **Purpose:** establish floors. Every later model must beat B0 by a clear margin, otherwise the task setup is wrong.

### E2 — No-context learned baseline (H1 part)
- B2: MLP (s, a) → Gaussian over o. Same training data and loss family as the main model.
- B3 (reference, sim only): **oracle MLP** given true θ as input. This is the best case for "knowing the hidden physics".
- **Purpose:** the gap between B2 and B3 is the *value of knowing θ*. If the gap is tiny, hidden physics barely matters in our data distribution, and the setup must change (wider θ ranges, different actions). **This is a kill/redesign check.**

### E3 — In-context world model (H1, H4)
- Main model (`03_…` §2), single member, Gaussian mixture K=3.
- Evaluate error vs k ∈ {0,1,2,3,5,8} on test-ID.
- **Pass (H4):** error at k=5 closes ≥ 50% of the (B2 → B3) gap. Error is non-increasing in k (within seed noise).
- Baselines on the same splits: B4 per-object GP (k ≥ 3), B5 ANP (single Gaussian, no ensemble).

### E4 — Uncertainty and multimodality (H3, H6)
- Ensemble M=5 of the E3 model. Compare K=1 vs K=3 mixture.
- Metrics: NLL, 50/90/95% interval coverage, PIT histogram, error–uncertainty AUROC. Optional variance scaling fitted on val.
- **Pass (H3):** coverage within ±5 pp of nominal at 90%; AUROC > 0.7. **Pass (H6):** K=3 NLL < K=1 NLL at k ≤ 2 (paired across seeds, 95% CI excludes 0).
- Qualitative: plot predictive distributions vs k for one object with off-centre CoM (expect bimodal → unimodal).

### E5 — Active experiment selection (H5; the main contribution)
- **Protocol:** for each test object (sim, test-ID and test-OOD-θ): start with k=0, run T=10 selection steps with selector S ∈ {S0…S5, oracle}, and after each step evaluate on a fixed set of 32 query pushes for that object (queries drawn from a fixed distribution, never used as context).
- **Metrics:** query NLL and error vs step; area under the curve (AUC); pushes-to-threshold (threshold = B3 oracle error × 1.5, PROPOSED); total experiment cost; θ-probe error vs step (sim).
- **Pass (H5):** S3 or S4 reaches the threshold with ≥ 25% fewer pushes than S0 (median over objects, bootstrap CI), and has lower AUC.
- **Sub-questions:** does S5 learn to pick force/strike modes early (when m/μ_s matter) and slow pushes later? Does cost-aware selection (λ=1) keep most of the gain at lower cost?
- **Important control:** the model is trained on *randomly* collected contexts, so actively selected contexts are a distribution shift. Report this explicitly. Optionally fine-tune on mixed random/active contexts (E5b).

### E6 — Force channel ablation (H2)
- Train E3/E4 with and without force summaries.
- **Pass:** with-force improves NLL and θ-probe error for m and μ_s (where E0 says force is needed). Little or no change for CoM (where kinematics suffice). This aligns the learning result with the identifiability analysis.

### E7 — Generalisation (H7a)
- Evaluate frozen E4 models on test-OOD-θ and test-shape. Report degradation relative to test-ID, and whether uncertainty *rises* on OOD (it should).

### E8 — Sim-to-real (H7b; owner-agreed table)
| Variant | Training | Evaluate on |
|---|---|---|
| A | Sim only | real-test |
| B | Real only (real-train) | real-test |
| C | Sim pre-train → fine-tune on real-train | real-test |
| C′ | as C with MIT Push shape replicas in sim | real-test |
- **Pass (H7b):** C beats B on real-test NLL and error (paired by object, bootstrap CI). A is reported whatever it scores.
- Real-data note: MIT Push varies surfaces and shapes, with mass known per shape and surface friction unknown. With slow pushes, surface friction is only inferable through force (E0/E6 logic), which makes this a real-data test of H2 as well.

### E9 — Pool-based active selection on real data
- For each real test object, candidates = recorded pushes for that object (excluding the fixed query set). Run selectors S0–S4 as in E5.
- This is valid *active selection over a fixed pool*, the standard pool-based active-learning setup. It is weaker than true closed-loop experimentation because candidates are limited to what was recorded.

### E10 — Object memory (stretch)
- Re-encounter protocol: object seen in episode 1 (k=5), re-met in episode 2. Compare pushes-to-threshold with and without memory, and NLL "surprise" when θ was silently changed between encounters.

### E11 — JaCA-style baseline (stretch)
- Re-implement Jacobian-based condition adaptation on a condition-conditioned version of the E2 MLP (closed-form Gaussian posterior over an 8-d condition, per arXiv 2612.16033 appendix description). Compare in E3 (passive) and E5 (as a belief model inside our selector).

## 3. Training protocol (all learned models)

- Config-driven (YAML), with the resolved config saved per run.
- Seeds: 3 per reported configuration (ensemble members use separate seeds within a run).
- Early stopping on val NLL (patience 10 evals). Checkpoint the best and the last.
- Hyper-parameter search: small grid on **val only** (lr ∈ {1e-4, 3e-4, 1e-3}, width ∈ {64,128,256}, K ∈ {1,3,5}). Budget ≤ 30 short runs.
- Test splits are evaluated only after the configuration is frozen and committed (tagged `freeze-<exp>`).
- Logging: local JSON/CSV plus optional Weights & Biases free tier (Q-11).

## 4. Compute estimates (ESTIMATES; profile in M4)

| Experiment | Runs | Est. time per run (M1, MPS) | Total |
|---|---|---|---|
| E0 | sweeps | — | < 30 min |
| E1–E2 | ~6 | 2–10 min | < 1 h |
| E3 | 3 seeds + ~20 HP runs | 10–30 min | 4–10 h |
| E4 | 3 seeds × 5 members × 2 (K) | 10–30 min | 5–15 h |
| E5 | eval only (10 steps × N candidates × M members × objects) | 10–40 min per selector | 2–5 h |
| E6–E7 | ~6 training + eval | 10–30 min | 1–3 h |
| E8 | ~12 | 5–30 min | 2–5 h |
| Total v0.1 | | | **~15–40 h of machine time**, mostly unattended |

Basis: about 1 M-parameter models, batch 64 episodes × ~16 pushes, tens of thousands of steps. An M1 GPU via MPS handles this scale. If the M4 profile shows a > 3× worse speed, use free Colab GPUs for E3–E4 sweeps (see `08_…`).

## 5. Stop / redesign rules
- E0 fails after two redesigns → the identifiability assumptions are wrong. Escalate to the owner before continuing.
- E2 shows B3 ≈ B2 → hidden physics doesn't matter in our distribution. Widen θ ranges or change actions before E3.
- E3 does not beat B2 at any k → debug data/model. Report the negative result if it persists after a documented effort budget (≤ 1 week).
- E5 shows no selector beats random → still publishable as an informative negative result, *with analysis of why* (e.g. random already spans informative pushes; model shift).
