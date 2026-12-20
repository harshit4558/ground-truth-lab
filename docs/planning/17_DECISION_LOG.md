# 17 — Technical Decision Log

**Statuses:** **AGREED** (owner stated) · **PROVISIONALLY APPROVED** (owner: "provisionally happy", 2026-12-16; final approval together with Phase 0) · **NEEDS APPROVAL** (recommended; owner must approve) · **PROPOSED** (technical default; owner may override) · **OPEN** (owner must supply information) · **SUPERSEDED**.
Decisions from the archived pushing plan (`docs/archive/2026-12-16_v1_tabletop_pushing_plan/12_…`) are superseded unless restated here.

---

## 1. Decisions

| ID | Decision | Status | Options considered → recommendation & rationale |
|---|---|---|---|
| D-100 | Archive the tabletop-pushing plan; redesign from the updated vision | AGREED (owner brief) | — |
| D-101 | **Research direction = Option A: object-belief experimental world model**. Rev. 2 broadens it to a **structured world model** (environment/object/relation beliefs, scene graph, counterfactuals; `01_…` §5, `03_…`) | PROVISIONALLY APPROVED (owner decision 1) | A/B/C/D/E compared in revision 1. Rev. 2 adds the owner's requirement that relations/interactions be part of the internal model |
| D-102 | One coherent project, single release v1.0.0, phase checkpoints (no v0.x scoping) | AGREED (owner brief) | — |
| D-103 | Own model: implement core components ourselves; borrowed methods cited and separated | AGREED (owner brief) | `03_…` §7 |
| D-104 | Readable beliefs: unsupervised latent + post-hoc probes (R1) as main; supervised (R2) as ablation | NEEDS APPROVAL | R1/R2/R3 in `03_…` §3. R1 gives the stronger scientific claim |
| D-105 | Simulator = MuJoCo (Python + official WASM), pinned to the same version on both (4.1.0 at time of writing ✔) | PROVISIONALLY APPROVED (owner decision 2) | MuJoCo/Genesis/ManiSkill3/PyBullet/Isaac/TDW/Kubric in `04_…` §2. Mac + browser + determinism |
| D-106 | Experimenter = floating probe with primitives (no robot arm); arm as an optional visual extension | PROVISIONALLY APPROVED (owner decision 3) | Arm adds engineering, not research value |
| D-107 | Representation ladder L0 → L1 (supervised pixel perception) → L2 (unsupervised slots) | PROVISIONALLY APPROVED (owner decision 4) | De-risks science; keeps pixels in the final system |
| D-108 | Final reported system level (L1 or L2) chosen from P5 evidence | OPEN (decided after P5) | — |
| D-109 | Store simulator states; re-render pixels on demand | PROPOSED | `08_…` §2: ~100× less storage |
| D-110 | Bayesian (product-of-Gaussians) belief aggregation + memory fusion | PROPOSED | vs mean-pool/RNN (ablation AB-AGG) |
| D-111 | Primary experimenter = EIG over beliefs / cost; baselines X0–X4 | PROPOSED | `06_…` §2–3 |
| D-112 | Demo: browser (MuJoCo WASM + ONNX Runtime Web) on a static Space/GitHub Pages; recordings fallback built first | NEEDS APPROVAL | Options A–D in `11_…` §4. £0, real-time, avoids HF paid-Space uncertainty |
| D-113 | Visual honesty rules | NEEDS APPROVAL | `11_…` §1 |
| D-114 | ~~Real-data track optional~~ **SUPERSEDED by D-128** | SUPERSEDED | Rev. 1 made reality optional. The owner asked to retain it |
| D-115 | Pre-registered thresholds (`09_…` §2) | NEEDS APPROVAL | Judgement calls; amend before P2 |
| D-116 | Licences: code Apache-2.0; data/benchmark/weights CC BY 4.0 | NEEDS APPROVAL | MIT vs Apache-2.0 |
| D-117 | Public disclosure of the core idea is acceptable (startup paused) | **APPROVED (owner, 2026-12-16: public repo now)**. Business-model draft and investor pitch stay out of the repo (owner choice) | IP consideration (`context/05…` §8) |
| D-118 | Experiment tracking: local only vs W&B (external account) | OPEN | default local |
| D-119 | Optional paid GPU budget (≤ ~£150) to compress the timeline | OPEN | default none |
| D-120 | Python env via `uv` (base Anaconda untouched) | PROVISIONALLY APPROVED (owner decision 6) | conda alternative |
| D-121 | GitHub: local git now; public repo at release (or earlier, owner's choice) | **APPROVED: public repo created 2026-12-16** (github.com/harshit4558/ground-truth-lab) | — |
| D-122 | Disk: free ≥ 30 GB, external SSD, or cloud-primary storage | OPEN (blocks P1) | — |
| D-123 | Kaggle as primary free GPU (owner creates the account) | NEEDS APPROVAL | Colab secondary |
| D-124 | **Full property space kept in the research design**: environment (table friction, gravity scale, world rule), object (mass, sliding & rolling friction, restitution, CoM offset, compliance), relations (attached, pinned, hinged; support/contact as observable relations). Final *claimed* set decided from Phase 0 evidence: variables shown unidentifiable or uncontrollable are merged or kept as nuisance variation, **never silently dropped** | NEEDS APPROVAL (revised) | `18_…`. Owner review point 3 |
| D-125 | World rules (appearance→property mappings, incl. misleading rules) as the transfer mechanism | PROPOSED | Enables H6/H5 tests |
| D-126 | **Internal world state = hierarchical latent scene graph** (environment ψ, object nodes with φ_i, relation edges with spatial/contact/structural ρ_ij); belief cards are one view among several (scene graph, futures, counterfactuals) | NEEDS APPROVAL | Alternatives: object-only beliefs (rev. 1; rejected by owner review), monolithic latent (BL-MONO baseline). `03_…` §1–2 |
| D-127 | **Contribution statement revised** (`01_…` §4): K1–K6, with explicit "not claimed" list; PhysiCalWorld-style baseline ladder adopted (credited) | NEEDS APPROVAL | Owner review point 1. Novelty is framed as *tested questions*, not assumed |
| D-128 | **Real-world validation retained as a planned objective (P8)**: Track R1 MIT Push offline check (licence unstated: local research use only) + Track R2 owner-run human-in-the-loop tabletop experiment (hidden weights, markers, kitchen-scale ground truth). Simulation stays the primary training environment | NEEDS APPROVAL | Restores the intent of v1 D-006. Options: R1 only / R2 only / both (recommended) / neither (not recommended: would remove the reality ambition). `04_…` §7 |
| D-129 | Identifiability & ambiguity analysis as a first-class research component (Fisher/Jacobian + ambiguity search; identifiable-vs-not reporting) | NEEDS APPROVAL | `18_…`; contribution K3 |
| D-130 | **Phase 0 specification** (`19_…`): build list, logging/replay spec, studies E0a–E0g, hypotheses HP0-1..7 with success/failure criteria, dependent decisions (rev. 3) | **APPROVED WITH CONDITIONS (owner, 2026-12-16)**: Phase 0 only; safeguards S1–S4 (`19_…` §9) |  Owner review point 6 |
| D-131 | Counterfactual evaluation (H11) using simulator re-simulation; counterfactual training loss only as an ablation | PROPOSED | `03_…` §5–6 |
| D-132 | Primitive library and sensor set finalised from Phase 0 (force/torque expected to be required) | OPEN (decided after P0) | `19_…` §6 |
| D-133 | MuJoCo contact configuration | **RESOLVED → Option 1 (2026-12-16)** after the owner-approved time-boxed investigation (`reports/p0/d133_investigation.md`): no alternative met the pre-registered criteria. The closest, RK4 at 1 ms (e = 0.43), was ≈ 7× too slow. Baseline architecture kept (implicitfast, 2 ms, explicit pairs, pure MJCF). **Documented limitation: effective restitution ≈ 0–0.18**, coupled to contact stiffness. Provisional bounds: damping 0.6–1.0, time constant 0.01–0.05 s; final values fixed in E0a with validated instruments | F-04..F-08, F-14, F-15 |
| D-134 | Effort estimate revised to P50 ≈ 116 / P90 ≈ 177 summed focused days (≈ 102 / 158 elapsed with overlap; rev. 3 adds ~2–3 days in P0); rev. 1's 80–126 was optimistic | FOR OWNER INFORMATION | `15_…` §1 |
| D-135 | **Object identity is a probabilistic belief** over {stored entries, NEW, CHANGED}, combining appearance, context and physical-evidence likelihoods; memory write-back only when identity is confident; changed-vs-different (A11) explicitly modelled | NEEDS APPROVAL | Alternatives: thresholded nearest-neighbour (rev. 2, kept as baseline MEM-NN); appearance+context only (MEM-APP ablation). `07_…` §2 |
| D-136 | **Identifiability method**: simulation-based posterior contraction + mutual information, two independent calibrated posterior estimators, bootstrap CIs, three noise levels, pre-registered three-way verdicts (incl. inconclusive); Fisher information only as a cross-check | **APPROVED WITH CONDITIONS (2026-12-16)**: S1 estimator validation on known-answer problems first. *S1 run 2026-12-16 (E0b-0): strict fail on calibration only; owner exception D-139. Method revised from E0b-0: verdict CIs widened by δ = 0.05 (F-16), joint-only rule revised (F-17); `18_…` §3.2–3.3* | Alternative: local Fisher/Jacobian only (rev. 2). Rejected as primary because contact dynamics are non-smooth. `18_…` §3 |
| D-137 | **Logging/replay/counterfactual spec**: layered logs (world spec, full-state checkpoints, physics-rate controls, 20 Hz training states, sensors, isolated truth); structure-preserving interventions; distributional counterfactual ground truth with chaos labelling; bitwise replay only within one machine/build | **APPROVED WITH CONDITIONS (2026-12-16)**: S2 adaptive perturbed-run counts; S3 three replay levels distinguished | Alternative: 20 Hz states only (rev. 2). Insufficient for exact re-simulation. Storage +~30–50%, still within budget. `19_…` §2.1 |
| D-138 | **EIG defined as mutual information** I(V; y \| a, B) over an explicit target set V (mixed continuous/categorical/identity), nested-MC estimator with convergence/bias checks, validation toys, X5-SIM simulator reference; decision-relevance weighting for tasks | NEEDS APPROVAL | Alternative: sum of belief entropies (rev. 2). Unit-dependent and undefined for mixtures. `06_…` §2 |
| D-139 | **E0b-0 outcome (S1)**: after one pre-registered revision round, both estimators fail strict S1 on calibration (V2) only. CI coverage and bias pass everywhere, and no replicate gave a wrong definite verdict. **Option (c) adopted with (a)'s documentation**: both estimators used in E0b; a cell gets a definite verdict only where both are calibrated in that cell and agree, otherwise inconclusive; the limitation (higher inconclusive rate on strongly identified/correlated posteriors) is stated in every E0b report; the estimator configuration is frozen | **APPROVED (owner, 2026-12-17)** | Alternatives: (a) accept as is; (b) further revision round (full-covariance MDN, ABC-reg correlation fix) with new pre-registration, kept in reserve. `reports/p0/estimator_validation.md` §3, F-16..F-18 |
| D-140 | **E0b outcome: HP0-2 failed as pre-registered** (11/188 definite; F-19). The causes are instrument problems (F-20 MDN on uniform priors, F-21 ABC overconfident at high c, F-22 CoM summary defect), not evidence about the physics. **Proposed** instead of the pre-registered M = 12,000 re-run, which cannot fix systematic miscalibration: (a) E0b-0 round 3, pre-registered: MDN in probit coordinates; ABC-reg revised or replaced at high c; new known-answer problems (an uninformed uniform coordinate; high-dimensional strong identification); a uniform s_null sentinel. (b) CoM summary fix (initial yaw relative to the action) and re-simulation of E0b-A (≈ 3 h local, no cost; E0b-R reused). (c) E0b v2 pre-registration with the same cells and criteria, plus theory corrections stated in advance (press → pinned; sphere push → μ_s; crossed-design note for attached) | **APPROVED (owner, 2026-12-20)**: proceed with (a) → (b) → (c). New rule: independent pre-freeze review for every pre-registration (`CLAUDE.md`) | Alternatives: accept F-19 and record only pinned as certified; or run the pre-registered M = 12,000 follow-up (expected not to help). Also open: wider priors for μ_T and g, or treat them as nuisances. `reports/p0/identifiability_matrix.md` §2.7 |
| D-141 | **Physical Intelligence π models as a later comparison baseline.** Once the Ground Truth model exists (after Phase 0), compare it with an open π model (π0/π0.5 via openpi; π1, released 2026-12-16, is closed and API-only) on shared tasks where hidden physical properties matter. No standalone study of π on its own (owner: adds complication). Needs a simulated robot arm matching π's embodiment and a GPU, so it is out of Phase 0 scope | **OWNER DIRECTION (2026-12-20)**; details to be decided when the model stage is planned | No current work changes. Not started |
| D-142 | **The guessing test is the primary identifiability evidence; the judges support it.**<br>**Identity used:** contraction c = Var(E[θ\|y])/Var(θ) (law of total variance), so any predictor's held-out error gives a calibration-free **lower bound** on c (categorical: Brier score vs Gini). Predictors: a ridge-quadratic and a numpy MLP, plus **physics-formula guessers** where the theory table has a formula; the predictor is chosen on a validation split, never on test data.<br>**Verdicts:** "identifiable" and "joint only" come from the guessing test alone. "Not identifiable" and "partial" also need upper-side evidence from a calibrated judge.<br>**Validation:** validated in E0b-0 round 3 before use | **APPROVED (owner, 2026-12-20)** | Alternatives considered (brainstorm v3): judges only (D-139); Fisher / van Trees upper bound (parked); conservative estimators (BNRE); profile likelihood (rejected). Dev evidence: on the mass-type coordinate the guess bound was 0.955 vs MDN 0.915 (an underestimate); on nulls it was unbiased |

## 2. Open questions for the owner

| ID | Question | Blocks |
|---|---|---|
| Q-201 | Hours per week available, and any target date (e.g. application deadlines)? | Calendar |
| Q-202 | Is the revised P50 ≈ 100 / P90 ≈ 155 elapsed-day estimate acceptable? Do you want to pre-agree an order for *deferring* (not dropping) parallel tracks if time runs short? | Planning |
| Q-203 | Is a robot arm important for the visual story (D-106 extension)? | P7 scope |
| Q-204 | Will you contact the MIT Push / Omnipush authors about dataset licences (relevant to Track R1 publication)? | P8 |
| Q-205 | Any preference on the project's public name/branding (e.g. "Ground Truth Lab")? | P9 |
| Q-206 | Once you have a Kaggle account: what GPU quota does your account page show? (Official docs couldn't be read; the ~30 h/week figure is unverified) | P5 planning |
| Q-207 | Are you willing to run the Track R2 tabletop experiment yourself (~1–2 days of setup and recording, ~£10–30)? | D-128 |

## 3. Revision history
- 2026-12-16 rev. 1: D-100..D-125.
- 2026-12-16: **owner approved D-130, D-136, D-137 with conditions S1–S4. Scope boundary: Phase 0 only.** No neural architecture implementation, no large-scale data generation, no model training. The next stage is decided after the Phase 0 results review.
- 2026-12-16 rev. 3 (owner/ChatGPT review of four weaknesses): D-135..D-138 added; D-130 Phase 0 spec revised (HP0-7, logging, statistics); D-134 updated.
- 2026-12-16 rev. 2 (owner review of six points): provisional approvals recorded (D-101, D-105, D-106, D-107, D-120, D-121); D-114 superseded by D-128; D-124 revised; D-126..D-134 added; Q-206, Q-207 added.
- 2026-12-17: D-139 added (E0b-0 outcome; owner chose option (c) with (a)'s documentation). D-136 notes updated; `18_…` §3.2–3.3 revised from E0b-0.
- 2026-12-18: D-140 proposed (E0b outcome: HP0-2 failed as pre-registered; estimator round 3, CoM summary fix and E0b v2 proposed).
- 2026-12-20: D-140 approved (owner). Independent review checkpoints added to `CLAUDE.md`.
- 2026-12-20: E0b-0 round 3 run: hybrid rule (D-142) passed H1, C1-H and C2-H. E0b v2 uses it as primary, per the pre-registration (`estimator_validation.md` §4.7, §5).
- 2026-12-20: D-142 approved (owner): guessing test (regression lower bound, with physics-formula guessers) as the primary evidence; judges as support.
- 2026-12-20: D-141 added (π models as a later comparison baseline only; owner direction).

## 4. Change procedure
New decisions get new IDs. Superseded rows are kept and marked. Any metric/threshold change after a `freeze-*` tag is disclosed in the report.
