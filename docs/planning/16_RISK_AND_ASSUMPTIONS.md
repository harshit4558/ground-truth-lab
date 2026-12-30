# 16 — Risk & Assumptions Register

**Scales:** Likelihood (L) / Impact (I): Low/Med/High. **Inv.** = could invalidate the research direction (not just delay it).

---

## 1. Risks

| ID | Risk | L | I | Inv. | Early signal | Mitigation |
|---|---|---|---|---|---|---|
| R-01 | **Scope/time:** P50 ≈ 100 / P90 ≈ 155 elapsed focused days (`15_…`); owner availability unknown | High | High | No | Phase overruns | Phase gates; each phase yields a showable artefact; parallel cloud/local tracks; optional paid GPU |
| R-02 | **Hidden properties barely affect outcomes** in the Lab (small oracle gap) | Med | High | **Yes** | E1 | Property-sensitive fixtures (ramp, ledge, scale); wider ranges; tasks that depend on properties |
| R-03 | **Properties not identifiable** with the primitives | Med | High | **Yes** (per property) | E0 matrix | Add primitives/sensors; drop unidentifiable properties from claims |
| R-04 | **Belief latent collapses** or ignores evidence (NP posterior collapse) | Med | High | Partially | KL per dimension ≈ 0; no k-improvement | Free-bits, β annealing, context/target split, AB-SUP comparison |
| R-05 | **EIG gives no advantage** over disagreement/round-robin | Med | Med | No (publishable negative) | E5 | Analysis; 2-step lookahead; targeted inquiry X6 |
| R-06 | **Object-level beliefs ≈ scene-level** (H1 fails) | Med | Med | Weakens K1 | E4 | Scenes with ≥ 2 heterogeneous objects and relations; report honestly; refocus on K2–K5 |
| R-07 | **Unsupervised slots (L2) fail** in multi-object contact scenes | Med–High | Med | No | Low FG-ARI | Fallback L1 (documented), SAVi hints, feature-reconstruction targets |
| R-08 | **Perception error dominates**, so the pixel system loses most gains | Med | Med | Weakens H8 | E11 | Fine-tune the WM on perception outputs; depth input; report the error decomposition |
| R-09 | **Sim fidelity** for restitution/compliance (MuJoCo soft contacts) is poor or hard to calibrate | Med | Med | Per property | E0 fidelity tests | Calibrate solref/solimp; drop or reframe a property if uncontrollable |
| R-10 | **Free compute changes** (Kaggle quota, Colab availability, HF Space policy) | Med | Med | No | Account pages | Keep L0 science local; budget option D-119; static demo |
| R-11 | **Browser demo infeasible or slow** (WASM/ONNX/three.js integration; Python↔WASM physics version drift) | Med | Med | No | P7b spike | Recordings fallback; pinned MuJoCo versions; parity tests |
| R-12 | **Disk exhaustion** (13 GiB free; Phase 0 fits, later phases don't) | High | Med | No | `df` | D-122 before P1; states-not-pixels storage; cloud-side caches |
| R-13 | **Being scooped** (3 directly relevant papers Oct–Dec 2026) | Med | Med | Weakens novelty | Lit passes | Repeated literature passes; benchmark + identifiability (K3/K5) remain valuable; precise positioning |
| R-14 | **Citation errors** (◐/○ references) | Med | Med | No | Verification backlog | `14_…` §4 backlog completed before writing |
| R-15 | **Memory confusions** (look-alikes) inflate failure rates | Med | Low | No | P-MEM-2 | Intended test; evidence-based disambiguation |
| R-16 | **Continual learning instability** / forgetting | Med | Low–Med | No | E9 | Replay; EWC ablation; small learning rates |
| R-17 | **Evaluation leakage** or tuning on test | Low | High | Would invalidate results | Split tests; freeze tags | Automated disjointness; pre-registration |
| R-18 | **Visual over-claiming** (curated clips misleading) | Low–Med | High (credibility) | No | Review | Honesty rules; random + failure reels |
| R-19 | **IP disclosure** of the paused startup idea | Low–Med | Med | No | — | D-117 before release |
| R-21 | **Irreducible ambiguities** make some variables unknowable with any primitive | Med | Low–Med | No | E0b/E0c | Report as benchmark items; score calibrated uncertainty instead of accuracy (`18_…` §5) |
| R-22 | **Explaining-away beliefs** (joint property+relation mixture) are hard to train | Med–High | Med–High | Partially (H1/H9) | P2 | Build in stages (single pair → scenes); NRI-style and independent-factor ablations; fallback to independent factors with documented loss |
| R-23 | **MuJoCo couples restitution and compliance**, and friction combines across geoms | High | Low–Med | Per property | E0a | Explicit contact pairs/priority; merge into "contact softness" if needed (D-124, D-133) |
| R-24 | **Real-world validation noise** (human-executed actions, small n, marker tracking) | High | Low–Med | No | P8 | Report small-n honestly; two tracks; pre-registered measures |
| R-25 | **Scooping on active physics calibration** (PhysiCalWorld lists active prompts as future work) | Med | Med | Weakens K2 | Lit passes | Our K2 is a head-to-head study on object/relation beliefs with ground truth; keep K3/K5 strong |
| R-26 | **Identity errors** across encounters (look-alikes) corrupt memory or confound H5 | Med | Med–High | Weakens K4 | P-MEM-2/5 | Identity-as-belief with physical evidence; confident-only write-back; ORACLE-ID baseline separates identity errors from memory value (D-135) |
| R-27 | **Identifiability conclusions are artefacts** of the noise model, the summary statistic or the estimator | Med | High | Could mislead the design | E0b calibration checks | Three noise levels; two estimators; simulation-based calibration; alternative summary; "inconclusive" verdict allowed (D-136) |
| R-28 | **Replay/counterfactual infidelity** (missing state, intervention side effects, chaos) | Med | Med–High | Invalidates H11 results | HP0-7 tests | Layered logs, structure-preserving interventions, distributional counterfactual truth (D-137) |
| R-29 | **EIG estimator bias/variance or slowness** makes experiment choice noisy | Med | Med | Weakens K2 | Validation toys; convergence checks | Nested MC with checks; contrastive bound alternative; X5-SIM reference separates estimator vs model failure (D-138) |
| R-20 | **Model too small to show interesting behaviour / too big for browser** | Low–Med | Med | No | P2 sizing; P7b latency | Size ablations; distilled browser model if needed (disclosed) |
| R-30 | **GPU not confirmed, or too few hours.** 200 h cannot pay for the paper's full recipe on nine tasks | High | High | No | CW1 timing | Short recipe; longer runs only on hard tasks; owner decides on more GPU |
| R-31 | **The ContextWorld authors publish COJA first**, or a stronger method | High | Med | Raises the bar | Twice-weekly news check; repeat searches at each stage | Our own model does not depend on COJA (D-169); harder friction test; confidence results |
| R-32 | **Our own model does not reach the best known scores** | Med | High | Weakens Paper 2 | CW2 | Plain version of our model as control; check at about 125 hours; at most two redesigns; report it honestly |
| R-33 | **Good at the exam only** (friction is one repeated push) | High | Med | No | Harder friction test | Report both scores |
| R-34 | **Shortcut in a task inflates a score** (gripper, portal) | High | Med | No | Copy baseline | Always show the copy trick beside our score |
| R-35 | **Test data used too early** | Low | High | Would invalidate results | Test folders not downloaded | Open once, at CW4 |

## 2. Assumptions

| ID | Assumption | Status | Verified when |
|---|---|---|---|
| A-01 | MuJoCo Python installs and renders headless on M1 and Kaggle/Colab | Unverified | P0 |
| A-02 | Official MuJoCo WASM bindings load our MJCF and match Python physics closely enough for a demo | Bindings exist ✔; parity unverified | P7b spike |
| A-03 | Physics ≥ 2,000 steps/s/core; rendering ≥ 300 fps at 96 px | EST | P0/P1 |
| A-04 | ~6–25 M-parameter total model suffices | EST (LeWM ~15 M anchor ✔) | P2/P5 |
| A-05 | ~100–225 GPU-hours suffice for the project | EST | running total from P2 |
| A-06 | Free Kaggle GPU quota ≈ 30 h/week | **Unverified**: official docs unreadable; secondary sources only | owner account page (Q-206) |
| A-07 | HF Static Spaces stay free and can host a WASM/ONNX app | ✔ docs (static free); app size limits ○ | P7b |
| A-08 | Slow-push invariance (mass, uniform μ) holds in our sim regime | Theory ○; sim unverified | E0 |
| A-09 | PhysiCalWorld-style baseline can be re-implemented from the paper | ◐ | P6 |
| A-10 | No 2026 paper already tests K1+K2 (structured beliefs + belief-targeted experimentation) | Full-text comparisons (PhysiCalWorld, FOCUS, CEE-US, 2610.34711, Causal-JEPA) found none ◐ | Lit passes P1, P6, pre-release |
| A-11 | ~~Simulation-only core~~: superseded. Sim is primary; real-world validation is planned (D-128) | — | — |
| A-12 | MuJoCo friction combination and contact parameters can be configured to give per-object/per-pair control | ○ (docs) | P0 E0a |
| A-13 | MIT Push data remains downloadable and usable for local research despite no stated licence | ◐ (links live 2026-12-16) | before P8 |

## 3. What would invalidate the direction
1. E0/E1 show hidden properties can't be identified or don't matter in a reasonably designed 3-D lab.
2. E2 shows the belief module cannot improve predictions with evidence, after the debugging budget.
3. A published, released system already does K1+K2 (structured beliefs + belief-targeted experimentation) on an interactive benchmark. Then reposition toward K3/K5 (identifiability, benchmark), K4 (memory) and K6 (reality).

Each case still leaves a documented, presentable project, but the headline claims would change, and the owner would be consulted before proceeding.
