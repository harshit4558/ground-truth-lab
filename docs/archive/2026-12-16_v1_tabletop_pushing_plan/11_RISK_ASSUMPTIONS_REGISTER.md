# 11 — Risk & Assumptions Register

**Scales:** Likelihood (L) and Impact (I): Low / Med / High. **Invalidating** = could undermine the research direction itself, not just delay it.

---

## 1. Risks

| ID | Risk | L | I | Invalidating? | Early signal | Mitigation | Owner/when |
|---|---|---|---|---|---|---|---|
| **R-01** | **Hidden parameters not identifiable** from the chosen observations/actions (e.g. mass and table friction cancel out in slow pushes) | High for slow-only; Med overall | High | **Yes** | E0 sensitivity table | Add force channel and constant-force/strike modes (D-008, Q-05, Q-06). Narrow the claims to identifiable parameters | M1 |
| **R-02** | **Knowing θ barely improves prediction** in our distribution (small B2→B3 gap) | Med | High | **Yes** for H4/H5 | E2 | Widen θ ranges, add CoM variation, choose actions where θ matters | M3 |
| R-03 | **Sim contact artefacts** (soft contacts, jitter) make sim physics unrealistic | Med | Med | Partially (sim→real) | E0 vs analytical expectations; QA flags | Tune timestep/solver; compare with MIT Push qualitatively; report gap | M1, M6 |
| **R-04** | **Active selection shows no benefit over random** (random pushes already informative; selector exploits model errors; distribution shift from training on random contexts) | Med | Med | No (publishable negative) | E5 curves | Epistemic (not total) uncertainty; mode-aware selector; E5b mixed-context fine-tuning; honest analysis | M5 |
| R-05 | **Omnipush data unrecoverable** | High | Low–Med | No | Author reply / none | MIT Push is the primary real dataset; Omnipush optional | M6 |
| R-06 | **MIT Push licence unclear**, which blocks release of real-fine-tuned weights | Med | Med | No | Licence check | Release sim-only weights; publish real results + code only; ask authors | M6–M7 |
| R-07 | **Sim→real gap too large** (A and C ≈ B or worse) | Med | Med | Partially for H7b | E8 | Replica shapes (C′), noise models, domain randomisation of contact params; report negative result | M6 |
| R-08 | **Disk space** (12 GB free) exhausted | High | Med | No | `df` | Free space or external SSD before M2; prune checkpoints; stream data | Before M2 |
| R-09 | **8 GB RAM / MPS limitations** (MPS op gaps, memory pressure) | Med | Low | No | M4 profiling | CPU fallback; smaller batch; free Colab | M4 |
| R-10 | **Scope creep** from "combine all six ideas", images, multi-object | High | High | No, but threatens completion | Milestones slipping | Hard v0.1 / v0.2 boundary (`01_…` §4); stretch items only after M7 | Continuous |
| R-11 | **Being scooped / overlap** with fast-moving work (JaCA Dec 2026, others) | Med | Med | No | Literature checks at M4, M7 | Position as an open, rigorous benchmark + active-selection study; cite fairly | M4, M7 |
| R-12 | **Calibration looks good but uncertainty is useless** (over-wide) | Med | Med | No | Sharpness metric | Report sharpness with calibration; compare to baselines | M4 |
| R-13 | **Mixture training instability** (mode collapse, NaNs) | Med | Low | No | Training curves | Variance floors, log-sum-exp, clipping, K ablation | M4 |
| R-14 | **Evaluation leakage** (same object in train/test; tuning on test) | Low (if process followed) | High | Would invalidate results | Split tests; `freeze` tags | Automated disjointness test; pre-registration | M2+ |
| R-15 | **Owner time availability** unknown, so the timeline can't be committed | Med | Med | No | — | Effort-based plan; milestone-by-milestone value (each milestone yields a showable artefact) | Q-01 |
| R-16 | **Public disclosure of the startup idea** forecloses later IP options | Low–Med | Med (if startup revived) | No | — | Owner decision Q-15 before any publication | Before M7 |
| R-17 | **Physics claims in planning docs are wrong** (e.g. the identifiability analysis) | Low–Med | High | Possibly | E0 | E0 tests them empirically before anything depends on them | M1 |

## 2. Assumptions

| ID | Assumption | Status | How/when verified |
|---|---|---|---|
| A-01 | MuJoCo installs and runs on macOS 26 / M1 via pip wheels | Unverified | M1 setup |
| A-02 | Sim throughput ≥ 100 pushes/s per core for the simple scene | Unverified estimate | M1 profile |
| A-03 | ~1 M-param models train in ≤ 30 min per run on MPS | Unverified estimate | M4 profile |
| A-04 | Quasi-static invariance (motion independent of m and μ_s magnitude under uniform friction) holds in our sim regime | Theory (FACT for ideal Coulomb model); sim behaviour unverified | E0 |
| A-05 | MIT Push contains per-push pusher/object poses + forces at 250 Hz, ~6,000 pushes, 11 shapes × 4 surfaces | From the paper/project page and arXiv 1710.04102; not yet inspected | M6 audit |
| A-06 | MIT Push file names encode push parameters (side, contact, angle, velocity, acceleration) | From the project page example | M6 audit |
| A-07 | Omnipush licence is CC BY 4.0 | FACT (stated on dataset page, read 2026-12-16) | — |
| A-08 | JaCA's method can be reimplemented from its appendix on a state-based model | Unverified (partial read; no code) | E11 (stretch) |
| A-09 | A free HF CPU Space can serve the demo interactively | Plausible estimate | M7 |
| A-10 | Training on random contexts generalises to actively chosen contexts | Unverified; known AL concern | E5/E5b |
| A-11 | Object shape is observable (given as input); only physical properties are hidden | Design choice (PROPOSED) | Owner approval |

## 3. What would invalidate the research direction
1. **E0 shows no push type, with or without force, makes m/μ_s/CoM inferable.** Then the "infer hidden physics by experimenting" thesis cannot be tested in this setup. Move to a different task (e.g. collisions, a JaCA-like Two-Puck setup) or redefine the hidden variables.
2. **E2 shows knowing θ doesn't help prediction.** Then hidden physics is irrelevant to the task as posed.
3. **E3 shows no in-context improvement over k at all, after a debugging budget.** The model family is wrong, or the signal is too weak.
4. **Evidence that a strong existing method already does all of this** (active selection + calibration + real data, released). Then reposition as a reproduction/benchmark study.

None of these ends the project as a portfolio piece. Each becomes a documented, honest finding, but each changes the headline claims.
