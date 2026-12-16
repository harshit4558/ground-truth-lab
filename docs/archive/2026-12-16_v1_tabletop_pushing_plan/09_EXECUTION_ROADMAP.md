# 09 — Execution Roadmap

**Status:** PROPOSED. Durations are **focused working days** (≈ 6 h each), not calendar dates. Calendar time depends on the owner's weekly availability (OPEN, Q-01).

---

## 1. Milestones

| ID | Milestone | Effort (days) | Depends on | Key outputs |
|---|---|---|---|---|
| **M0** | Planning approved | — | this package | Owner sign-off on decisions marked "needs approval" |
| **M1** | Environment + simulator + identifiability (E0) | 4–6 | M0 | git repo, env, `gt.sim`, E0 report |
| **M2** | Data engine + sim dataset v0.1 | 3–5 | M1 (E0 pass) | generator, schema, QA, splits, dataset v0.1 locally |
| **M3** | Baselines (E1, E2) | 3–4 | M2 | B0–B3 results; value-of-θ gap |
| **M4** | In-context world model + uncertainty (E3, E4, E6, E7) | 6–10 | M3 | main model, ensembles, calibration, generalisation results |
| **M5** | Active experiment selection (E5) | 4–6 | M4 | selector library, AL curves, H5 verdict |
| **M6** | Real data (audit, adapter, E8, E9) | 6–10 | M4 (M5 for E9); owner approval for download | dataset audit, sim→real table |
| **M7** | Release (HF dataset/model/Space, report) | 5–8 | M5, M6 | public artefacts v0.1.0 |
| **v0.2** | Images, multi-object, memory (E10), JaCA baseline (E11) | TBD | M7 | — |
| | **Total v0.1** | **31–49** | | |

At ~15 focused hours per week, that is roughly 12–20 weeks. Full-time, it is roughly 7–10 weeks (illustrative; Q-01).

```mermaid
gantt
    title v0.1 effort plan (relative days, mid-estimates)
    dateFormat  X
    axisFormat  %s
    section Foundations
    M1 Sim + E0          :m1, 0, 5
    M2 Data engine       :m2, after m1, 4
    section Modelling
    M3 Baselines         :m3, after m2, 4
    M4 World model + UQ  :m4, after m3, 8
    M5 Active selection  :m5, after m4, 5
    section Real data
    M6 Real-data (audit can start early) :m6, after m4, 8
    section Release
    M7 Release           :m7, after m6, 6
```

M6's **audit** (reading the MIT Push documentation, one small sample) can run in parallel with M3/M4 once approved. Only the experiments depend on M4.

## 2. Acceptance criteria per milestone

### M1: Environment, simulator, identifiability
- [ ] `git init`, `pyproject.toml`, env created; `pytest` and `ruff` run green in CI on a trivial test.
- [ ] `gt.sim` builds a scene for ≥ 4 shapes, samples θ, executes slow and constant-force pushes, returns outcome + force.
- [ ] Unit tests: determinism, settle detection, frame conversion, centre-push-no-rotation.
- [ ] E0 report (`reports/e0_identifiability.md`) with the sensitivity table. **Gate:** E0 pass criteria (`05_…`) are met, or a documented redesign is approved.
- [ ] Measured throughput (pushes/s) replaces the estimates in `04_…`/`08_…`.

### M2: Data engine and dataset v0.1
- [ ] Generator is multiprocess and seeded. Manifest with hashes.
- [ ] QA suite passes. Flag rates < 5%. Distribution plots saved.
- [ ] Split manifests committed. Disjointness test passes.
- [ ] Dataset card draft.

### M3: Baselines
- [ ] B0, B1, B2, B3 trained/evaluated on val (test frozen until configs are tagged).
- [ ] Value-of-θ gap (B2 vs B3) reported. **Gate:** gap is meaningful (PROPOSED: B3 error ≤ 0.7 × B2 error), otherwise redesign the θ ranges or actions.

### M4: World model and uncertainty
- [ ] Context model with permutation-invariance test. k-shot curves.
- [ ] Ensemble + mixture; calibration report; H3/H4/H6 verdicts on the frozen test split.
- [ ] Force ablation (H2) and generalisation (H7a) results.
- [ ] B4 (GP) and B5 (ANP) comparisons.

### M5: Active selection
- [ ] Selectors S0–S5 plus oracle; unit tests on synthetic models.
- [ ] AL curves on test-ID and test-OOD-θ; H5 verdict with CIs; cost-aware variant.
- [ ] Qualitative: mode-choice profile, example sequences rendered.

### M6: Real data
- [ ] Owner approves the download scope. Size checked before downloading.
- [ ] `docs/dataset_audit.md` complete (fields, units, licence, unreliable files).
- [ ] Adapter + tests. Real splits committed.
- [ ] E8 table (A/B/C/C′) and E9 pool-based AL results.
- [ ] Omnipush status resolved (recovered → included; not → documented).

### M7: Release
- [ ] README with results table and a reproduce section verified from a clean clone.
- [ ] HF dataset (sim) + dataset card; HF model + model card; HF Space working on the free CPU tier.
- [ ] Technical report (structure from `context/05…` §6) with limitations and negative results.
- [ ] Licences verified (`10_…` §5). Tag `v0.1.0`.

## 3. Critical path and dependencies
1. **E0 (identifiability)** gates everything. If the hidden properties aren't inferable with our actions, the model can't learn them.
2. **M3 value-of-θ gap** gates M4. If knowing θ doesn't help, in-context inference is pointless.
3. **Disk space** (R-08) must be resolved before M2 data + M6 downloads.
4. **Real data availability:** MIT Push (available) is on the critical path for H7b. Omnipush is optional.
5. **Owner decisions** in `12_…` marked *needs approval* block M1: D-004 (task + MuJoCo), D-007 (state-based v0.1), D-008 (force channel), D-017 (first milestone), and questions Q-04 and Q-06 (hidden parameters, push modes).

## 4. Recommended first implementation milestone
**M1 (simulator + E0 identifiability study).** It is small (4–6 days), needs no downloads and no training, and directly tests the assumption most likely to invalidate the design (`01_…` §7). Its output also produces the first visual artefact (push rollouts), which is useful for the README early.
