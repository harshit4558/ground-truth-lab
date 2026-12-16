# 06 — Evaluation & Benchmarking

**Status:** PROPOSED. Metrics are fixed **before** training (pre-registration). Any change after seeing test results is logged in `12_…` with the reason.

---

## 1. Principles (from `context/02…` §8 and `context/04…`)
- Splits by object/episode; the test set stays untouched during model selection.
- Report in physical units (mm, degrees) as well as normalised scores.
- Mean ± variation over ≥ 3 seeds, with object-level bootstrap confidence intervals.
- Every claim traces back to a config, commit, split manifest and results file.
- Inspect failures, not only aggregates.

## 2. Metrics

### 2.1 Point accuracy (H1, H4)
| Metric | Definition | Unit |
|---|---|---|
| Translation error | ‖(Δx,Δy)_pred − (Δx,Δy)_true‖₂ using the predictive mean (or the highest-weight mode, reported separately) | mm |
| Rotation error | \|wrap(Δθ_pred − Δθ_true)\| | degrees |
| Normalised RMSE | RMSE over standardised (Δx,Δy,Δθ) | — (comparable with Omnipush table) |
| k-shot curve | each metric vs context size k | — |
| Gap closure | (err_B2 − err_model(k)) / (err_B2 − err_B3) | % |

### 2.2 Probabilistic quality (H3, H6)
| Metric | Definition |
|---|---|
| NLL | −log p(o_true) under the full predictive mixture (nats, per push; on standardised outputs, and reported in physical units with the Jacobian correction) |
| Interval coverage | fraction of true outcomes inside central 50/90/95% predictive regions (per dimension and joint via MC) |
| PIT histogram / calibration curve | per dimension; flat means calibrated (Kuleshov et al. 2018) |
| Calibration error | mean \|nominal − empirical\| over quantile levels 0.05..0.95 |
| Error-detection AUROC | ability of predicted std (epistemic and total, separately) to flag the top-10% error pushes |
| Sharpness | mean predictive std; reported alongside calibration (calibrated but useless-wide is not good) |

### 2.3 Active learning (H5)
| Metric | Definition |
|---|---|
| Learning curve | query NLL / error vs number of selected pushes (0..10) |
| AUC | area under the error curve (lower is better), normalised by random |
| Pushes-to-threshold | first step where query error ≤ 1.5 × oracle-B3 error (PROPOSED threshold) |
| Cost-to-threshold | sum of experiment costs to reach the threshold |
| θ-probe error vs step | (sim) error of probe-decoded m, μ_s, CoM, μ_p |
| Mode choice profile | (S5) fraction of each push mode chosen at each step |

### 2.4 Generalisation and transfer (H7)
- Degradation ratio = metric(OOD split) / metric(test-ID).
- Uncertainty response: mean epistemic std on OOD vs ID (expect higher).
- Sim→real table A/B/C/C′ (E8) on real-test.

### 2.5 Identifiability (E0)
- Sensitivity table: ∂outcome/∂θ_j (finite differences) per push mode; ✓ when above noise floor, ✗ when below.

## 3. Baselines and references

| ID | Name | Type | Applies to |
|---|---|---|---|
| B0 | Persistence (no motion) | trivial | all |
| B1 | Action-bucket k-NN mean | trivial learned | all |
| B2 | No-context MLP (Gaussian) | learned | all |
| B3 | Oracle MLP with true θ | **upper reference** | sim only |
| B4 | Per-object GP (Bauza & Rodriguez 2017) | classical probabilistic | k ≥ 3 |
| B5 | Attentive Neural Process (Kim et al. 2019; Omnipush baseline) | meta-learning | all |
| B6 | Per-object gradient fine-tuning of B2 | adaptation | optional |
| B7 | JaCA-style Jacobian adaptation | recent SOTA-style | stretch |
| R2 | Simulator-in-the-loop system ID (fit θ by optimisation in sim, then simulate) | physics reference | sim; real with replica shapes |
| S0–S5, oracle | selectors | active learning | E5, E9 |

"Beats a baseline" means a lower metric with a 95% bootstrap CI (over test objects, pooled across seeds) excluding zero difference.

## 4. External benchmarks

| Benchmark | Status | Plan |
|---|---|---|
| Omnipush meta-learning (NLPD, RMSE; ID and OOD; 50 and 10 shots) | Data unavailable (2026-12-16) | If recovered: run our model on their protocol. Note that the page and paper tables disagree on RMSE rows; cite the paper (arXiv 1910.00618 v2 Table I) |
| MIT Push | Available | Our own split protocol (no official benchmark); document fully so others can reproduce |
| JaCA tasks (PushT etc.) | Code not released | Not planned; comparison only via the B7 reimplementation on our task |

## 5. Statistical protocol
- Unit of analysis: **test object (episode)**, not individual pushes, because pushes within an object are correlated.
- Bootstrap: 2,000 resamples over objects; 95% percentile CIs.
- Multiple comparisons: the primary comparisons are pre-declared (H1: model vs B2; H5: S4 vs S0; H7b: C vs B). Everything else is labelled exploratory.
- Seeds: ≥ 3; report the seed standard deviation.

## 6. Reporting templates

**Main table (per split):**

| Model | k | Trans. err (mm) | Rot. err (°) | NLL | 90% cov. | AUROC |
|---|---|---|---|---|---|---|
| B0 … B7, ours | 0/1/3/5/8 | mean ± CI | | | | |

**Active learning table:**

| Selector | AUC (vs random=1.0) | Pushes-to-threshold (median, CI) | Cost-to-threshold |
|---|---|---|---|

**Figures:** k-shot curves; calibration curves; AL learning curves; predictive distribution evolution for 3 hand-picked and 3 random objects; failure-case gallery (largest errors per split, with rendered top-down trajectories).

## 7. Failure analysis checklist
- Error by push mode, contact location (near corners vs mid-side), push angle, θ region.
- Cases of over-confidence (true outcome outside the 99% region): list, render, categorise.
- Active selection pathologies: repeated near-identical pushes, aggressive high-cost pushes, collapse onto one side.
- Sim artefacts (contact jitter, interpenetration): cross-check with the flags.

## 8. Acceptance for "results ready to publish"
1. All primary comparisons are computed on frozen configs with ≥ 3 seeds.
2. Calibration has been reported for every probabilistic model.
3. At least one real-data result exists (E8 or E9).
4. The failure gallery has been produced and reviewed.
5. Every number in the report regenerates from `scripts/` with a documented command.
