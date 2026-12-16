# Ground Truth
## First Research Experiment — Proposal

**Status:** Proposed experiment; no results claimed  
**Purpose:** Give the research effort one small, measurable first milestone.

---

## 1. Working title

**Action-Conditioned Prediction of Object Motion from Physical Interaction Data**

The title is provisional and should be revised after the dataset and task are selected.

## 2. Research question

Can a model predict an object's future physical state after an action, and does a learned action-conditioned model outperform simple baselines on held-out examples?

This experiment tests one foundational component of the Ground Truth vision. It does not test general physical intelligence or autonomous active learning.

## 3. Hypothesis

Given a valid dataset with aligned observations, actions, and outcomes, a learned model conditioned on the initial state and action can predict the resulting object state more accurately than a simple persistence baseline.

A secondary hypothesis may compare a vision-only model with a multimodal model if the chosen data provides aligned physical sensor measurements.

## 4. Scope

### In scope
- One dataset or benchmark.
- One well-defined physical interaction task.
- One primary prediction target.
- A simple baseline.
- One compact learned model.
- A held-out evaluation split.
- Error analysis and a reproducible report.

### Out of scope
- General-purpose world model.
- Robot fleet or hardware product.
- Autonomous physical experimentation.
- Cross-embodiment claims.
- Large-scale pretraining.
- Commercial product claims.

## 5. Task definition

Select a task only after dataset inspection. A candidate is tabletop push prediction.

Possible inputs:
- Initial object position and orientation.
- Recent state history, if available.
- Push location/direction/speed or equivalent action representation.
- Optional visual or depth features.
- Optional force or robot-state measurements, only if present and synchronised.

Possible output:
- Object position and orientation after a fixed horizon.
- Or a trajectory over a defined future interval.

Do not infer unavailable variables such as mass or friction and treat them as ground truth.

## 6. Data protocol

1. Identify candidate dataset and exact version.
2. Read official documentation and licence.
3. Inspect representative episodes.
4. Confirm that action and outcome fields exist and are aligned.
5. Define coordinate frames and units.
6. Define episode filtering rules.
7. Split by a meaningful grouping such as object, scene, session, or environment.
8. Save split manifests and preprocessing configuration.
9. Record exclusions and missing-data handling.

Avoid random frame-level splits if frames from the same episode can leak into both training and test sets.

## 7. Baselines

Implement at least:
- **Persistence:** future state equals initial state.
- **Constant velocity:** extrapolate from observed history, if available.
- **Simple learned baseline:** linear regression or a small MLP.

The selected task may make one baseline inappropriate; document why rather than forcing it.

## 8. Candidate model

Start with a compact model that consumes the available state/action representation and predicts the selected future state.

A possible initial structure:
- Normalise inputs using training-set statistics only.
- Encode state and action.
- Concatenate or fuse features.
- Predict future state.
- Train with an appropriate regression loss.
- Evaluate on held-out data.

If image inputs are required, begin with a frozen pretrained visual encoder or a compact visual model only after the state-only baseline is established.

## 9. Metrics

Choose metrics that correspond to the target:
- MAE and RMSE for position or displacement.
- Orientation error for angular predictions.
- ADE/FDE for trajectory prediction.
- Error in physical units.
- Confidence interval or variation across seeds where practical.

Do not claim a model is physically accurate based only on a visually appealing qualitative demo.

## 10. Experiments

| Experiment | Comparison | Purpose |
|---|---|---|
| E0 | Data sanity checks | Validate labels, units, timing, and splits |
| E1 | Persistence baseline | Establish minimum reference |
| E2 | Constant-velocity baseline | Test simple temporal extrapolation |
| E3 | Small learned model | Test action-conditioned learning |
| E4 (optional) | Visual vs multimodal inputs | Measure contribution of additional sensors |
| E5 (optional) | Ensemble/probabilistic model | Test uncertainty estimates |

E4 and E5 are optional and should not delay a valid first result.

## 11. Success criteria

Before training, define success in measurable terms. A reasonable initial criterion is:
- The full pipeline runs reproducibly.
- The test split is independent under the stated grouping.
- The learned model beats at least one relevant simple baseline on the primary metric.
- Results are stable enough to report, or instability is clearly explained.
- Failure cases and limitations are documented.

If the learned model does not beat the baseline, the experiment is still useful if the result is valid and helps diagnose data or modelling limitations.

## 12. Deliverables

- Dataset audit.
- Data loader and preprocessing.
- Split manifest.
- Baseline implementations.
- Model and training configuration.
- Evaluation script.
- Saved results and figures.
- Technical report.
- Reproduction instructions.
- Model card if weights are released.

## 13. Result reporting template

### Summary
What was tested and what was found?

### Dataset
Name, version, licence, subset, episode count, modalities, filtering.

### Task
Exact input, prediction target, horizon, units.

### Splits
Grouping method and sample counts.

### Models
Baselines, architecture, parameter count, training settings.

### Metrics
Definitions and physical units.

### Results
Table of validation and test results. Include uncertainty/variation where available.

### Error analysis
Where does the model fail? Which conditions are difficult?

### Limitations
Missing modalities, dataset bias, restricted environments, weak generalisation, compute limits.

### Conclusion
What does the result support? What does it not support?

## 14. Next experiment decision

Only after the first experiment is complete should the project decide whether to:
- Add uncertainty estimation.
- Add a new modality.
- Test a new object/environment split.
- Investigate active experiment selection in simulation.
- Collect a small instrumented physical dataset.

The next step should be chosen from evidence, not from ambition alone.
