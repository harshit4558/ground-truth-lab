# Ground Truth
## Research & Publication Plan

**Status:** Proposed plan  
**Purpose:** Turn a small technical experiment into a credible, reproducible public research artefact.

---

## 1. Publication objective

Publish an honest first technical contribution that demonstrates one component of the Ground Truth physical-intelligence thesis.

The objective is not to announce a general-purpose world model. It is to make the research inspectable and reproducible by other engineers and researchers.

## 2. Potential release formats

Depending on the quality and novelty of the result:
1. GitHub repository with code, configurations, evaluation, and report.
2. Public model release with a model card, if licensing permits.
3. Technical blog post explaining the experiment and findings.
4. Research preprint or workshop submission, if the work meets the relevant standards.

A GitHub release is a valid first milestone. A paper should not be promised before the research contribution and evidence justify it.

## 3. Suggested project identity

Working project name: **Ground Truth — Physical Prediction v0.1**

Possible description:

> An open research prototype investigating action-conditioned prediction of physical object behaviour from interaction data. The project explores a small, measurable component of the broader Ground Truth vision for robots that learn physical dynamics through observation and interaction.

This description should be updated to match what is actually implemented.

## 4. Repository quality checklist

### Research clarity
- Clear question and hypothesis.
- Defined task and prediction target.
- Dataset and licence details.
- Baselines and evaluation protocol.
- Limitations and non-goals.

### Engineering quality
- Reproducible environment.
- Config-driven experiments.
- Deterministic or documented data splits.
- Tests for data parsing and metric calculations.
- Clear training and evaluation commands.
- No secrets or private data.
- Useful logs and saved checkpoints.

### Communication
- Short README introduction.
- Architecture diagram.
- Example input/output.
- Results table.
- Failure-case visualisations.
- Reproduction instructions.
- Citation and attribution.

## 5. Model card template

### Model details
- Model name and version.
- Architecture.
- Intended task.
- Model size and compute requirements.

### Intended use
- What the model is designed to predict.
- Appropriate research and evaluation contexts.

### Out-of-scope use
- Safety-critical robot control without further validation.
- Uncontrolled physical experimentation.
- Claims of general physical understanding.
- Tasks outside the training and evaluation distribution.

### Training data
- Dataset names and versions.
- Licence and access terms.
- Preprocessing and filtering.
- Train/validation/test split methodology.

### Evaluation
- Metrics and units.
- Baselines.
- Test conditions.
- Results and variation.

### Limitations
- Dataset bias.
- Unseen materials/objects/environments.
- Sensor limitations.
- Calibration and coordinate-frame assumptions.
- Failure modes.

### Ethical and safety considerations
- Physical safety constraints.
- Data rights and privacy.
- Restrictions on downstream deployment.

## 6. Technical report structure

1. Abstract
2. Introduction and motivation
3. Related work
4. Problem formulation
5. Dataset and preprocessing
6. Method
7. Experimental setup
8. Baselines
9. Results
10. Ablations, if justified
11. Failure analysis
12. Limitations
13. Conclusion and future work
14. Data, code, and model availability
15. References

The report must distinguish prior work from the project's contribution. Do not claim novelty until related work has been reviewed.

## 7. Claim discipline

Use language that matches evidence.

| Evidence state | Appropriate wording |
|---|---|
| Idea only | “We propose…” |
| Planned implementation | “We plan to investigate…” |
| Implemented but not run | “The repository contains an implementation…” |
| Run on a small sample | “We ran a preliminary experiment on…” |
| Evaluated on held-out data | “In this evaluation, the model achieved…” |
| Replicated independently | “The result was independently reproduced…” |

Avoid:
- “Understands physics” without a precise operational definition.
- “General world model” for a narrow prediction model.
- “Learns autonomously” if the model is only trained offline.
- “Works on any robot” without cross-embodiment evidence.
- “State of the art” without a fair comparison to current methods.

## 8. Intellectual property and licensing checks

Before release:
- Verify the dataset licence and terms of use.
- Verify the licence of pretrained models and dependencies.
- Check whether trained weights can be distributed.
- Attribute datasets and upstream work correctly.
- Do not redistribute raw data unless permitted.
- Do not include confidential information or third-party secrets.
- Choose an appropriate licence for original code and documentation.
- Consider whether any potentially patentable invention should be reviewed before public disclosure.

This document is not legal advice. If patent strategy or commercial IP protection matters, seek jurisdiction-specific professional advice before publishing enabling details.

## 9. Release sequence

1. Freeze a reproducible experiment version.
2. Run tests and the documented evaluation.
3. Review dataset and dependency licences.
4. Remove secrets and private data.
5. Verify README commands from a clean environment.
6. Publish code and report.
7. Publish weights only if permitted and adequately documented.
8. Tag a versioned release.
9. Share a concise technical summary with results and limitations.
10. Collect issues and feedback; do not silently change reported results.

## 10. Suggested milestones

| Milestone | Output |
|---|---|
| M0 — Scope | One research question and task definition |
| M1 — Data audit | Dataset selected with licence and suitability notes |
| M2 — Baseline | Reproducible baseline and split |
| M3 — Model | First learned model and evaluation |
| M4 — Analysis | Results, failure cases, limitations |
| M5 — Release | Repository, report, and optional model weights |
| M6 — Follow-up | Evidence-based next research question |

## 11. Future research path

If the first result is sound, possible follow-ons include:
- Explicit uncertainty estimation.
- Learning from additional physical observations.
- Active experiment selection in simulation.
- Multimodal fusion with force/tactile/depth signals.
- Object-centric physical representations.
- Transfer to unseen objects or environments.
- Transfer across robot embodiments.
- Small instrumented real-world experiments under controlled safety procedures.

These are future directions, not commitments for the first release.
