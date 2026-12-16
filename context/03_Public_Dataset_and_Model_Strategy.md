# Ground Truth
## Public Dataset & Model Strategy

**Status:** Research planning; dataset suitability and licence must be independently verified before use.  
**Purpose:** Select public data and a model strategy for a small, reproducible first research release.

---

## 1. Strategy

Use public data to test a narrow part of the Ground Truth thesis. The first project should not depend on collecting a proprietary robot dataset or purchasing a robot.

The desired first release is a reproducible model or benchmark showing action-conditioned physical prediction, with a clear path toward uncertainty and active experimentation.

Do not assume every public robotics dataset contains force, tactile, depth, action, and outcome labels in a form suitable for the same experiment. Audit each dataset first.

## 2. Candidate datasets from the current Ground Truth working documents

The following candidates were identified in the existing business model and investor pitch. Their actual contents, access terms, versions, and licences must be checked against their official documentation before selection.

| Dataset / benchmark | Potential relevance | Questions to verify |
|---|---|---|
| RH20T | Contact-rich manipulation; multimodal sensor data may be useful | Which modalities are available per episode? Are actions and outcomes synchronised? What are the licence terms? |
| FMB (Functional Manipulation Benchmark) | Manipulation evaluation and multimodal information | Which tasks and signals are downloadable? Does it support the chosen prediction target? |
| DROID | Broad real-world robot interaction data | Which action/state fields are available? How are episodes and splits structured? |
| Open X-Embodiment | Diverse robot datasets and embodiments | Which constituent datasets fit the target task and what are their individual terms? |
| AgiBot World | Large-scale robot interaction data | What data modalities and access conditions apply to the selected release? |
| Ego-Exo4D | Human first-/third-person activity context | Does it contain the physical action/state labels needed? It may be contextual rather than a direct robot dynamics dataset. |
| Physion | Visual physical prediction benchmark | Does the task test action-conditioned robot interaction or a narrower visual physics prediction problem? |

A dataset can be valuable for context or pretraining without being suitable for the first experiment.

## 3. Dataset audit checklist

For every candidate, record:

### Provenance and access
- Official project name and URL.
- Version or release date.
- Download/access method.
- Licence and permitted uses.
- Attribution requirements.
- Restrictions on redistribution, derivative datasets, or model weights.
- Any registration, agreement, or non-commercial limitation.

### Data structure
- Episode count and duration.
- Image/video resolution and frame rate.
- Depth availability.
- Robot embodiment and state channels.
- Action representation and units.
- Force/torque/tactile/audio availability.
- Object and environment metadata.
- Timestamp quality and synchronisation.
- Missing values and corrupt episodes.

### Research suitability
- Can the target variable be derived without unsupported assumptions?
- Is there sufficient action diversity?
- Can train/test splits be made without leakage?
- Are there held-out objects or environments?
- Does the dataset permit comparison with the selected baseline?
- Is it feasible on available storage and compute?

## 4. Data selection rule

Choose the smallest dataset that can validly answer the first research question.

A recommended decision sequence:
1. Define the target prediction task.
2. Define the exact input and output fields required.
3. Inspect official schemas and a small sample.
4. Confirm the licence and access terms.
5. Build a data loader for a small subset.
6. Verify timestamps, units, and labels.
7. Only then commit to full download and training.

Do not download multiple large datasets before knowing which one supports the experiment.

## 5. Model strategy

### Stage 1 — Baselines
Implement persistence and simple kinematic baselines where applicable. Establish the data split and metrics.

### Stage 2 — Small supervised model
Train a compact model on the selected inputs and target. Prefer an interpretable, reproducible baseline over a large architecture.

### Stage 3 — Multimodal comparison
Only if the dataset contains aligned modalities, compare visual-only inputs with visual plus physical measurements.

### Stage 4 — Uncertainty
Add an ensemble or probabilistic output and evaluate whether uncertainty tracks prediction error.

### Stage 5 — Active learning
In a simulator or offline experimental setting, compare random/fixed selection with an uncertainty- or information-based selection strategy.

This staged approach reduces the risk of building an elaborate system before proving that the dataset and task are sound.

## 6. Pretrained models versus training from scratch

Investigate both, but do not assume a large pretrained model is necessary.

Potential approaches:
- Train a small model from scratch for a narrowly defined state prediction task.
- Use pretrained visual features and train a dynamics head.
- Fine-tune an available model only if its licence, architecture, and data format support the task.
- Compare against a simple baseline to establish whether added complexity helps.

A public release may include model weights only if the training data and relevant upstream model licences permit it.

## 7. Compute and reproducibility

Before training:
- Estimate dataset size and storage.
- Profile a small batch.
- Estimate GPU memory and training time.
- Use fixed configuration files and random seeds.
- Record package versions and hardware.
- Save the exact split manifest.
- Keep raw data separate from derived features.
- Avoid embedding credentials or private paths in the repository.

If compute is limited, use a small subset for pipeline validation, then scale only if justified.

## 8. Public release policy

Potential release artefacts:
- Source code.
- Data preparation scripts.
- Dataset manifest and instructions (not necessarily the raw data).
- Training configuration.
- Evaluation code.
- Model weights, if permitted.
- Model card.
- Technical report.
- Demo visualisations.

Never upload restricted dataset files, private credentials, personal data, or third-party model weights without permission.

## 9. Suggested repository structure

```text
ground-truth-physical-prediction/
├── README.md
├── LICENSE
├── CITATION.cff
├── docs/
│   ├── research_brief.md
│   ├── dataset_audit.md
│   └── model_card.md
├── configs/
├── data/
│   └── README.md
├── src/
│   ├── data/
│   ├── models/
│   ├── training/
│   └── evaluation/
├── scripts/
├── tests/
├── reports/
│   ├── figures/
│   └── results/
└── environment/
```

The repository should not include raw public dataset contents unless the licence explicitly permits redistribution.

## 10. Release integrity

Every claim in the README or report should be traceable to:
- A specific experiment.
- A reproducible command/configuration.
- A recorded result.
- A stated dataset split.
- A stated baseline.

Use clear labels:
- **Implemented:** exists in the repository.
- **Run:** executed successfully in a stated environment.
- **Measured:** supported by recorded evaluation.
- **Planned:** not yet implemented.
- **Hypothesis:** proposed but unverified.

## 11. Immediate task

Conduct a dataset audit before choosing a model. The correct first model depends on what the data actually contains.
