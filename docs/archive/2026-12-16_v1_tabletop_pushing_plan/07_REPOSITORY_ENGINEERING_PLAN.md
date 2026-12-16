# 07 — Repository & Engineering Plan

**Status:** PROPOSED. Adapted from the structure in `context/03_Public_Dataset_and_Model_Strategy.md` §9.

---

## 1. Repository layout

```text
ground-truth/
├── README.md                     # what, why, results table, quick start
├── LICENSE                       # code licence (Q-10)
├── CITATION.cff
├── pyproject.toml                # package `gt`, deps, tool config
├── context/                      # original vision docs (already present; keep out of package)
├── docs/
│   ├── planning/                 # these documents
│   ├── dataset_audit.md          # M6
│   ├── model_card.md             # M7
│   └── technical_report.md       # M7
├── configs/
│   ├── sim/        default.yaml, ood.yaml
│   ├── data/       v0.1.yaml
│   ├── model/      mlp.yaml, ctx_wm.yaml, anp.yaml
│   └── exp/        e0.yaml … e11.yaml
├── src/gt/
│   ├── sim/        scene.py (MJCF builder), objects.py, push.py, params.py
│   ├── data/       schema.py, generate.py, io.py, splits.py, qa.py, real/{mit_push.py, omnipush.py}
│   ├── models/     baselines.py, ctx_wm.py, anp.py, gp.py, ensemble.py, mixture.py
│   ├── active/     candidates.py, acquisition.py, loop.py
│   ├── train/      trainer.py, episodes.py (context/query sampling)
│   ├── eval/       metrics.py, calibration.py, al_curves.py, bootstrap.py, report.py
│   ├── memory/     store.py            # stretch
│   └── utils/      seeding.py, logging.py, frames.py, units.py
├── scripts/                      # thin CLIs: gen_data, make_splits, train, evaluate, run_active, export_hf
├── tests/                        # mirrors src/gt
├── app/                          # HF Space (Gradio)
├── splits/                       # versioned split manifests (small JSON)
├── reports/{results,figures}/    # small committed outputs
└── data/                         # git-ignored; README.md explains how to generate/obtain
```

## 2. Tooling (PROPOSED)

| Concern | Choice | Reason / alternative |
|---|---|---|
| Python | 3.11 or 3.12 in a dedicated env | The base Anaconda 3.12 env should not be modified; use `conda create` or `uv venv` (Q-12) |
| Dependency management | `uv` + `pyproject.toml` with lockfile | Fast, reproducible. Alternative: conda env file |
| Core deps | `mujoco`, `torch`, `numpy`, `pyarrow`, `pandas`, `pyyaml`, `matplotlib`, `scipy`, `tqdm` | Minimal |
| Optional deps | `datasets`, `huggingface_hub` (release), `gradio` (app), `wandb` (logging), `gpytorch` or `scikit-learn` (GP baseline) | Extras groups |
| Config | Plain YAML + dataclasses (with a small loader) | Hydra is powerful but adds complexity; revisit if sweeps grow |
| Lint/format | `ruff` (lint + format) | Single tool |
| Types | `mypy` on `gt.data`, `gt.eval` (strict where cheap) | Catch schema/units bugs |
| Tests | `pytest`, `hypothesis` for metric/frame property tests | — |
| CI | GitHub Actions (free for public repos): lint, unit tests, a 30-second "tiny pipeline" smoke test | MuJoCo wheels are available for Linux CI (verify at setup) |
| Pre-commit | ruff, end-of-file, large-file guard (> 5 MB blocked) | Keep data out of git |

## 3. Testing strategy

| Layer | What is tested | Examples |
|---|---|---|
| Units/frames | Pure functions | world→object frame round-trip; angle wrapping; Δpose composition |
| Sim | Physics sanity, determinism | object at rest after settle; pushing at the CoM through the centre gives ~no rotation; seed → identical result |
| Data | Schema, QA, splits | Parquet round-trip; split disjointness; manifest hashes |
| Models | Shapes and invariances | permutation invariance of the context encoder (shuffle → same output); k=0 path; mixture NLL matches a closed form for K=1 |
| Metrics | Against hand-computed values | coverage of a known Gaussian = nominal; AUROC on synthetic data |
| Active | Selector logic | the disagreement selector picks the planted high-variance candidate |
| Smoke | End to end | generate 50 episodes → train 100 steps → evaluate → active loop 2 steps, all in under 60 s on CPU |

Target coverage: high for `data`, `eval`, `utils`; pragmatic for `models` and `sim`.

## 4. Reproducibility mechanics
- `gt.utils.seeding.seed_everything(seed)` (python, numpy, torch, MPS).
- Each run directory: `runs/<exp>/<timestamp>-<shortsha>/` with `config.resolved.yaml`, `env.txt` (`pip freeze`/`uv pip freeze`, platform), `data_manifest_hash`, `metrics.jsonl`, `checkpoint_best.pt`.
- Results committed to `reports/results/*.json` only from frozen configs.
- Dataset versions are immutable: `v0.1`, `v0.1.1`… A version bump is required for any generator change.

## 5. Coding conventions
- SI units in code. Names carry units where ambiguous (`force_n`, `dist_m`).
- No hidden θ ever passes through model `forward` unless the model is explicitly an oracle (type-separated batch fields: `batch.obs` vs `batch.privileged`).
- Small, pure functions in `eval` and `active`. Side effects only in `scripts/`.
- No secrets in the repo. HF/W&B tokens come from environment variables only.

## 6. Git workflow
- `main` is always runnable. Feature branches per milestone (`m1-sim`, `m2-data`, …).
- Commits are small. Tag `freeze-eX` before running test-split evaluations.
- Releases are tagged `v0.1.0` with a GitHub release note that links to the HF artefacts.
- **Note:** the folder is not yet a git repository. `git init` is part of M1 (owner approval needed for creating a remote/public repo, Q-13).

## 7. Definition of done (per PR / milestone)
- Tests pass locally and in CI. Ruff is clean.
- Docs are updated (README section or the relevant planning doc).
- Any new decision is logged in `12_TECHNICAL_DECISION_LOG.md`.
- Any results are produced by a script, not a notebook. Notebooks are allowed in `notebooks/` for exploration only and are never the source of reported numbers.
