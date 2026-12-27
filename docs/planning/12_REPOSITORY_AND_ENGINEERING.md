# 12 — Repository & Engineering Architecture

> **Updated 2026-12-27 (D-164 to D-168):** the main goal is now to beat ContextWorld; see [`20_CONTEXTWORLD_PLAN.md`](20_CONTEXTWORLD_PLAN.md), which wins wherever the two disagree. ContextWorld code goes in its own package with its own environment, so the Phase 0 tools stay free of torch.

**Status:** PROP.

---

## 1. Layout

```text
ground-truth/
├── README.md                 # hero GIF, what/why, results, demo link, reproduce
├── LICENSE  CITATION.cff  pyproject.toml  uv.lock
├── context/                  # original dossier (unchanged)
├── docs/
│   ├── planning/             # this package
│   ├── archive/              # superseded plans
│   ├── literature/           # reading notes per paper (verified citations)
│   └── report/               # technical report sources
├── configs/                  # lab/, data/, model/, exp/, viz/
├── src/gt/
│   ├── lab/                  # MJCF builder, objects, properties, relations, rules, primitives, safety, truth
│   ├── data/                 # generation, schema, shards, re-render loader, splits, QA
│   ├── perception/           # L1 segmenter + object encoder; L2 slots
│   ├── model/                # belief module, dynamics transformer, heads, ensembles
│   ├── memory/               # object memory, prior network, change detection
│   ├── experiment/           # candidates, EIG, selectors X0–X6, cost/safety
│   ├── planning/             # CEM/MPPI, tasks
│   ├── continual/            # replay, consolidation
│   ├── baselines/            # ladder (CTXFREE, PREFIX, LONGHIST, SCENE, SCENE-U, NRI, MONO, OC, EST), GNN-ENS, JAC (opt.), REF-SYSID
│   ├── eval/                 # metrics, protocols, bootstrap, probes, reports
│   ├── viz/                  # rerun logging, compositor, reels
│   └── export/               # ONNX export + parity tests
├── scripts/                  # thin CLIs for every stage
├── tests/                    # mirrors src/gt
├── web/                      # browser demo (TypeScript, MuJoCo WASM, ONNX Runtime Web, three.js)
├── notebooks/                # exploration only; never the source of reported numbers
├── splits/  reports/{results,figures,videos}/
└── data/  runs/              # git-ignored
```

## 2. Tooling
| Concern | Choice | Notes |
|---|---|---|
| Python env | `uv` + `pyproject.toml` + lockfile, Python 3.11/3.12 | Don't modify the base Anaconda env (D-120) |
| Deep learning | PyTorch (MPS locally, CUDA in cloud) | torch 2.8.0 present locally (FACT) |
| Simulation | `mujoco` Python bindings (pin version) | not yet installed (FACT) |
| Config | YAML + dataclass schemas | Hydra only if sweeps become complex |
| Lint/format/types | ruff; mypy on `lab`, `data`, `eval`, `experiment` | |
| Tests | pytest (+ hypothesis for math/frames) | |
| CI | GitHub Actions: lint, unit tests, 60-s smoke pipeline (tiny world → train 50 steps → evaluate → record 1 clip), ONNX parity test | Free for public repos ○ |
| Web | TypeScript + Vite; `@mujoco/mujoco`, `onnxruntime-web`, `three` | versions pinned |
| Visualisation | `rerun-sdk` pinned to the web-viewer version ✔ | |
| Experiment tracking | local JSONL + TensorBoard; W&B optional (D-118) | |

## 3. Engineering rules
- **Truth isolation:** `gt.lab.truth` is importable only by `gt.eval`, `gt.viz` and baselines marked `oracle`. Enforced by an import-linter test.
- **Determinism:** seeded world generation; a regeneration test on sampled episodes.
- **Units:** SI in code; suffixes on ambiguous names (`force_n`, `mass_kg`).
- **No silent results:** numbers in docs/README come only from `reports/results/*.json`, produced by scripts at a tagged commit.
- **Cloud parity:** the same package runs on M1 (MPS/CPU) and Kaggle/Colab (CUDA). One `scripts/cloud_bootstrap.sh` sets up an ephemeral session.
- **Large files:** never in git. Pre-commit blocks files > 5 MB, except `web/` model files tracked via HF Hub download at build time.

## 4. Testing strategy
| Layer | Examples |
|---|---|
| Lab | stacking stability; sliding deceleration ≈ μg; drop bounce vs restitution; attachment constraint holds; safety filter rejects out-of-envelope actions |
| Data | schema round-trip; re-render equals the original frame; split disjointness; manifest hashes |
| Model | permutation invariance of evidence aggregation; belief variance non-increasing with evidence (Bayesian aggregation); k=0 path; ensemble shapes |
| Experiment | EIG ≥ 0; EIG ≈ 0 for an uninformative action in a synthetic model; selector picks a planted informative action |
| Memory | retrieval of the same object; fusion math; change-detection trigger on a synthetic shift |
| Eval | metrics vs hand-computed values; bootstrap reproducibility |
| Export | ONNX vs PyTorch outputs within tolerance |
| Web | headless browser test: scene loads, one prediction runs (Playwright, optional) |

## 5. Git workflow
`main` is always runnable, with phase branches. `freeze-<exp>` tags before test evaluation. Releases `v1.0.0` (single coherent release; intermediate tags only mark milestones, `15_…`). The folder is **not yet a git repo** (FACT). `git init` happens in Phase 0. A public GitHub remote needs owner approval (D-121).
