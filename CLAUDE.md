# CLAUDE.md: Ground Truth Lab

Read `HANDOVER.md` first: it has the current state and the exact next step.

## Owner rules (binding)
- **Phase 0 only** (approved D-130/D-136/D-137 with conditions S1–S4, `docs/planning/19_PHASE_0_SPECIFICATION.md` §9). No neural world-model architecture, no large-scale data generation, no model training. No paid infra, no large downloads.
- Don't make major strategic decisions for the owner; propose and log them in `docs/planning/17_DECISION_LOG.md`.
- Never fabricate references or present assumptions as facts. Label VERIFIED / ESTIMATE / PROPOSED.
- **Pre-register** study criteria in the report *before* running. Never change criteria after seeing results; log deviations with reasons.
- **Independent review at two checkpoints** (owner, 2026-12-20). Use a fresh subagent that sees only the files, not the main conversation's reasoning. Brief it to find what is wrong or missing.
  - (1) **Before freezing any pre-registration.** Ask: can this design measure what it claims? Check for missing information in summaries, sentinel blind spots, and untested regimes.
  - (2) **Before reporting results.** Ask: do the numbers support each claim?
  - Record the review and how each point was handled in the report. Code changes use `/code-review`. No separate planner or builder agents.
- Every Phase 0 report carries the S4 scope statement (results describe in-principle learnability in the simulator, not evidence the model can learn it).
- Commit only when asked or when continuing an approved push workflow. Commit author must be the GitHub noreply address (repo-local git config is set). Business docs in `context/*.docx|pdf` stay out of git.
- Scientific reliability comes before expanding features (owner, 2026-12-16).

## Environment
- `uv` venv at `.venv` (Python 3.12, MuJoCo 4.1.0, numpy, scipy). Run: `.venv/bin/python -m pytest tests -q`, `.venv/bin/ruff check src tests scripts`, `.venv/bin/ruff format src tests scripts` (line length 120).
- No torch in Phase 0 (plan + only ~13 GB free disk). Estimators are pure numpy.
- multiprocessing.Pool must run from a script file (not stdin) on macOS; run scripts from repo root (`PYTHONPATH=scripts` if importing another script).

## Layout
- `src/gt/lab/`: spec, MJCF builder, LabSim, primitives, runner (layered logs, R-CONT replay), generator.
- `src/gt/analysis/`: `noise.py` (sensor-noise model), `estimators.py` (MDN + ABC-reg, SBC, contraction, verdicts), `validation_problems.py` (known-answer problems).
- `scripts/`: study scripts (`p0_*`). `reports/p0/`: findings log, study reports, noise model.
- `docs/planning/00–19`: plan; 17 = decision log; 18 = identifiability method; 19 = Phase 0 spec.
