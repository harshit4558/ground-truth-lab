# CLAUDE.md: Ground Truth Lab

Read `HANDOVER.md` first: it has the current state and the exact next step.

## Owner rules (binding)
- **Main goal: beat ContextWorld** (owner, 2026-12-27; D-164 to D-169) **with our own model, built from zero: no LeWM or COJA inside** (owner, 2026-12-30). The plan is `docs/planning/20_CONTEXTWORLD_PLAN.md`; it wins over older planning documents. Don't start postponed work unless asked.
- **No model training yet.** It starts only when CW0 has passed, the GPU is confirmed and the owner says go. No paid infra without approval. Large data goes on the GPU machine, not the laptop.
- **ContextWorld rules:** choose on Development only; don't download or open any `test/` split before stage CW4; always report the copy trick and COJA's published scores beside ours.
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
- No torch in the Phase 0 environment; estimators are pure numpy. ContextWorld code gets its own environment. Its downloaded files are untrusted: read them with `python -I`.
- multiprocessing.Pool must run from a script file (not stdin) on macOS; run scripts from repo root (`PYTHONPATH=scripts` if importing another script).

## Layout
- `src/gt/lab/`: spec, MJCF builder, LabSim, primitives, runner (layered logs, R-CONT replay), generator.
- `src/gt/cw/`: our ContextWorld model (needs PyTorch: `runs/contextworld/cwenv`). Tests: `scripts/test_cw.sh`. GPU stages: `scripts/cw1.py`.
- `src/gt/analysis/`: `noise.py` (sensor-noise model), `estimators.py` (MDN + ABC-reg, SBC, contraction, verdicts), `validation_problems.py` (known-answer problems).
- `scripts/`: study scripts (`p0_*`; ContextWorld preparation `cw0_*`, run with `runs/contextworld/cwenv`). `reports/p0/`: findings log, study reports, noise model. `reports/cw/`: ContextWorld reports and pre-registrations.
- `docs/planning/00–21`: plan; **20 = ContextWorld plan (main)**; 21 = our own model design; 15 = roadmap; 17 = decision log; 18 = identifiability method; 19 = Phase 0 spec (§10 = what is left).
