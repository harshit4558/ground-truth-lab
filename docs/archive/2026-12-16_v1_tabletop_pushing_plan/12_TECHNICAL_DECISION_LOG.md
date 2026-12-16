# 12 — Technical Decision Log

**Statuses:** **AGREED** (owner decided in conversation) · **PROPOSED — needs approval** · **OPEN** (question with no proposal yet, or the owner must supply information) · **SUPERSEDED**.
Format: ID · decision · status · date · rationale · alternatives considered · consequences.

---

## 1. Decisions

| ID | Decision | Status | Date | Rationale | Alternatives | Consequences |
|---|---|---|---|---|---|---|
| D-001 | Pause the startup; build Ground Truth as an open research/portfolio project | **AGREED** | 2026-12-16 | Owner needs more market research; focusing on jobs | Continue startup | Commercial scope removed |
| D-002 | Publish outputs on Hugging Face | **AGREED** | 2026-12-16 | Owner's stated goal | GitHub only | Licences must allow release |
| D-003 | Build a physical *world model* in the direction of the owner's six capabilities (experiments, internal physics, hidden properties, multiple futures, transfer, curiosity) | **AGREED** | 2026-12-16 | Owner's stated preference | Narrow push-prediction only | v0.1 covers all six at small scale (`01_…` §5) |
| D-004 | Task = single-object **tabletop pushing** with randomised hidden physics; simulator = **MuJoCo** | PROPOSED — needs approval | 2026-12-16 | Matches the context docs' first task; matching real datasets exist; MuJoCo is free, fast, runs on M1 | PyBullet (less maintained), Isaac/ManiSkill (GPU-oriented, heavier), Pymunk 2-D (simpler but no 3-D contact, no tipping), Brax/MJX (JAX; unnecessary at this scale) | Shapes all downstream design |
| D-005 | Generate our own simulated training data | **AGREED** | 2026-12-16 | Needed for ground-truth θ and closed-loop experiments; standard practice | Public data only (unsuitable, see `04_…`) | Dataset becomes a release artefact |
| D-006 | Train on **both sim and real** data, splitting real data **by object** | **AGREED** | 2026-12-16 | Owner decision; enables the A/B/C sim→real study | Sim only | Real-data licence matters for weight release |
| D-007 | v0.1 uses **low-dimensional state input** (poses, shape descriptor); **images deferred to v0.2** | PROPOSED — needs approval | 2026-12-16 | Isolates physics inference from perception; fits 8 GB/12 GB-disk; owner's "Observe: images, video, depth" is kept for v0.2 | Images from day 1 (higher risk, slower, disk-bound) | Not a pixel world model in v0.1; README must say so |
| D-008 | Include a **pusher-force observation channel** (with ablation) | PROPOSED — needs approval | 2026-12-16 | Identifiability (`01_…` §7); MIT Push has force | Kinematics only | Tests H2; demo must explain force |
| D-009 | Model = permutation-invariant **context set encoder + cross-attention + mixture-density head + deep ensemble** | PROPOSED — needs approval | 2026-12-16 | Meets ideas 1/3/4/6; small; established components | ANP only, GP, recurrent history encoder, JaCA-style, pixel models (`03_…` §2) | Baselines B4/B5/B7 cover alternatives |
| D-010 | No auxiliary θ-supervision in the main model (probes post-hoc only) | PROPOSED — needs approval | 2026-12-16 | Keeps sim and real training consistent; avoids sim-specific bias | Auxiliary loss on — faster learning in sim | Ablation possible later |
| D-011 | Ensemble size M = 5; mixture K = 3 (tuned on val) | PROPOSED | 2026-12-16 | Common defaults; compute OK | M=3/10; MC dropout | ~5× training cost |
| D-012 | Output in **object frame** as (Δx, Δy, Δθ); diagonal vs full covariance decided by val NLL | PROPOSED | 2026-12-16 | Matches Omnipush benchmark; frame invariance | World frame | — |
| D-013 | Primary curiosity criterion = **epistemic** (ensemble disagreement / BALD), not total variance | PROPOSED | 2026-12-16 | Avoids aleatoric "noisy-TV" trap | Total variance (kept as baseline) | — |
| D-014 | Primary real dataset = **MIT Push**; Omnipush optional if recovered | PROPOSED — needs approval | 2026-12-16 | MIT Push available; Omnipush data corrupted per its page; FTP unreachable | Omnipush only (blocked) | Licence issue for weight release (Q-14) |
| D-015 | Pre-registered metrics/thresholds (`06_…`), including H3/H4/H5 thresholds | PROPOSED — needs approval | 2026-12-16 | Prevents post-hoc goal-moving | No thresholds | Thresholds are judgement calls; owner can amend before M3 |
| D-016 | Tooling: uv + pyproject, ruff, pytest, plain YAML configs, GitHub Actions | PROPOSED | 2026-12-16 | Simple, free, reproducible | conda env file; Hydra | — |
| D-017 | First implementation milestone = **M1 (sim + E0 identifiability)** | PROPOSED — needs approval | 2026-12-16 | Cheapest test of the riskiest assumption | Start with the model | — |

## 2. Open questions (need owner input)

| ID | Question | Blocks | Planner's default if unanswered |
|---|---|---|---|
| Q-01 | Hours per week available; target completion date? | Calendar plan | Effort-based plan only |
| Q-02 | Approve D-004: single-object tabletop pushing in MuJoCo? | M1 | — (must answer) |
| Q-03 | Approve state-based v0.1, images in v0.2 (D-007)? | M1 | — (must answer) |
| Q-04 | Which hidden parameters are in scope for v0.1: {CoM, μ_p} only, or also {m, μ_s}? | M1 design | All four, subject to E0 |
| Q-05 | Force channel in default observations (D-008)? | M1/M2 | Yes, with ablation |
| Q-06 | Push modes in v0.1: slow only / slow + constant-force / + strike? | M1 | Slow + constant-force; strike as extension |
| Q-07 | Object memory (idea "persistent world") in v0.1 or v0.2? | M5 scope | v0.2 (stretch) |
| Q-08 | Will the owner email the Omnipush authors about backups? | M6 (optional) | Proceed without Omnipush |
| Q-09 | Real-data split: held-out shapes, held-out surfaces, or both? | M6 | Both, reported separately |
| Q-10 | Code licence: MIT or Apache-2.0? Dataset licence: CC BY 4.0? | M7 | Apache-2.0 / CC BY 4.0 |
| Q-11 | Use Weights & Biases (external service, account needed) or local logging only? | M3 | Local only |
| Q-12 | New Python env via `uv` or conda? (base Anaconda env will not be modified) | M1 | `uv` |
| Q-13 | Create a public GitHub repo now, or keep local until release? | M1 | Local git until owner chooses |
| Q-14 | If MIT Push has no explicit licence: publish real-fine-tuned weights or not? | M7 | Sim-only weights public; real results reported |
| Q-15 | Confirm public disclosure of the active-experimentation idea is acceptable (IP; startup paused) | M7 | Must answer before release |
| Q-16 | Free ≥ 10 GB disk or use an external drive? | M2 | Must resolve before M2 |
| Q-17 | Approve the proposed H3/H4/H5 thresholds (D-015)? | M3 | Use as proposed |

## 3. Change procedure
Any change to an AGREED or approved decision gets a new row (new ID), and the old row is marked SUPERSEDED with a link. Changes to metrics or thresholds after a `freeze-*` tag must be disclosed in the technical report.
