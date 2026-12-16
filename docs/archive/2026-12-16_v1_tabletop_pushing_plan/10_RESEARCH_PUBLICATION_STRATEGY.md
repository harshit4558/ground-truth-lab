# 10 — Research & Publication Strategy

**Status:** AGREED: publish on Hugging Face. PROPOSED: everything else. Follows the principles in `context/05_Research_and_Publication_Plan.md`.

---

## 1. Release artefacts (v0.1.0)

| Artefact | Where | Contents | Gate |
|---|---|---|---|
| Code | GitHub (public; Q-13) | full repo, configs, scripts, tests | M7 |
| Sim dataset | HF Datasets | Parquet + manifest + dataset card | M2 (can be released earlier as v0.1-preview, owner choice) |
| Model weights | HF Hub | ensemble checkpoints (main config), model card | M7; licences OK |
| Demo | HF Space | interactive "curious pusher" | M7 |
| Technical report | repo `docs/technical_report.md` + PDF; optional arXiv | full write-up | M7 |
| Blog/thread | owner's channels | short summary with figures and limitations | after M7 |

## 2. Contribution framing (to revise after results)

**Candidate title:** *"Push to Know: Curiosity-Driven Inference of Hidden Physics with a Small Probabilistic World Model"* (PROPOSED, placeholder).

**Candidate contributions:** each is conditional on results and labelled with the evidence state at release:
1. An open simulator + dataset for pushing with randomised hidden physics, **with ground-truth parameters and an identifiability analysis** of which push types reveal which parameters.
2. A small in-context probabilistic world model (set encoder + mixture + ensemble), evaluated for calibration rather than accuracy alone.
3. A controlled comparison of experiment-selection strategies (random, fixed, variance, disagreement, mutual information, mode-aware, oracle) for physical inference.
4. Sim-to-real evaluation on real robot pushing data.

**What we will explicitly not claim:** novelty of in-context physical inference (prior: JaCA, HyperDynamics, PhyPush, ANP on Omnipush), novelty of ensembles or BALD, "understanding physics", "general world model", "state of the art" (without a fair comparison).

## 3. Related work to cover in the report

| Area | Key references (verification status) |
|---|---|
| World models | Ha & Schmidhuber 2018 (arXiv 1803.10122); DreamerV3 (Hafner et al. 2023, arXiv 2301.04104); TD-MPC2 (arXiv 2310.16828) [prior knowledge, not re-verified this session] |
| Pushing mechanics | Mason 1986 (IJRR); Goyal, Ruina & Papadopoulos 1991 (limit surface); Lynch & Mason 1996 [prior knowledge] |
| Learned pushing / data | Yu et al. 2016 MIT Push (arXiv 1604.04038) ✔; Bauza & Rodriguez 2017 GP pushing (arXiv 1704.03033) ✔ (linked from dataset page); Kloss et al. (arXiv 1710.04102) ✔; Bauza et al. 2019 Omnipush (arXiv 1910.00618) ✔ |
| Hidden-physics inference | JaCA (arXiv 2612.16033) ✔ partial read; PhyPush (arXiv 2605.26284) ✔ search; HyperDynamics (arXiv 2103.09439) ✔ search; Physion++ (arXiv 2306.15668) ✔; OneWorld (arXiv 2609.30946) ✔ search; RMA (arXiv 2107.04034) [prior knowledge] |
| Active / curious learning | Active tactile perception via belief-space control (arXiv 2312.00215) ✔ search; ConfAL-WM (arXiv 2608.25572) ✔ abstract; Plan2Explore (arXiv 2005.05960), ICM (Pathak et al. 2017, arXiv 1705.05363), BALD (arXiv 1112.5745), interactive perception survey (Bohg et al. 2017, arXiv 1604.03670) [prior knowledge] |
| Uncertainty | Deep ensembles (arXiv 1612.01474); PETS (arXiv 1805.12114); calibrated regression (arXiv 1807.00263); MDNs (Bishop 1994) [prior knowledge] |
| Meta-learning dynamics | Neural Processes (arXiv 1807.01622); ANP (arXiv 1901.05761); Nagabandi et al. (arXiv 1803.11347) [prior knowledge] |
| Object-centric (v0.2) | Interaction Networks (arXiv 1612.00222); C-SWM (arXiv 1911.12247); Slot Attention (arXiv 2006.15055) [prior knowledge] |

✔ = located or read during this planning session (2026-12-16). "[prior knowledge]" = cited from the planner's knowledge and **must be verified** before the report is written (task in M7). A full literature review is a **M7 prerequisite**, and a light review should also happen at M4 to catch new work.

## 4. Claim discipline
Use the evidence-state wording table in `context/05…` §7 verbatim. Every README/report claim carries one of: Implemented / Run / Measured / Planned / Hypothesis (`context/03…` §10).

## 5. Licensing checklist (before any release)

| Item | Current status | Action |
|---|---|---|
| Our code | Q-10 (MIT vs Apache-2.0) | Owner decides |
| Our sim dataset | PROPOSED CC BY 4.0 | Owner decides |
| Model weights trained on sim only | same as dataset | — |
| Weights trained/fine-tuned on MIT Push | Dataset licence **not stated** | Release only sim-only weights publicly, OR obtain permission, OR release fine-tuned weights with a clear note after checking terms. **Needs decision (Q-14)** |
| Weights trained on Omnipush | CC BY 4.0 → allowed with attribution | if data recovered |
| MIT Push shape meshes in our sim (C′) | Licence not stated | Check before redistributing replica meshes; we may publish only dimensions |
| Dependencies | MuJoCo (Apache-2.0 — verify at setup), PyTorch (BSD-style) | Record in NOTICE |
| Patent considerations | `context/05…` §8 flags public disclosure | **Owner decision (Q-15):** the startup is paused. Confirm public disclosure of the active-experimentation idea is acceptable |

## 6. Venues (optional, only if results justify)
- Workshop papers at robot-learning or ML conferences (e.g. CoRL/NeurIPS/ICLR workshops on world models, robot learning or uncertainty). Deadlines and fit must be checked when results exist.
- arXiv preprint: first-time submitters in some categories need an endorsement (check at the time).
- No paper is promised (`context/05…` §2).

## 7. Release sequence
Follows `context/05…` §9: freeze → test → licence review → secrets scan → clean-environment reproduction → publish code/report → publish weights → tag → announce → track issues without silently changing reported results.
