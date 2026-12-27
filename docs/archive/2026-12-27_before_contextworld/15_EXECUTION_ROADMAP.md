# 15 — Execution Roadmap

**Revision 2 (2026-12-16), owner review point 5.** The effort estimate was redone bottom-up after adding relations/scene graph, counterfactuals, the identifiability/ambiguity study and real-world validation.
**Status:** PROP. One coherent project ending in one release (v1.0.0). Phases are checkpoints, not product versions.

**What a "day" means:** one focused working day (~6 h) of project progress. Claude writes most of the code and analysis. The owner reviews, approves decisions, runs cloud sessions, and performs the real-world experiment. Days are **elapsed project-days with review cycles included**, not hours of typing. **All durations are ESTIMATES.** Research schedules routinely overrun, so both P50 (median-likely) and P90 (pessimistic but plausible) are given.

---

## 1. Phases and effort

| Phase | Content | P50 days | P90 days | Gate / acceptance |
|---|---|---|---|---|
| **P0 Foundations, Lab & identifiability** | Spec in `19_…` (rev. 3: exact-replay logging, statistical identifiability) | 14 | 21 | HP0-1..HP0-7 verdicts; reports; first lab video |
| **P1 Data engine** | Logging, sharded storage, re-render loader, splits, QA, D-RAND/D-SCRIPT/counterfactual generation; literature pass #2 | 6 | 10 | QA green; re-render == original; disjoint splits; throughput measured |
| **P2 World model core (L0)** | Relational belief model (environment/object/relation levels, explaining-away mixture); baseline ladder (CTXFREE, PREFIX, LONGHIST, SCENE, SCENE-U, NRI, MONO, ORACLE); E1–E4, E14 counterfactuals | 18 | 28 | E1 oracle-gap gate; E2–E4, E14 verdicts |
| **P3 Experimentation** | EIG over property **and relation** beliefs; selectors (random, checklist, disagreement, entropy, γ-progress, coverage, EIG, ORACLE); ambiguity sub-tests; planner + tasks; relation discovery (E5, E6, E10) | 15 | 22 | E5/E6/E10 verdicts |
| **P4 Memory, transfer, continual** | E7–E9 | 10 | 14 | verdicts |
| **P5 Perception** | L1 (E11), L2 time-boxed (E12) | 18 | 28 | H8 verdict; L2 pass or documented fallback |
| **P6 Benchmark hardening** | Seeds, ablations, external baselines, failure galleries, benchmark freeze; literature pass #3 | 8 | 12 | All primary comparisons with ≥ 3 seeds |
| **PC Control & manipulation** (D-162; placement PROPOSED) | Use the world model to choose and carry out actions: robot arm and hand, throw-and-release, objects with moving contents. Target demo: bottle flip with an unknown amount of water | not estimated | not estimated | Criteria to be written before it starts |
| **P7 Visualisation & demo** | Recordings/reels (rolling from P2); browser demo | 12 | 18 | Demo works on 3 desktop browsers; parity test |
| **P8 Real-world validation** | Track R1 (MIT Push offline), Track R2 (owner tabletop, human-in-the-loop) (`04_…` §7) | 7 | 12 | E13 verdict (H12), reported regardless of outcome |
| **P9 Report & release** | Report, cards, licences, clean-clone reproduction, publish | 8 | 12 | Ready-to-publish criteria (`10_…`) |
| **Sum** (without PC) | | **116** | **177** | |

**Changes from revision 1 (80–126 days):**
- The P0 spec grew (+4/+6).
- P2 gained relation/hierarchy/counterfactual work and a wider baseline ladder (+3/+10).
- P3 gained relation EIG and the ambiguity tests (+3/+7).
- Real-world validation is now an explicit phase (+7/+12).
- The remaining phases moved slightly.

The revision-1 figure was **optimistic**: it had no contingency and the scope was smaller.

**Overlap:** P5 (cloud GPU) overlaps P3–P4 (local CPU), and P7 recordings run alongside. So elapsed time is ≈ 85–90% of the summed effort: **P50 ≈ 102 days, P90 ≈ 158 days of elapsed project time.** (Rev. 3 adds ~2–3 days in P0. Identity inference and the EIG estimator suite fit inside the existing P3/P4 ranges with less slack.)

**Calendar illustration:**

| Owner availability | P50 | P90 |
|---|---|---|
| ~15 focused h/week | ≈ 41 weeks | ≈ 63 weeks |
| ~30 h/week (full time) | ≈ 20 weeks | ≈ 32 weeks |

## 2. Showable checkpoints (the project is presentable at each)
| After | Showable artefact |
|---|---|
| P0 | Lab video + identifiability/ambiguity report (a standalone technical write-up) |
| P2 | First model results + belief/futures recordings |
| P3 | "Agent designs experiments" recordings + EIG vs baselines figure |
| P5 | Pixel-input system |
| P7 | Interactive browser demo |
| P8 | Real-world validation video |
| P9 | Full release |

```mermaid
gantt
    title Ground Truth: phase sequence (P50 effort days)
    dateFormat X
    axisFormat %s
    section Science
    P0 Lab & identifiability  :p0, 0, 14
    P1 Data engine            :p1, after p0, 6
    P2 World model core (L0)  :p2, after p1, 18
    P3 Experimentation        :p3, after p2, 15
    P4 Memory & transfer      :p4, after p3, 10
    P5 Perception (L1→L2)     :p5, after p2, 18
    P6 Benchmark hardening    :p6, after p4, 8
    section Visuals
    P7 Recordings & demo      :p7, after p2, 45
    section Reality & release
    P8 Real-world validation  :p8, after p6, 7
    P9 Report & release       :p9, after p8, 8
```

## 3. Critical path
P0 identifiability (HP0-2/4) → E1 oracle gap → E2 beliefs → E5 experimentation → P6 freeze → P8 real-world → P9 release. P5 and the browser demo are parallel tracks with documented fallbacks.

## 4. Dependencies on the owner
- **Before P0:** approve D-130 (Phase 0 spec, rev. 3), D-136 (identifiability method), D-137 (logging spec) and the provisionally approved D-101/D-105/D-106/D-107/D-120/D-121; D-124 (property space kept in full, final set after P0).
- **Before P1:** disk solution (D-122).
- **Before P2:** D-104 (readable beliefs), D-115 (thresholds), D-118 (W&B).
- **Before P5:** Kaggle account and quota check (D-123, Q-206); optional paid GPU (D-119).
- **Before P7:** D-112, D-113.
- **Before P8:** D-128 (real-world tracks), plus approval to download MIT Push (size checked first).
- **Before P9:** D-116 (licences), D-117 (IP).

## 5. Keeping the ambition without silent cuts
| Ambitious element | Risk | Plan |
|---|---|---|
| Relation/scene-graph beliefs with explaining-away | New design, hardest part (R-22) | Start with relation types in isolation (single pair), then scale. NRI-style baseline guarantees a reference |
| Unsupervised slots (L2) | Known difficulty | Time-boxed; L1 fallback; both reported |
| Browser demo | Engineering | Optional P0 smoke test; recordings fallback built early |
| Real-world validation | Human execution noise; small n | Two tracks; reported honestly at small scale |
| Timeline | Owner time; research overrun | P50/P90 given; showable checkpoints (§2); scope changes go through the decision log, **never silently** |

## 6. Recommended first milestone
**P0 as specified in `19_PHASE_0_SPECIFICATION.md`.** No GPU, no downloads beyond Python packages (< 0.5 GB), no training. It tests the riskiest physical assumptions and produces the first visual artefact.
