# 15 — Execution Roadmap

**Revision 3 (2026-12-27):** rebuilt around beating ContextWorld (D-164 to D-168). The old roadmap is in `docs/archive/2026-12-27_before_contextworld/`. Details and targets: [`20_CONTEXTWORLD_PLAN.md`](20_CONTEXTWORLD_PLAN.md).

## 1. Order of work

| Step | Content | Where | Done when |
|---|---|---|---|
| **1. CW0 Prepare** | Shortcut checks, official scorer, harder friction test, novelty check, pre-registration | Laptop | Independent review passed |
| **2. Phase 0 finish** | Only what Paper 1 needs (`19_…` §10) | Laptop, alongside steps 1 and 3 | Paper 1 results reviewed |
| **3. CW1 Reproduce** | Time a run; reproduce baseline and COJA | GPU | Close to reported numbers |
| **4. CW2 Compare ideas** | Tracks A and B on damping and friction | GPU | A winner on Development |
| **5. CW3 All nine tasks** | Best version, 3 runs each | GPU | Recipe frozen |
| **6. CW4 Final exam** | Test opened once; harder friction test | GPU | Claims reviewed |
| **7. CW5 Finish** | Demo, release, Paper 2 | Laptop | Owner approves publishing |

If the two laptop jobs compete, CW0 goes first.

## 2. Needed from the owner
- GPU: which one, and how many hours.
- One "go" before the first training run.
- D-116 (licence) before releasing the model.
- Approval before anything is published outside GitHub.

## 3. After ContextWorld (postponed, not deleted)
Lab world model with touch and force; choosing experiments; memory across meetings; control and the robot arm (D-162); real-world checks; browser lab; simple insides; bottle flip. The owner decides which, if any, once Paper 2 is done.

## 4. Showable results on the way
| After | What there is to show |
|---|---|
| CW0 | Which benchmark tasks can be solved without learning, and a harder friction test |
| Phase 0 | Paper 1: which touches reveal which hidden properties |
| CW2 | First evidence for or against our idea |
| CW4 | Full score table |
| CW5 | Model, demo, Paper 2 |

No calendar dates are set: GPU access and the owner's hours are unknown (Q-201).
