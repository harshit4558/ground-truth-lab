# 15 — Execution Roadmap

**Revision 3 (2026-12-27):** rebuilt around beating ContextWorld (D-164 to D-168); updated 2026-12-30 for our own model only (D-169). The old roadmap is in `docs/archive/2026-12-27_before_contextworld/`. Details and targets: [`20_CONTEXTWORLD_PLAN.md`](20_CONTEXTWORLD_PLAN.md).

## 1. Order of work

| Step | Content | Where | Done when |
|---|---|---|---|
| **1. CW0 Prepare** | Shortcut checks, official scorer, harder friction test, design of our own model, novelty check, pre-registration | Laptop | Independent review passed |
| **2. Phase 0 finish** | Only what Paper 1 needs (`19_…` §10) | Laptop, alongside steps 1 and 3 | Paper 1 results reviewed |
| **3. CW1 First build** | Time a run; train our own plain model on friction | GPU | Trains stably and clearly beats guessing |
| **4. CW2 Improve** | Our ideas on damping and friction | GPU | Stop-or-continue check at about 125 hours, on Development; the owner decides |
| **5. CW3 All nine tasks** | Best version, 3 runs each | GPU | Recipe frozen |
| **6. CW4 Final exam** | Test opened once; harder friction test | GPU | Claims reviewed |
| **7. CW5 Finish** | Demo, release, Paper 2 | Laptop | Owner approves publishing |

If the two laptop jobs compete, CW0 goes first.

## 2. Needed from the owner
- GPU: which one, and approval of the budget (working figure: 360 A10 hours).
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
