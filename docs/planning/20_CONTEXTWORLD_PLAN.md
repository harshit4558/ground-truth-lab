# 20 — ContextWorld Plan (main goal)

**Status:** goal and two-track approach DECIDED by the owner (2026-12-27; D-164 to D-168). Numbers, gates and budgets below are PROPOSED until the pre-registration is reviewed. **Where this document and 00 to 16 disagree, this one wins.**
**Evidence:** [`brainstorms/contextworld/contextworld-v1.md`](../../brainstorms/contextworld/contextworld-v1.md). Labels: MEASURED (by us), REPORTED (by others, unchecked), ESTIMATE, PROPOSED.

---

## 1. Goal
> **Train a small world model that works out hidden physics from a short history and predicts what happens next, better than the best known result on every ContextWorld task.**

The product is a **predictor**: pictures and actions in, next state out, in the model's own internal numbers. Naming the property ("slippery, 90 % sure") is an extra readout. ContextWorld does not need it.

**At the end we have:** the trained model and code; scores on all nine tasks; our harder friction test; a demo with two identical-looking objects and two correct, different predictions; the paper.

## 2. Targets
Best known Test result per measure, from any model. All are REPORTED. "Copy" is the no-learning trick of repeating the second history picture.

| Task | Accuracy | History | NRE (lower is better) | What winning means |
|---|---|---|---|---|
| Motion damping | 79.88 | 81.84 | 0.237 | Beat all three. **Main target** |
| Contact friction | **91.0** (COJA; paper 86.13) | 92.77 | **0.297** (COJA; paper 0.429) | Beat all three |
| Arm mass | 91.02 | 93.55 | 0.031 | Beat all three |
| Gripper carry | 76.37 (copy: 99.6) | 84.57 | 0.271 (copy: 0.54) | Beat all three **and** the copy trick |
| Pusher displacement | 98.63 | 99.80 | 0.101 | Beat; little room |
| Speed | 98.44 | 98.44 | 0.030 | Beat; little room |
| Portal exit | 100 (copy: 100) | 100 | 0.128 (copy: 0.00) | Tie accuracy, beat the learned models' NRE. The copy trick cannot be beaten |
| Door | 100 | 100 | 0.022 | Tie accuracy, beat NRE |
| Action delay | 100 | 100 | 0.006 | Tie accuracy, beat NRE |

Rules for every claim:
1. The mean of at least 3 training runs, with the spread. Most of the best scores above are single runs.
2. "Beats" needs a gap larger than the uncertainty; the exact test is fixed in the pre-registration. Otherwise we say "matches".
3. One recipe for all nine tasks, trained once per task as the paper does. Any exception is stated.
4. Normal planning must not get clearly worse than the matching baseline.
5. Always show the copy trick and COJA beside our result.
6. Choose on Development. Open Test once, after freezing.
7. NRE is measured in each model's own internal space, so it is reported with accuracy, never alone.
8. The COJA friction result comes from the authors' August notes. Until we know its test files match the release, our own COJA run is the fair comparison.

**Secondary:** predicting several steps ahead. Reported models are worse than guessing the average future on nearly every task, so this is open ground.

## 3. Two tracks

| | Track A: COJA + ours | Track B: ours only |
|---|---|---|
| Base | LeWM (MIT), released PushT weights | Same base, so the comparison is fair |
| Twin-world loss | Yes, credited to its authors | **No** |
| Our parts (§4) | Added on top | Do all the work |
| Question | Do our parts improve the strongest known method? | Can we win without the twin trick? |
| Main risk | The gain is mostly COJA's | May not reach the bar |

Both are compared with the plain baseline and with COJA alone, under the same data, steps and seeds. Without "COJA alone", Track A could not show that our parts help.

## 4. Our candidate parts (hypotheses, nothing tested)

| ID | Idea | Why it might work | Honest status |
|---|---|---|---|
| **O1 Fine motion** | Feed the predictor small local changes between history pictures, not only one summary vector per picture | The clue is 1 to 2 px while the encoder reads 14 px patches (MEASURED gap) | Local features are common; novelty unchecked |
| **O2 Belief** | Turn the history into a short belief about the hidden physics, with uncertainty, and condition the prediction on it | Carries on our Phase 0 work; gives the readout and confidence | Context codes exist (LeMémoire, PhysiCalWorld); the calibrated uncertainty is the part to test |
| **O3 Informative data** | Use the Phase 0 method to choose training pushes that reveal the property, instead of repeating one push | The released friction data is one repeated push (MEASURED on 2,000 training episodes) | Closest to our own work. Adds data, so it is always reported separately from the released-data result |

**Not ours:** learning a property from one episode and using it in another is already done in [Scaling to Adapt](https://arxiv.org/abs/2611.38657). The ContextWorld authors also tried two versions on damping, and both failed (REPORTED). We may use the idea with credit.

A focused novelty check on O1 to O3 comes before the pre-registration.

**Inputs:** hidden values, simulator state and pair identifiers never enter the predictor (a ContextWorld rule). Any use of labels in a *training loss* is stated. The headline Track B result uses none.

## 5. Harder friction test (D-168)
**Why:** the released task is one push shown at different places and angles, so a high score could be memory of that push.

**What:** the same PushT world and twin design, with varied push direction, speed, contact point and block pose, and friction values between and beyond the two released ones. Report each kind of change separately.

**Checks before use:** the copy trick, the current picture alone and the action alone must all score about 50 %; the difference must be visible in the pictures; a method given true positions must be able to solve it. No model is needed for any of these.

It is an extra test. It never replaces the official score.

## 6. Stages and gates

| Stage | Where | Work | Pass before moving on |
|---|---|---|---|
| **CW0 Prepare** (part of Phase 0) | Laptop | Check all nine tasks for shortcuts; run the official scorer; build the harder friction test; novelty check; write the pre-registration | Independent review done; scorer reproduces the copy-trick result |
| **CW1 Reproduce** | GPU | Time one short run; plain LeWM, frozen encoder and COJA on friction | Close to the reported numbers. If not, fix this first |
| **CW2 Compare ideas** | GPU | Damping and friction, short runs: baseline, COJA, B with O1, O2, O1+O2, then A | At least one version beats COJA alone on damping, on Development |
| **CW3 All nine tasks** | GPU | Best version, 3 runs per task, plus baselines where needed | Recipe frozen on Development |
| **CW4 Final exam** | GPU | Open Test once; harder friction test; independent review of the claims | Numbers support each claim |
| **CW5 Finish** | Laptop | Demo, model release, paper | Owner approves publishing |

**Training starts only when** CW0 has passed, the GPU is confirmed and the owner says go.

**If it goes wrong:**
- CW1 fails twice: stop and report why.
- CW2: two honest redesigns at most. If neither beats COJA, continue with the best version and say so.
- Someone publishes a better score: update the targets table; keep the harder test and the confidence results.
- All nine cannot be won: report every task anyway. No task is dropped quietly.

## 7. Compute (ESTIMATE; replace after CW1 timing)
Working assumption: 200 hours on one A10. **This is not confirmed.**

Basis: an outside LeWM run of about 7.8M examples took "a few hours" on one rented GPU ([2608.10145](https://arxiv.org/abs/2608.10145)). We read that as 3 to 6 hours; its speed relative to an A10 is unknown.

| Recipe | Examples per run | Hours per run | 9 tasks x 3 runs, one method |
|---|---|---|---|
| Short (8,192 steps of 128) | about 1M | 0.4 to 0.8 | 11 to 22 h |
| Paper's mixed stage (34,830 steps of 1,024) | about 36M | 14 to 28 | **370 to 740 h** |

**So 200 hours cannot pay for the paper's full recipe on all nine tasks.** The short recipe fits easily, but COJA on friction reached 81 % with it against 91 % with the full one (REPORTED; the starting point also differed). CW1 and CW2 must find the cheapest recipe that keeps most of the gain. The harder tasks get the longer runs.

Proposed split: CW1 25 h, CW2 65 h, CW3 90 h, reserve 20 h.

**Data on the GPU machine:** ContextWorld about 54 GB, original environments about 87 GB compressed. Start with friction, damping and PushT (about 24 GB). Never open the Test folders before CW4.

## 8. How this uses the rest of the project
- **Phase 0** gives the shortcut checks, the "can this be known at all?" method, honest uncertainty, and Paper 1.
- **Our MuJoCo lab** stays the Phase 0 study and a later second exam. It no longer blocks the world model.
- **Waiting until after CW5:** choosing experiments, long-term object memory, the robot arm, real objects, the browser lab, the bottle flip. They are postponed, not deleted.
