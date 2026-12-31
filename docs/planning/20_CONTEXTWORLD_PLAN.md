# 20 — ContextWorld Plan (main goal)

**Status:** goal DECIDED by the owner (2026-12-27; D-164, D-166 to D-168). **One track, our own model, DECIDED 2026-12-30 (D-169); it replaces the two tracks of D-165.** Numbers, gates and budgets below are PROPOSED until the pre-registration is reviewed. **Where this document and 00 to 16 disagree, this one wins.**
**Evidence:** [`brainstorms/contextworld/contextworld-v1.md`](../../brainstorms/contextworld/contextworld-v1.md). Labels: MEASURED (by us), REPORTED (by others, unchecked), ESTIMATE, PROPOSED.

---

## 1. Goal
> **Train a small world model that works out hidden physics from a short history and predicts what happens next, better than the best known result on every ContextWorld task.**

The product is a **predictor**: pictures and actions in, next state out, in the model's own internal numbers. Naming the property ("slippery, 90 % sure") is an extra readout. ContextWorld does not need it.

**At the end we have:** the trained model and code; scores on all nine tasks; our harder friction test; a demo with two identical-looking objects and two correct, different predictions; the paper.

## 2. Targets
Best known Test result per measure, from any model. All are REPORTED. "Copy" is the no-learning trick of repeating the second history picture, on Development, with the official scorer and pictures averaged over 2 x 2 px.

| Task | Accuracy | History | NRE (lower is better) | What winning means |
|---|---|---|---|---|
| Motion damping | 79.88 | 81.84 | 0.237 | Beat all three. **Main target** |
| Contact friction | **91.0** (COJA; paper 86.13) | 92.77 | **0.297** (COJA; paper 0.429) | Beat all three |
| Arm mass | 91.02 (copy: 50.4) | 93.55 | 0.031 | Beat all three. No shortcut found |
| Gripper carry | 76.37 (copy: 98.6) | 84.57 (copy: 99.8) | 0.271 (copy: 0.41) | Beat all three **and** the copy trick |
| Pusher displacement | 98.63 | 99.80 | 0.101 (Phys-ICL: **0.016**, see note) | Beat; little room |
| Speed | 98.44 | 98.44 | 0.030 | Beat; little room |
| Portal exit | 100 (copy: 100) | 100 | 0.128 (copy: 0.00) | Tie accuracy, beat the learned models' NRE. The copy trick cannot be beaten |
| Door | 100 | 100 | 0.022 | Tie accuracy, beat NRE |
| Action delay | 100 (copy: **100**, found in CW0) | 100 | 0.006 (copy: **0.00**) | Tie accuracy, beat the learned models' NRE. The copy trick cannot be beaten |

**Note, 2026-12-30:** [Phys-ICL](https://arxiv.org/abs/2612.10457) (7 December) reports four tasks: displacement NRE 0.016; accuracy 78.7 on arm mass, 74.2 on damping, 51.0 on friction (REPORTED). **Checked in CW0: we cannot confirm that it is comparable** (`reports/cw/cw0_report.md` §8), so no target changes.

**Note, 2026-12-31: portal exit and gripper carry will change (REPORTED).** On 30 December the authors [confirmed the copy trick](https://github.com/Anguo-star/ContextWorld/issues/1) on Test for both tasks (512 of 512 and 510 of 512). They plan new test sets beside the old ones, new scores and corrected notes; no date is given. They also say that every Portal Test episode has a match in Training. The data was still revision `7333a70` when we looked today. For us:
- Friction and damping (CW1, CW2) are not affected, and neither are the frozen rules.
- The targets for these two tasks are provisional. We check again before CW3 and before opening any Test split.
- Their reply does not mention action delay, where CW0 found the same trick on Development.

**NRE warning (MEASURED in CW0, report §6):** the same predictions can score several times better or worse in NRE depending on the space it is measured in, while accuracy moves by up to 6 points and history by up to 11. NRE values of different models are not directly comparable. How it counts towards winning is an open owner decision (D-170).

Rules for every claim:
1. The mean of at least 3 training runs, with the spread. Most of the best scores above are single runs.
2. "Beats" needs a gap larger than the uncertainty; the exact test is fixed in the pre-registration. Otherwise we say "matches".
3. One recipe for all nine tasks, trained once per task as the paper does. Any exception is stated.
4. Normal planning must not get clearly worse than with the plain version of our own model.
5. Always show the copy trick and COJA's published result beside ours.
6. Choose on Development. Open Test once, after freezing.
7. NRE is measured in each model's own internal space, so it is reported with accuracy, never alone.
8. The COJA friction result comes from the authors' August notes. Until we know its test files match the release, any friction comparison with it carries that warning. Running COJA ourselves would be fairer; it costs extra hours and needs the owner's approval.

**Secondary:** predicting several steps ahead. Reported models are worse than guessing the average future on nearly every task, so this is open ground.

## 3. One track: our own model (D-169)
**DECIDED:** we design the model and train it from zero. No LeWM or COJA inside it: no borrowed model, no released weights, and no twin-world loss.

| | |
|---|---|
| Built by us | Picture encoder, history and belief part, predictor, training recipe |
| Other models | **Scores to beat only.** We use their published numbers |
| Our own control | A plain version of our model without O1 to O3, trained with the same data, steps and seeds. It shows whether our parts help |
| Allowed | Standard building blocks and libraries, with sources cited. The official ContextWorld scorer and data |
| Main risk | We start from zero and may not reach the bar. The 125-hour check (§6) limits the cost |

**Design v3 (DECIDED 2026-12-31, D-171):** [`21_OWN_MODEL_DESIGN.md`](21_OWN_MODEL_DESIGN.md). It adds a fourth part to the list below: the **split S**, a two-step prediction in which the history part learns only what a history-free first guess got wrong.

## 4. Our candidate parts (hypotheses, nothing tested)

| ID | Idea | Why it might work | Honest status |
|---|---|---|---|
| **O1 Fine motion** | Feed the predictor small local changes between history pictures, not only one summary vector per picture | The clue is 1 to 2 px while LeWM's encoder reads 14 px patches (MEASURED gap). Our own encoder can be built for finer detail | Local features are common; novelty unchecked |
| **O2 Belief** | Turn the history into a short belief about the hidden physics, with uncertainty, and condition the prediction on it | Carries on our Phase 0 work; gives the readout and confidence | Context codes exist (LeMémoire, PhysiCalWorld); the calibrated uncertainty is the part to test |
| **O3 Informative data** | Use the Phase 0 method to choose training pushes that reveal the property, instead of repeating one push | The released friction data is one repeated push (MEASURED on 2,000 training episodes) | Closest to our own work. Adds data, so it is always reported separately from the released-data result |

**Not ours:** learning a property from one episode and using it in another is already done in [Scaling to Adapt](https://arxiv.org/abs/2611.38657). The ContextWorld authors also tried two versions on damping, and both failed (REPORTED). We may use the idea with credit.

**Novelty check done 2026-12-30** (`21_…` §5): O1 is a sensible part but not new. The belief in O2 exists in three recent papers; testing whether its confidence is right appears open. For O3 and for the exact form of S we found no match, though S has close relatives.

**Inputs:** hidden values, simulator state and pair identifiers never enter the predictor (a ContextWorld rule). Any use of labels in a *training loss* is stated. The headline result uses none.

## 5. Harder friction test (D-168)
**Why:** the released task is one push shown at different places and angles, so a high score could be memory of that push.

**What:** the same PushT world and twin design, with varied push direction, speed, contact point and block pose, and friction values between and beyond the two released ones. Report each kind of change separately.

**Checks before use:** the copy trick, the current picture alone and the action alone must all score about 50 %; the difference must be visible in the pictures; a method given true positions must be able to solve it. No model is needed for any of these.

It is an extra test. It never replaces the official score. **Built in CW0:** six sets of 256 pairs; results of the checks in `reports/cw/cw0_report.md` §5.

## 6. Stages and gates

| Stage | Where | Work | Pass before moving on |
|---|---|---|---|
| **CW0 Prepare** (part of Phase 0) | Laptop | Check all nine tasks for shortcuts; run the official scorer; build the harder friction test; **design our own model**; novelty check; write the pre-registration | Independent review done; scorer reproduces the copy-trick result |
| **CW1 First build** | GPU | Time one short run; train our plain model **and** version B, small, on friction only | Both train stably, and **at least one** clearly beats guessing on Development (D-172). If not, fix this first |
| **CW2 Improve** | GPU | Damping and friction, short runs: plain model, then the split S, then O1, then O2. O3 has its own later test (D-171) | **Stop-or-continue check at about 125 hours:** on track to beat the best known scores, on Development. The owner decides |
| **CW3 All nine tasks** | GPU | Best version, 3 runs per task, plus our plain model where needed | Recipe frozen on Development |
| **CW4 Final exam** | GPU | Open Test once; harder friction test; independent review of the claims | Numbers support each claim |
| **CW5 Finish** | Laptop | Demo, model release, paper | Owner approves publishing |

**Training starts only when** CW0 has passed, the GPU is confirmed and the owner says go.

**If it goes wrong:**
- CW1 fails twice: stop and report why.
- The full rules for CW1 and CW2 are in `reports/cw/prereg_cw1_cw2.md`.
- CW2: two honest redesigns at most. At the 125-hour check, report plainly how far we are from the best scores; the owner chooses to continue, change or stop.
- Someone publishes a better score: update the targets table; keep the harder test and the confidence results.
- All nine cannot be won: report every task anyway. No task is dropped quietly.

## 7. Compute (ESTIMATE; replace after CW1 timing)
Working budget: **360 hours on one A10** (range 270 to 500), or very roughly 100 hours on an RTX 5090. **The GPU, the money and any rental are not approved yet.** The earlier 200-hour figure was for building on LeWM.

Basis: an outside LeWM run of about 7.8M examples took "a few hours" on one rented GPU ([2608.10145](https://arxiv.org/abs/2608.10145)). We read that as 3 to 6 hours; its speed relative to an A10 is unknown.

| Recipe | Examples per run | Hours per run | 9 tasks x 3 runs, one method |
|---|---|---|---|
| Short (8,192 steps of 128) | about 1M | 0.4 to 0.8 | 11 to 22 h |
| Paper's mixed stage (34,830 steps of 1,024) | about 36M | 14 to 28 | **370 to 740 h** |

**So 360 hours cannot pay for the paper's full recipe on all nine tasks with 3 runs each.** These timings are for LeWM; ours are unknown until CW1. The short recipe fits easily, but COJA on friction reached 81 % with it against 91 % with the full one (REPORTED; the starting point also differed). CW1 and CW2 must find the cheapest recipe that keeps most of the gain. The harder tasks get the longer runs.

Proposed split: CW1 45 h, CW2 80 h (check at 125 h in total), CW3 200 h (27 runs, about 7 h each), reserve 35 h, which also covers CW4.

**Data on the GPU machine:** ContextWorld about 54 GB, original environments about 87 GB compressed. Start with friction, damping and PushT (about 24 GB). Never open the Test folders before CW4.

## 8. How this uses the rest of the project
- **Phase 0** gives the shortcut checks, the "can this be known at all?" method, honest uncertainty, and Paper 1.
- **Our MuJoCo lab** stays the Phase 0 study and a later second exam. It no longer blocks the world model.
- **Waiting until after CW5:** choosing experiments, long-term object memory, the robot arm, real objects, the browser lab, the bottle flip. They are postponed, not deleted.
