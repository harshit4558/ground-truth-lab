# Beating ContextWorld: what we know (v1, 2026-12-27)

Facts only. Planning comes later. Nothing was trained. The Test split was not opened.
Labels: **MEASURED** = we computed it on the Development split. **REPORTED** = a paper, repo or issue says so and we did not check it. **ESTIMATE** = our arithmetic or judgement.

Main sources: [paper](https://arxiv.org/abs/2612.01530), [code](https://github.com/Anguo-star/ContextWorld) (commit 7eb8481), [data](https://huggingface.co/datasets/ag6666/ContextWorld), [issue #1](https://github.com/Anguo-star/ContextWorld/issues/1), [authors' experiment log, in Chinese](https://github.com/Anguo-star/stable-worldmodel/blob/ag/dev/research/conditional_dynamics_representation/EXPERIMENT_LOG_ZH.md) and [their technical report](https://github.com/Anguo-star/stable-worldmodel/blob/ag/dev/research/conditional_dynamics_representation/TECHNICAL_REPORT.md) (branch `ag/dev`).

## 1. Main findings

1. **Gripper carry and portal exit can be solved without learning.** Copying the second history picture as the prediction scores 99.0 % and 100 %.
2. **Friction and damping have no such shortcut**, and the clues are visible in the pictures. They are fair targets.
3. **The published friction score is not the real bar.** The authors have a method called COJA in a public branch. It reports 91.0 % on friction; the paper's best is 86.1 %.
4. **The friction task is narrow.** It is essentially one push, shown at many positions and angles. A high score does not show general understanding of friction.
5. **Damping is the more open problem.** Their method is much weaker there.

## 2. The test
Two worlds show the same current picture and get the same action, but a hidden property differs. The model sees 3 pictures of history (7 for action delay) and predicts the next one in its own internal space.

- **Accuracy:** is the prediction closer to the right future than to the other world's future? Ignoring history gives at most 50 %.
- **History:** does the right history predict better than the swapped history?
- **NRE:** error in the predicted difference between the two worlds. 0 is perfect; 1 is as bad as predicting no difference.

Rules: choose everything on Development, then report on Test. Any model can enter through an adapter; no picture decoder is needed. There is no hosted leaderboard: results are self-reported.

## 3. Scores to beat (Test, REPORTED)

| Task | Paper's best: accuracy / history / NRE | Model | Useful target? |
|---|---|---|---|
| Contact friction | 86.13 / 92.77 / 0.429 | LeWM, frozen encoder | Yes, but see COJA |
| Motion damping | 79.88 / 81.84 / 0.237 | PLDM, joint | Yes |
| Arm mass | accuracy 91.02, NRE 0.031 | PLDM, mixed | Little room left |
| Pusher displacement | accuracy 98.63, NRE 0.101 | PLDM, frozen encoder | Almost solved |
| Gripper carry | 76.37 / 84.57 / 0.271 | LeWM, frozen encoder | Accuracy no (shortcut); NRE yes |
| Portal exit | accuracy 100 | DINO-WM | No (shortcut) |
| Speed, action delay, door | 98 to 100 | several | Solved |

- The best scores on the hard tasks are single training runs.
- No single setup wins everywhere. LeWM with a frozen encoder averages 83.4 % over 8 tasks (our calculation).
- Predicting several steps ahead is poor almost everywhere: except on speed, the error is usually worse than guessing the average future.

### The authors' unpublished-in-paper method, COJA (REPORTED)
COJA adds a training term on twin worlds: the predicted difference must match the real difference, and each history must be matched to its own future. It adds nothing at test time. The code is public (`stable_worldmodel/wm/conditional_joint.py`).

| Task and recipe | Split | Accuracy | History | NRE |
|---|---|---|---|---|
| Friction, full 10 epochs, 1 run | their "Public Test" | 91.0 | 90.2 | 0.297 |
| Friction, short (8,192 steps), COJA | Development | 80.9 | 85.9 | 0.580 |
| Friction, short, same without COJA | Development | 53.5 | 69.7 | 0.930 |
| Damping, short, COJA | Development | 66.0 | 66.8 | 0.767 |
| Damping, short, same without COJA | Development | 49.4 | 50.0 | 1.130 |
| Damping, full 10 epochs from scratch | Development | 51.0 | 56.8 | 0.958 |

- These come from working notes dated August, before the December release. We have not confirmed that the test files are identical.
- COJA does not beat every paper score: on friction its history score (90.2) is below 92.77.
- They found that shuffling the twin pairs removes the gain, so the pairing itself matters.
- Their own pass mark is 95 % accuracy, 95 % history and 90 % on the worse world. COJA misses it on friction.
- Their notes say results for COJA on models other than LeWM are not done, nor is the test of its weight setting. They were drafting a paper on it.

## 4. Our checks on the practice data (MEASURED, 256 pairs per task)

| Task | Copy history picture 2: accuracy / NRE | Gap between twin futures | Hidden property guessed from true positions |
|---|---|---|---|
| Friction | 50.0 / 2.89 | block 1.9 px | 100 % |
| Damping | 50.0 / 2.93 | block 1.0 to 1.6 px | 100 % |
| Pusher displacement | 50.0 / 1.33 | block 0.9 to 25 px | 83.8 % (weak classifier) |
| Gripper carry | **99.0 / 0.51** | 0.43 % of pixels | 100 % |
| Portal exit | **100 / 0.00** | 3.25 % of pixels | 100 % |

Pictures are 224 px wide. The guess is a simple classifier, cross-validated by pair. Arm mass was not downloaded, so its shortcut check is only REPORTED (issue #1: about 50 %).

**Are the clues visible?** We measured block movement directly from the pictures and used one number per example. It separates the two worlds in 97.9 % (friction) and 100 % (damping) of cases. The cut-off was fitted on the same examples, so these are slightly optimistic. The information is in the pixels; the models fail to use it.

**Damping has a simple rule.** In one world the block keeps its speed; in the other it slows to 0.447 of it each block step. Applying "next move = last move x slowdown" to true positions gives 100 %.

**Friction is one event.** Seen from the block, all 512 practice episodes have the same start and at most two action plans. The block always moves 4.46 px (high friction) or 3.87 px (low), then 3.2 or 1.9 px. The first 2,000 training episodes show the same numbers. Only position and angle change. We did not open Test.

## 5. Why models fail

- **The signal is tiny.** The futures differ by 1 to 2 px, while the encoder reads 14 px patches. Ignoring the difference costs the model almost nothing. The authors reach a similar view but say the root cause is still open.
- **Bigger is not enough.** Going from 18M to 183M parameters did not help on friction or damping (REPORTED).
- **More data is not reliably enough.** It helped DINO-WM on friction (49.9 to 84.2) but not LeWM or PLDM (REPORTED).
- **A longer history or a 3-step loss alone did not help** on damping (REPORTED).
- **Repetition hurts.** With 2,048 damping situations the model memorised them; 8,192 fixed much of that (REPORTED).

## 6. Ideas from other papers that may help (untested here)

| Idea | Source |
|---|---|
| Train on the difference between twin worlds | COJA |
| Make the model recover the action from two pictures, for scenes where little moves | [2610.03137](https://arxiv.org/abs/2610.03137) |
| Reuse the observed outcome and predict only what changes | [2611.24778](https://arxiv.org/abs/2611.24778) |
| Summarise history into a memory code, sometimes taught with true physics values | [2611.38780](https://arxiv.org/abs/2611.38780) |
| Keep finer picture detail than one summary vector (LeWM keeps one 192-number vector) | our observation from the code |

## 7. Cost

- Paper recipe on PushT: about 52,000 batches of 1,024 on 8 GPUs (REPORTED). That is about 53M examples.
- An independent LeWM run used about 7.8M examples, took "a few hours" on one rented GPU and cost about 6 dollars ([2608.10145](https://arxiv.org/abs/2608.10145)).
- ESTIMATE: the paper recipe is about 7 times that run. The short recipe (8,192 batches of 128, about 1M examples) is about one eighth of it, so many short tests are affordable on one A10. Our real A10 speed is unknown until timed.
- Data for friction, damping and original PushT: about 23.5 GB compressed. It does not fit safely on the laptop; it belongs on the GPU machine.
- LeWM code is MIT. [The official repo](https://github.com/lucas-maes/le-wm) lists pretrained PushT weights.

## 8. Risks

- **The authors may publish COJA first.** Using their idea is allowed but must be credited, and it would not be our contribution.
- **Beating the paper only** would look weak to a reviewer who finds the 91 % result.
- **Friction alone proves little**, because it is one repeated event.
- Our searches found no other group's results on this benchmark. The paper is weeks old, so that can change.

## 9. Questions for planning

1. Which bar do we accept: the paper, or the paper plus COJA?
2. Which tasks count? The evidence favours friction, damping and multi-step prediction, with gripper and portal reported beside the copy trick.
3. What is our own idea beyond COJA?
4. Do we add a harder friction check with varied pushes? Our simulator could make one.
5. Does our hidden-property work from Phase 0 give a better training signal than twin pairs?

Scripts: `runs/contextworld/probe.py`, `div.py`, `tr.py` (local, not in git).
