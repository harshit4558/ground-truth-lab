# Benchmark target for the finished world model (v1, 2026-12-27)

> **Correction (2026-12-27):** gripper carry is not a good accuracy target: a no-learning copy trick scores about 99 %. The friction bar is also higher than stated here (the authors report 91.0 % with an unpublished method). See `../contextworld/contextworld-v1.md`.

**Status:** PROPOSED (D-164). Nothing downloaded in bulk, built or trained; Phase 0 scope is unchanged.
**Question (owner):** what public benchmark could a good, small world model realistically beat, so that it makes a paper and the project has a clear finish?
**Labels:** [R] = read in the paper or its official page. ESTIMATE and PROPOSED are ours. Wide search, not a systematic review.

## Answer
**ContextWorld** ([2612.01530](https://arxiv.org/abs/2612.01530), December 2026; [code](https://github.com/Anguo-star/ContextWorld), [data](https://huggingface.co/datasets/ag6666/ContextWorld)). It shows a model a short history, then asks what happens next when two worlds look identical but have different hidden physics. A model that ignores the history scores at most 50 % on the paired tasks.

Why it fits [R]:
- It tests our core claim: use interaction to work out hidden physics, then predict.
- The models are small (about 18M numbers). Making two of them 10x bigger (183M) gave no consistent gain on the two tasks tried.
- Code is MIT, data CC BY 4.0, 53.9 GB in total. Outside models are allowed through a documented adapter.
- It is weeks old, and one search found no later method reporting scores on it.

## Scores to beat (Test accuracy, %) [R, Tables 3 and 6]
| Task | Hidden thing | Best | Best model's setup | LeWM frozen-encoder |
|---|---|---|---|---|
| **Contact friction** | How slippery | **86.1** | LeWM, frozen encoder | 86.1 |
| **Motion damping** | How quickly it stops | **79.9** | PLDM, joint | 53.9 |
| **Gripper carry** | Does a closed gripper carry the cube | **76.4** | LeWM, frozen encoder | 76.4 |
| Arm mass | How heavy the arm is | 91.0 | PLDM, mixed | 77.2 |
| Pusher displacement | How far an action moves the pusher | 98.6 | PLDM, frozen encoder | 97.5 |
| Speed | How far the agent moves | 98.4 | LeWM, frozen encoder | 98.4 |
| Portal exit, door, action delay | Rules and timing | 100 | several | 77.9, 100, not run |

- Three tasks are clearly unsolved, and they are the ones closest to object physics.
- No single setup wins everywhere. The best single setup averages **83.4 %** over the eight tasks it was run on (our calculation, LeWM frozen encoder).
- Those three best scores come from **one training run each**, so a small win would mean little.

## Finish line (PROPOSED; fix it with the independent review before any training)
1. **Main:** one method and one recipe, at least 3 training runs, beating the best published score on **all three** hard tasks. Aim: at least 95 % friction, 90 % damping, 90 % gripper carry.
2. **Response error (NRE) also lower** than the best published: 0.429, 0.237, 0.271. Accuracy alone can look perfect while the predicted difference is tiny [R, Appendix F].
3. **No cheating by forgetting:** the other tasks and normal planning stay close to the baseline.
4. **Our own part:** correct confidence. When the history does not settle the physics, the model should give both outcomes suitable odds. ContextWorld does not test this, so we would add it as an extension (the "twin worlds" test, still PROPOSED under D-161).

**Good:** 1 and 2. **Very good:** all four. **Stop:** if 1 is met or two honest redesigns have failed, write up whichever result we have.

## How we could win
The paper shows that ordinary training loss can fall while the model still ignores the hidden physics [R]. So:
1. **Baseline first:** reproduce LeWM frozen-encoder on friction. If we cannot get close to 86 %, stop and fix that.
2. **Simple fix as a rival:** train on the *difference* between paired worlds. If this alone solves the tasks, our belief part gets no credit for it.
3. **Ours:** a belief about the hidden physics, updated from history and fed to the predictor.
4. **Compare** 2, 3 and a version given the true hidden value (the ceiling).

## Relation to the current plan
- Our lab simulator stays the main study: solid objects, touch and force, several properties, calibrated beliefs.
- ContextWorld is the **outside exam**. It uses camera images and simple 2D or cube scenes, so it needs the plan's pixel track, not only object positions. This is the main extra work.
- Backup exam: the PhysiCalWorld suite ([2610.30125](https://arxiv.org/abs/2610.30125); 38.6 GB, CC BY 4.0). Its rival JaCA ([2612.16033](https://arxiv.org/abs/2612.16033)) already reports on it, so it is more contested.
- Real-world check: MIT Push is reachable but states no data licence. **Omnipush would be ideal but is not usable:** its page says the data was corrupted in a 2021 hack and only part is recovered.

## Computer needs (ESTIMATE)
- Paper recipe: 8 GPUs, batch 1,024, 10 epochs per stage [R]. A smaller batch on one GPU changes the recipe, so the baseline must be reproduced.
- One A10: roughly 15-25 hours for a full image-model run on a PushT task; much less with a frozen encoder, because image features can be computed once and reused.
- Three hard tasks, 3 runs each, plus baselines and mistakes: about 150-250 hours. Time one short run before trusting this.
- Data for the three hard tasks: about 11 GB, plus the original PushT (13 GB) and Cube (46 GB) sets, both compressed. It goes on the GPU machine, not the laptop.

## Papers
**Paper 1, Phase 0: yes, it can stand alone.** Claim: *which robot touches can reveal which hidden properties, which cannot, and how to tell reliably.*
- For it: a map across actions, properties and shapes; known-answer checks; pre-registered tests; the new-probe confirmatory test passed (table friction 0.98, gravity 1.00, rolling friction for round shapes 0.92-0.98; F-58).
- Against it: one simulator only; assumed sensor noise; the original HP0-2 criterion **failed** and must be reported; the sensor study is unfinished.
- Closest: [2610.06877](https://arxiv.org/abs/2610.06877) (theory of when physics can be recovered) and the touch survey [2612.00636](https://arxiv.org/abs/2612.00636) (says which motions are needed, no measured map found).
- Realistic level: a preprint plus a workshop. A top conference would probably want real-robot evidence.

**Paper 2, world model:** the main paper. Phase 0 shows what *can* be known, the model learns it, ContextWorld shows it holds outside our own lab.

Paper 1 first is better: it is nearly ready, it dates our idea publicly, and Paper 2 can cite it.

## What could go wrong
| Risk | Guard |
|---|---|
| Someone beats it first, or the authors do | Recheck before starting and before writing. Items 2 and 4 of the finish line still stand |
| The simple fix solves it | Good to know in the first week; the paper then rests on confidence and our lab results |
| Some pairs cannot be told apart from the history | Check the ceiling with the true value and with a direct classifier first |
| Tuning on the Test set | Tune on Development only; run Test once |
| Good at the exam only | Our own lab results stay the main study |

**Scope statement (S4):** Phase 0 results describe in-principle learnability in the simulator, not evidence that a model can learn it.
