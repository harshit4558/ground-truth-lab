# 21 — Our Own Model: Design v3

**Status:** DECIDED by the owner (2026-12-31, D-171). Version 3, after two independent reviews (`reports/cw/prereg_cw1_cw2.md` §9). Nothing here has been trained. It follows D-169: designed by us, trained from zero, no LeWM or COJA inside, no released weights, no twin-world loss.
**Evidence:** `reports/cw/cw0_report.md`. Labels: MEASURED (by us), REPORTED (by others), ESTIMATE, PROPOSED.

---

## 1. In one paragraph
The model looks at the current picture, the earlier pictures and the pushes between them, and predicts the next picture in its own compressed form. It does this in **two steps**. First it predicts what would happen judging only from the current picture and the push. Then a second part looks at the history, works out how this world behaves, and predicts **only what the first part got wrong**.

## 2. What the measurements ask for

| We measured (Development) | So the model needs |
|---|---|
| Only 5.0 % of the pixel change in friction depends on the history, 9.0 % in damping, 3.2 % in arm mass and 1.7 % in gripper carry (report §7; that this is *why* models ignore it is our hypothesis) | A training rule where the history part is not drowned by the easy part (**S**) |
| Equalling the best accuracy needs a typical block error of about 0.85 px on friction and 0.87 px on damping. Clearly beating accuracy and history needs about 0.45 and 0.57 px (report §6, corrected 2026-12-31) | A fine encoder, and a motion part that sees small shifts (**O1**) |
| Simple methods read the property from the history in 90 to 100 % of cases (report §3) | The clue is there. No bigger input or extra sensor is needed |
| Copying a history picture wins or nearly wins delay, portal exit and gripper carry (report §2) | Scores there say little about understanding. Always show the copy trick beside ours |

**A warning from the authors' own log** (REPORTED; experiment log of the benchmark, sections 5.15 and 5.16). On damping they froze a trained LeWM and trained small correction heads on it. Even when told the true damping, these reached only 52 to 60 %. A simple probe could read the damping from LeWM's own numbers only 54 % of the time. Sending the history part's learning signal to its own branch improved the size of the response a little, but accuracy stayed at 50 %. Two lessons for us:
1. **The eye must keep the clue.** If the clue is lost there, no correction can bring it back. So the eye has to pass a direct clue test before anything else is trained (§3.1).
2. **A small add-on at the output is not enough.** Our correction is a full transformer that sees the whole picture grid, the push and the history code.

**A second warning, about starting from zero** (REPORTED, same log, lines 50 to 65). COJA trained from zero with the full recipe reached only **51.0 %** on damping. The 66.0 % short run started from trained weights. We also start from zero, so all our versions may sit at chance on damping. Training the eye first is our answer to this, but it is untested.

So S on its own may fail. That is what CW2 tests.

## 3. Parts

### 3.1 The eye (picture encoder)
- A small convolutional autoencoder. 224 x 224 picture in, 28 x 28 grid of 16 numbers out (one cell per 8 x 8 px), and a decoder that draws the picture back.
- Trained first, on training pictures only, then **frozen**. The recipe is fixed in the pre-registration, §3.
- One eye per environment and per seed (12 small trainings), shared by the tasks of that environment.
- **Why frozen:** it cannot collapse, the usual failure when encoder and predictor train together. Within a seed, every version also gets the same internal numbers, so their NREs can be compared.
- **Must pass before any predictor is trained:** the clue test and the position test in the pre-registration, §5.

### 3.2 First guess (no history)
A transformer on the current grid (14 x 14 tokens) and the next push. Six layers, width 256. It predicts the **change** from the current picture and is trained on its own error.

### 3.3 History reader
- Input: each history step, meaning the grid before, the grid after, and all pushes up to then.
- **Output, the same in every version:** a code of 32 numbers, passed to the correction in the same way. Versions differ only in how the 32 numbers are made.
- **Plain code (versions B0, B, C):** 24 numbers averaged over the steps, plus 8 from the last step.
- **O1, fine motion (C, D):** the reader also gets a local match table. Each cell is compared with its neighbours, up to 3 cells away, in the next grid.
- **O2, belief (D):** the 32 numbers are 16 positions and 16 widths, from 16 small bell curves.
  - 12 of the curves describe what stays fixed (friction, damping, mass). Each step gives its own curves, and they are multiplied together with a fixed starting curve. A step that shows nothing should give a wide curve and change nothing.
  - The other 4 describe what does not stay fixed, mainly leftover speed. They come from the last step only.
  - **What gives the width a meaning:** in training, the 16 positions are a random draw from the curves. In scoring they are the means. A small penalty (weight 0.001) pulls the curves back towards the starting curve. So being narrow pays off only when the history really narrows things down.

### 3.4 Correction (uses history) and the split rule, **S**
- A transformer (four layers, width 256) on the current grid, the push and the code. Its output starts at zero.
- **The rule S:** its target is **what the first guess got wrong**, with no learning signal flowing back into the first guess. The correction and the reader have their own parameters and their own loss, so the easy part cannot drown them. No extra weighting is needed: the optimiser (AdamW) already evens out the overall size of a loss.
- **Head start:** the first guess trains alone for the first 25 % of the steps, then both train together. This is part of S, and so is a separate gradient limit for each of the two losses.
- **Same for every version:** ContextWorld clips and original clips are weighted by the typical size of the change they show, so that neither drowns the other.
- Final prediction = current + first guess + correction.

### 3.5 Several steps ahead
Feed the prediction back in and keep the code. Trained with one step first. More steps are an option for CW3.

**Size (MEASURED in the code, `src/gt/cw/`):** first guess 4.82M, correction 3.39M, history reader 1.15M, eye 3.62M with decoder. About 13M in total. Version A has 12 layers and 9.60M. Hours are not estimated here; CW1 measures them.

## 4. The versions

| Version | Built from | What changes against the one before |
|---|---|---|
| **A** Plain | One transformer that sees the current grid, the earlier grids and all pushes. One ordinary loss. Size within 5 % of B | |
| **B0** Two parts, ordinary training | First guess + reader + correction, trained together with one ordinary loss on the sum | The **structure** only |
| **B** Two parts, split rule | The same modules as B0 | The **training rule S** only (separate target, head start, a gradient limit per loss) |
| **C** | B (or B0) + match table | **O1** only |
| **D** | The best so far, with the belief instead of the plain code | **O2** only |

All versions use the same eye within a seed. **O3 (chosen training pushes)** changes the data, not the model. It is tested later and separately, with its own control: the same amount of extra data showing the *released* push, drawn by us. Without that control, new pushes and our drawing style would be mixed up.

**Confidence.** The belief should say "slippery, 90 % sure" and be right about 90 % of the time. Labels are used only to read this out after training, never to train the model. The test is in the pre-registration, §5. This is the part closest to our own research.

## 5. How new is it? (P0-CW5; checked 2026-12-30, web search plus the text of the closest papers)

| Part | Closest work found | What seems to be left for us |
|---|---|---|
| **S split rule** | The ContextWorld authors routed the learning signal to a separate branch (log, section 5.16; small effect). [FlowMo-WM](https://arxiv.org/abs/2606.13817) has a "zero-context" base plus a context part, but trains both together. [Res-JEPA](https://arxiv.org/abs/2612.30832) predicts changes instead of full states, without a history split. [ReDRAW](https://arxiv.org/abs/2504.02252) corrects a trained simulator model for the real world | Training the history part **only on the leftovers** of a history-free part, and explaining why with the measured shares. The structure and the routing idea are **not** new |
| **O1 fine motion** | [Phys-ICL](https://arxiv.org/abs/2612.10457) feeds picture differences and reports that they help. Local match tables are standard in optical flow | Little. A sensible part, **not a claim** |
| **O2 belief** | [JaCA](https://arxiv.org/abs/2612.16033) builds a bell-curve estimate that sharpens with evidence. [IMPULSE](https://arxiv.org/abs/2610.23968) has a Bayesian contact memory. [PLUME](https://arxiv.org/abs/2606.11396) carries a belief over parameters | The belief itself is **not new**. A search of their text found no coverage or calibration-error test, so a tested confidence appears open |
| **O3 chosen data** | [ASID](https://arxiv.org/abs/2404.12308) and [others](https://arxiv.org/abs/2505.14266) choose informative actions to measure a real system. [Context and Diversity Matter](https://arxiv.org/abs/2509.22353) shows that varied training worlds matter | Choosing **training** pushes with an identifiability test. Not found in our searches |

"Not found" means a handful of searches, not proof. Repeat before the paper.

## 6. If it does not work
Two redesigns at most in CW1 and CW2 together (`20_…` §6). In order: (1) 4 px cells in the eye; (2) train the eye together with the predictor, with a guard against collapse. Each counts as one redesign. Both change the internal numbers, so every version that is still being compared must be run again.

## 7. Not in v3
Several-step training, one model for all nine tasks, larger sizes, any pretrained backbone, any twin-pair loss.
