# CW0 report: is the ContextWorld exam what we think it is?

> **Scope (S4).** These checks describe the exam and what can be learned from it **in principle**, in the simulator. They are not evidence that a model can learn it. **No model was trained.**

**Status:** Final, 2026-12-30, after an independent review (§9). **Corrected 2026-12-31:** the damping half of §6 (§10, last points).
**Data:** Development split only, pinned revision `7333a70`, official code `7eb8481`. No Test file was downloaded or opened.
**Numbers:** the tables come from `cw0_results.json` beside this file. **Scripts:** `scripts/cw0_*.py`; the small measuring scripts for §3 and §7 are still local (`runs/contextworld/cw0/`).
**Labels:** everything in the tables is MEASURED by us unless marked otherwise.

## 1. Short answers

| Check | Answer |
|---|---|
| P0-CW1 Can a trick without learning win? | **Yes on three tasks:** portal exit, gripper carry and, new here, **action delay**. No on accuracy for speed, door, displacement, friction, damping and arm mass. (On door, copying does get 100 % of the *history* score) |
| P0-CW2 Is the clue in the pictures? | **Yes, on all nine.** Simple methods read the hidden property 90 to 100 % of the time (gripper: visible through the copy trick) |
| P0-CW3 Do we run the exam correctly? | **Yes, on the six paired tasks:** our own recount agrees with the official scorer to about 4 decimals. Speed, delay and door were run with the official scorer only |
| P0-CW4 Is the harder friction test usable? | **Yes, with one warning.** All six sets pass the required checks, but three keep a weak hint in the starting layout (§5) |
| P0-CW5 Are our ideas new? | Partly. See `docs/planning/21_OWN_MODEL_DESIGN.md` §5 |

## 2. Tricks without learning (P0-CW1)
Official scorer. A "latent" here is the picture averaged over 2 x 2 px (4 x 4 px on speed and action delay, to save memory). **Copy** = predict that the future looks like the second history picture.

| Task | Chance | Copy: accuracy | Copy: history | Copy: NRE | Other tricks, best accuracy |
|---|---|---|---|---|---|
| Speed (unseen speeds) | 33.3 | 33.3 | 33.3 | 1.136 | 0.0 (nothing moves) |
| Action delay | 16.7 | **100** | **100** | **0.000** | 16.7 |
| Door | 50 | 50.0 | 100 | 0.742 | 50 |
| Portal exit | 50 | **100** | **100** | **0.000** | 100 (repeat the last change) |
| Pusher displacement | 50 | 50.0 | 57.6 | 1.341 | 50 |
| Contact friction | 50 | 50.0 | 50.0 | 3.264 | 50.2 |
| Motion damping | 50 | 50.0 | 50.0 | 3.419 | 50 |
| Arm mass | 50 | 50.4 | 49.8 | 2.346 | 52.5 |
| Gripper carry | 50 | **98.6** | **99.8** | 0.409 | 87.5 (repeat the last change) |

- **Action delay:** the first five history commands and the starting spot are the same as in the exam, for all 11 delays. The answer picture is therefore already in the history: it was byte-identical in 560 of 560 clips we compared. This is not mentioned in the benchmark's public issue list (one open issue, checked 2026-12-30). Scores of 100 there do not show that a model understands delay.
- **Current picture alone and commands alone score chance by construction.** Inside each pair the current picture is byte-identical and the commands are equal (checked on the six paired tasks, speed and door; for delay the official reader enforces it).
- Speed was run on one of its tracks (unseen speeds, the one the paper reports). Only copy and "nothing moves" were run on speed, and copy, "nothing moves" and "last history picture" on delay.

## 3. Is the clue there? (P0-CW2)
Share of clips where the hidden property is read correctly from the history, with whole pairs held out (speed and delay use fixed rules set by hand, so nothing is held out there). The best of a few simple methods is shown. "True positions" uses the simulator's numbers; "pictures" uses positions we measured in the pictures.

| Task | From true positions | From pictures | Clips |
|---|---|---|---|
| Speed | (not run) | 100 | 180 |
| Action delay (group 0 to 5+) | (not run) | 100 | 280 |
| Door | 100 | 100 | 600 |
| Portal exit | 100 | 99.4 | 512 |
| Pusher displacement | 100 | 99.0 to 99.8 | 512 |
| Contact friction | 100 | 99.8 to 100 | 512 |
| Motion damping | 100 | 99.8 to 100 | 512 |
| Arm mass | 99.2 to 99.6 | 90.6 | 512 |
| Gripper carry | 100 | 74.6 with a crude method; the copy trick reaches 98.6 | 512 |

**How the picture numbers were made:** portal exit and arm mass needed a second, better way of finding the objects (first tries: 64.5 and 89.3). Arm mass needs a curved rule: a straight-line method gets only 52.7 even from true positions.

**Limit:** a high number means the property **can** be read. A lower number (arm mass, gripper) may be our crude picture-measuring, not a missing clue.

## 4. The simulator matches the released data
We load the authors' own PushT world and replay the released friction clips from their stored start and commands. **512 of 512 clips stay within 0.01 px** (of 512) for all 20 steps. Our drawn pictures look the same but are not identical: up to 3 % of pixels differ slightly, at edges, probably from another version of the drawing library. So a test drawn by us is compared only with other sets drawn by us.

## 5. The harder friction test (P0-CW4)
**Usable, with one warning below.** Six sets and a control, 256 pairs each, drawn by us with the authors' own PushT world (seed 20261230). In every set the two current pictures are byte-identical and the commands are the same, so **the current picture alone, and the commands alone, give exactly 50 %.**

| Set | What is new | Copy picture 1 / 2 | Best "copy" trick on *history* | Solver, noisy positions | Clue (px of 224) | Answer gap (px of 224) |
|---|---|---|---|---|---|---|
| `exam_same` | Control: the released push, drawn by us | 50.0 / 50.0 | 50 | 96.7 | 3.2 | 2.5 |
| `exam_direction` | Second push turned by 8 to 45 degrees | 50.0 / 50.0 | 54 | 96.7 | 3.2 | 1.9 to 2.7 |
| `exam_strength` | Second push longer and faster | 50.0 / 50.0 | 70 | 96.7 | 3.2 | 3.8 to 21.6 |
| `exam_contact` | Second push somewhere else on the block | 50.0 / 50.0 | 61 | 96.1 | 3.2 | 1.9 to 15.1 |
| `history` | New first push, released second push | 50.0 / 50.0 | 51 | 99.0 | 1.4 to 10.5 | 2.3 to 2.5 |
| `friction` | As `history`, with other friction values | 50.0 / 50.0 | 50 | 99.4 | 1.4 to 10.8 | 2.3 to 2.7 |
| `all` | New first push, new second push, other frictions | 50.0 / 50.0 | 54 | 98.0 | 1.4 to 8.5 | 1.9 to 14.1 |

**What these checks can and cannot show**
- **Copying gives 50 % because we chose the pairs that way**, from a pool three to five times larger, so that copying helps as often as it hurts. On the *history* measure we did not balance, and copy tricks reach up to 70 % (`exam_strength`). Always show the copy trick beside a model's history score.
- **Solver:** it simulates the seen history with each friction and picks the better fit. With exact positions it scores 100 % in every set, which only confirms our own simulator. The informative number is the noisy one: 0.5 px (of 512) and 0.5 degrees of error.
- "The solver can do it" shows that the answer is there, not that a model can find it.

**Warning: a weak hint in the starting layout.** In `history`, `friction` and `all`, the two clips must end in the same place, so they must start in slightly different places. That start hints at the friction. We dropped the pairs with the strongest hint. How often friction is guessed from the first layout and the first two commands (four methods, %):

| Set | Before selection | Trained on the pairs we did not choose, tested on the final set |
|---|---|---|
| `history` | 60 to 78 | 52 to **63** |
| `friction` | 59 to 76 | 52 to **63** |
| `all` | 52 to 67 | 51 to **58** |

So the hint is weaker after selection but **not gone**. Our models never train on these pushes, so they cannot learn it. But this generator must not be used for training data without solving this first. In the four `exam_` sets the first pictures are byte-identical, so no such hint exists. (The simulator's raw start numbers differ by about 0.13 px of 512, enough for a classifier to read, but no picture shows it.)

**Other limits**
- The `friction` set has only 3 of the 6 planned friction pairs (0.02 and 0.8, 0.05 and 0.3, 0.05 and 1.5). With the released second push, the others move the block too similarly to be marked. The `all` set has all six, unevenly (19 to 61 pairs each).
- In the three sets with a new first push, pictures 2 and 3 show the block in the same place, so the clue is the change from picture 1 to picture 2.
- The `exam_` sets start from the 256 released Development clips, one pair per clip. They are new pushes, not new starts.
- Selected pairs are fairer, but less natural than random pushes.

## 6. How exact must a model be?
We took the true answers, moved and turned the block by a random error, redrew the picture and used the official formula (all 256 pairs, average of 5 random draws; single draws differ from the average by up to about 5 points). Friction shows a T, damping a square of size 40. The error is independent in the two worlds; errors shared by both worlds cost less. "Typical" is the median.

| Typical error: centre (px) / turn (degrees) | Friction: accuracy | history | NRE in three spaces | Damping: accuracy | history | NRE in three spaces |
|---|---|---|---|---|---|---|
| 0.12 / 0.13 | 100.0 | 100.0 | 0.14 / 0.10 / 0.02 | 100.0 | 100.0 | 0.13 / 0.08 / 0.04 |
| 0.23 / 0.26 | 100.0 | 100.0 | 0.31 / 0.23 / 0.09 | 99.6 | 99.9 | 0.27 / 0.18 / 0.14 |
| 0.36 / 0.37 | 99.9 | 99.1 | 0.54 / 0.43 / 0.21 | 96.6 | 97.8 | 0.44 / 0.32 / 0.30 |
| 0.47 / 0.51 | 99.5 | 95.0 | 0.81 / 0.73 / 0.38 | 92.9 | 93.8 | 0.62 / 0.49 / 0.54 |
| 0.60 / 0.62 | 97.5 | 88.5 | 1.15 / 1.12 / 0.62 | 88.4 | 87.3 | 0.85 / 0.73 / 0.86 |
| 0.70 / 0.77 | 94.3 | 82.4 | 1.44 / 1.53 / 0.87 | 83.8 | 81.2 | 1.13 / 1.04 / 1.26 |
| 0.83 / 0.88 | 91.5 | 77.2 | 1.75 / 1.98 / 1.14 | 81.0 | 76.3 | 1.36 / 1.31 / 1.64 |
| 0.93 / 1.01 | 89.2 | 73.5 | 2.10 / 2.55 / 1.51 | 78.4 | 72.1 | 1.65 / 1.70 / 2.18 |
| 1.16 / 1.31 | 82.9 | 66.1 | 2.78 / 3.95 / 2.35 | 75.0 | 65.5 | 2.23 / 2.69 / 3.48 |
| 2.33 / 2.55 | 67.1 | 54.8 | 5.89 / 14.05 / 9.62 | 60.2 | 54.4 | 4.75 / 9.54 / 13.35 |
| *Best published, per measure (REPORTED)* | *91.0* | *92.8* | *0.297* | *79.9* | *81.8* | *0.237* |

The three spaces are: pictures averaged over 2 x 2 px, pictures averaged over 16 x 16 px, and the positions of the block's corners. Accuracy and history are given for the first.

The last row takes the best Test score for each measure, so it can mix models: on friction, accuracy and NRE are COJA's and history is LeWM's (sources: `20_…` §2).

**What a model needs** (typical centre error in px of 224; turn error in degrees is about 1.1 times that):

| | To equal the best accuracy | To equal the best history | To clearly beat both (exact test) | To equal the best NRE |
|---|---|---|---|---|
| Friction | 0.85 | 0.51 | 0.45 | 0.22 |
| Damping | 0.87 | 0.69 | 0.57 | 0.21 |

"Clearly beat" means 94.1 / 95.7 on friction (256 independent pairs) and 86.7 / 88.3 on damping. The 256 damping pairs are only 128 separate scenes: pairs 2k and 2k + 1 show the same scene with the block sliding opposite ways. So damping needs a larger lead to be sure.

- **NRE depends on the space it is measured in.** The same friction predictions (smallest error) score 0.14, 0.10 or 0.02, depending only on how a picture is turned into numbers. Each model uses its own internal space, so **NRE values of different models are not directly comparable.** We tested three simple spaces, not a trained one.
- **The other two scores depend on it too, but less:** accuracy by up to 6 points and history by up to 11 between pictures and corner positions. Between the two picture spaces both differ by about 2 points at most.
- This affects our own "beat all three" target (D-170).

## 7. How little the history matters to the ordinary error
Share of the picture change that can only be predicted by using the history, compared with a model that predicts "nothing moves":

| Task | Cells of 1 px | Cells of 8 px |
|---|---|---|
| Friction | 5.0 % | 1.2 % |
| Damping | 9.0 % | 3.8 % |
| Arm mass | 3.2 % | 1.1 % |
| Gripper carry | 1.7 % | 2.9 % |
| Portal exit | 14.5 % | 14.3 % |
| Displacement | 26.4 % | 26.3 % |

**Our reading (a hypothesis, not measured):** early in training, a model lowers its error far more by learning ordinary motion than by reading the history, so it may never learn to read it. Once ordinary motion is learned, the history part is all the error that is left. This is the reason for the two-step design in `21_…`, and CW2 tests it.

## 8. Are the Phys-ICL scores comparable?
**We cannot confirm it.** [Phys-ICL](https://arxiv.org/abs/2612.10457) says 87 of its 256 friction pairs are "pre-contact" one step ahead, which caps its score at 66 %. In the Development data, all 256 friction pairs still show the same block at raw step 11 and none does at any step from 12 to 19; the exam is at step 15. So its setup or its pairs seem to differ. Its paper does not say which split was used, and we have not looked at Test. Its displacement NRE of 0.016 stays listed as REPORTED and is not used as our target.

## 9. Independent review
**Checkpoint 2 (2026-12-30, fresh reviewer, files only).** It found the shortcut results (§2) sound, and §5, §7, §8 and parts of §6 worded too strongly. It compared all 41 official output files and every table with the raw results, repeated the action-delay finding on its own, and redrew 896 pictures without a difference. Its points:

| # | Point | What we did |
|---|---|---|
| 1 | "No real leak" was wrong: a hint of 60 to 65 % remained, hidden by our own filter | Agreed. Filter, numbers before and after, and a warning are in §5; its stronger method is now part of our check |
| 2 | Report, results and script were out of step while we were still fixing | One final build; script and data hashes are in the results file |
| 3 | §8 used a wrong reason (ties) and claimed too much | Reason removed, conclusion softened, steps named |
| 4 | "Block error" was unclear | Now the median centre and turn error |
| 5 | History also moves between spaces, by up to 11 points | Added to §6, D-170 and the plan |
| 6 | "NRE cannot rank models fairly" too strong | Reworded |
| 7 | §7 stated a guess as a result | Marked as a hypothesis; two scales shown |
| 8 | §10 said the checks never changed | Corrected in §10 |
| 9, 11 | Missing and empty check results | §5 now says which checks are informative |
| 10, 13, 14 | Wrong speed cell, wording, labels, one wrong entry in the results file | Corrected. One suggestion not followed: the "best published" row is not all COJA, so it is labelled per measure |
| 12 | One random draw, few pairs, repeated clips | 5 draws on all 256 pairs; every exam clip used once |

The pre-registration had its own two reviews (`prereg_cw1_cw2.md` §9). The scripts had a separate code review: six points, all fixed.

## 10. Changes and corrections during CW0
- **The harder friction test was rebuilt several times**, always before any model existed:
  - Version 1 gave friction away through the block's starting place.
  - Version 2 always aimed the exam push from the low-friction world, and a counting mistake in our balancing (true + true counted as one) left the copy trick at 58.6 %.
  - After the reviews: every exam clip is used once (before, about 165 different clips in 256 pairs), and the goal marker sits where the released clips have it.
- **The checks changed too, not only the generator:** the solver now compares both history pictures (before, only the second, so it failed on the `exam_` sets); its noise also covers the pusher; a flag shows whether the first pictures are identical; the hint is measured on the pool before selection and with two methods the selection never used. Without the first change the `exam_` sets could not be judged at all; the others make the checks stricter or clearer.
- **Drawing bug, ours, found and fixed.** Our pictures of a stored state set the block's position before its angle. In this physics library that moves the block, so blocks were drawn about 3 px off after a 10 degree turn, and up to 39 px off at worst. It affected every harder-friction picture before the final build and an early version of the §6 table; both were redone. While searching for it we first blamed rounding and tried a wrong fix, which we removed. Simulated positions, the official scores (§2), the clue checks (§3) and the replay (§4) never used that code. The replay check now also tests that a picture depends only on the state (400 of 400 pass).
- **Wrong block in the damping half of §6 (found 2026-12-31, after this report was final).** We had redrawn the damping answers with a T. The block there is a square. An independent reviewer noticed the square while checking the CW1 rules; we then found our own mistake. Redone with `scripts/cw0_precision.py`: damping is more forgiving than we said (0.87 px instead of 0.70 to equal the best accuracy). Two friction rows were repeated as a control and agree with the old ones. Nothing else used that drawing.
- **New facts about damping (2026-12-31):** the block has two sizes. In a sample, 121 of 150 Training clips show size 30 and 29 show size 40, but all 60 Development clips show size 40. So most of the Training clips look different from the exam.
- Raw-pixel numbers in the older notes (for example friction copy NRE 2.89) differ slightly because pictures are now averaged over 2 x 2 px.
- The official speed scorer crashes with numpy 2.6. We pin numpy 2.2.6; the GPU machine needs the same.
