# CW1 and CW2 pre-registration: first build, then which of our parts help

> **Scope (S4).** The Phase 0 and CW0 results behind this plan describe what can be learned **in principle** from the simulator. They are not evidence that a model can learn it. CW1 and CW2 are the first tests of that.

**Status:** DRAFT 4, 2026-12-30, after two independent reviews and a re-check (§9). **Not frozen.** **Training is not approved:** it needs CW0 passed, a confirmed GPU and the owner's "go".
**Model and versions A, B0, B, C, D:** `docs/planning/21_OWN_MODEL_DESIGN.md` §4. **Plan:** `docs/planning/20_CONTEXTWORLD_PLAN.md`.

## 1. Questions
- **CW1:** does the eye keep the clue? Do our models train stably, and does one of them beat guessing on contact friction?
- **CW2:** which of our parts raise the scores on contact friction and motion damping: the split rule S, fine motion O1, the belief O2?
- Chosen training data (O3) is **not** part of this pre-registration. It gets its own, with the control named in `21_…` §4. The plan (`20_…` §6) had O3 in CW2; moving it is part of D-171.

## 2. Data
- **Training:** ContextWorld Training split of the task, mixed half and half with the original PushT data, as in the paper. Nothing else.
- **Held-out training pairs:** 10 % of the Training pairs, chosen by a fixed hash of the pair number, whole pairs only. No training run ever sees them. They are used for the eye tests, the settings search and fitting readouts.
- **Development** (256 pairs per task): used to compare versions, so its scores are optimistic and are never the headline.
- **Test:** not downloaded and not opened before CW4.
- **Harder friction sets** (seed 20261230): every version is scored on them, for information. They choose nothing. A new set with a new seed is made for CW4 and scored once.
- **Confidence set:** 1,000 new pairs from our simulator, own seed. **Both clips of a pair have the same start and the same pushes**, so the first picture and the commands cannot give friction away. (The harder sets do have a weak hint of that kind, CW0 report §5.) One tenth show no clue at all; the rest have clues spread evenly from 0 to 10 px. Split by pairs into half A (fitting) and half B (testing). Used only for the confidence test. **To do before CW2 starts:** build it and log its checks here.
- **What the model may see:** pictures and commands. The training target is the next training picture. Development and Test answer pictures are never used in training. Hidden values, simulator state, and pair or condition labels are in no loss.
- **Where labels are used:** three readouts, all outside the model: block pose (eye test), hidden property (clue test), and friction (confidence test).

## 3. Fixed in advance
| Item | Value |
|---|---|
| Same for all versions | Eye (within a seed), data order, steps, batch size, total size within 5 % |
| Optimiser | AdamW, weight decay 0.001, gradient clip 1.0, 5 % warm-up then cosine to zero, batch 128, 16-bit (bf16) |
| Short recipe | 8,192 steps of 128, the authors' short recipe length |
| Eye recipe | AdamW, learning rate 0.0003, weight decay 0.001, warm-up and cosine as above, batch 64, 30,000 steps. Half ContextWorld Training pictures, half original pictures. Absolute pixel error; pixels that differ from the previous picture by more than 8 levels count 10 times |
| Settings search | Learning rate only: 0.00005, 0.0001, 0.0003, 0.001. Friction, version A, one seed, short recipe. Chosen by the **prediction error on held-out training pairs**, not by accuracy. The same value is then used for every version |
| Seeds | 3 per version and task: 1, 2, 3 |
| Failed runs | A run that diverges or gives invalid numbers **counts as a failure** of that version. Only a machine fault (power, disk, lost connection) allows a rerun with the same seed, and it is logged |
| Checkpoint used | The last one |
| Runs | CW1: 3 eyes, 4 short runs for the learning rate, 6 short runs (A and B, friction). CW2: 18 more short runs (A and B on damping; B0, C on both), 6 for D, 2 long runs |
| Hours | CW1 at most 45, CW2 at most 80. If measured speed does not allow all runs, D is moved to later, then C. A, B0 and B are never cut, because they answer the main question. Logged before CW2 starts |
| Length of the long runs | The hours CW3 can afford per run (about 7, `20_…` §7), set from CW1 timing **before any CW2 score is seen** |
| Scored numbers | The flattened grid of the frozen eye, each channel scaled to unit variance on training pictures. No separate scoring layer |

## 4. Measures
1. **Primary: Accuracy** on Development from the official scorer, mean of 3 seeds.
2. **Secondary: History**, same scorer. Inside a pair the current picture and the push are identical, so **anything above 50 % on either measure can only come from using the history.**
3. **NRE** in our own numbers, compared only between versions **with the same seed** (each seed has its own eye). We also decode our predictions into pictures and compute NRE on pictures averaged over 2 x 2 px. NRE depends on the space it is measured in (CW0 report §6), so against other models it is shown but proves nothing on its own.
4. For versions B0 to D also: the first guess's own error on held-out pairs. As a wiring check, the scores with a blank history: accuracy must be exactly 50 % and history 0 %.
5. Beside every table: the copy trick and COJA's published scores.
6. **Uncertainty:** two-sided 95 % intervals from 10,000 bootstrap draws over whole pairs, seeds averaged inside each pair. This covers the choice of clips, **not** training luck, so every seed's score is always listed too.

## 5. Decision rules

### CW1
| Check | Pass |
|---|---|
| **Eye keeps the clue** | A small fixed readout (four convolution layers, fitted on 80 % of the held-out training pairs, tested on the other 20 %, whole pairs) reads friction **and** damping from the eye's history grids with at least 95 % accuracy |
| **Eye keeps the position** | The same kind of readout finds the block with a median error of at most 0.25 px, 90 % of errors at most 0.5 px, and a median angle error of at most 0.5 degrees |
| **Stable** | All 3 seeds of A and of B finish with valid numbers and predict held-out pairs with less error than "nothing moves" |
| **Beats guessing** | Friction accuracy of **A or B**, short recipe: lower 95 % limit above 60 % |

- **The readout is chosen first, on the raw pictures**, before any eye is scored. It must meet all the limits above there; if it does not, the readout is made stronger, not the limits weaker. Then it is fixed, trained afresh on each eye's grids, and the same limits apply. All three eyes must pass.
- **Why A or B:** the authors' short run without their extra training term reached only 53.5 % on friction (REPORTED), so the plain model A will probably fail. That failure is the known problem S is meant to fix. The plan (`20_…` §6) names only the plain model, so this wording needs the owner's yes (D-172).
- The friction runs of A and B in CW1 are reused in CW2.

### CW2, short recipe, friction and damping, 3 seeds
A part is **shown to help** only if all four hold:
1. the mean accuracy over both tasks rises by at least 2 points;
2. the lower limit of the paired 95 % interval of that rise is above 0;
3. the rise is positive in **each** of the 3 seeds;
4. neither task falls by more than 3 points.

Otherwise the result is **"not shown"**. It is not proof that the part is useless.

**If a task gives no information:** if **both versions being compared** are within 3 points of 50 % on one task, that task cannot separate them. That comparison then uses the other task alone, asking for at least 4 points, and we report the chance-level task as a failure. Step 4 then uses the other task alone too. This is a real possibility on damping (`21_…` §2).

**Failed runs** (§3) count as 50 % for that seed, in every comparison.

| Step | Comparison | Question | Next |
|---|---|---|---|
| 1 | B0 against A | Does the two-part structure help? | Information only |
| 2 | B against B0 | Does the **split rule S** help? | Base = B if shown, otherwise the one of A, B0 and B with the highest mean accuracy |
| 3 | C = base + match table, against base | Does **O1** help? | Base = C if shown |
| 4 | D = base + belief, against base | Can **O2** be kept? | Keep if the lower 95 % limit of the change is above −5 points |

- If the base after step 2 is A, the match table is added to A's input, and D is not run, because A has no code to replace.
- **"Best version"** always means the last base on this path, or D if it is kept, also when nothing is shown to help.

**How reliable is this rule?** ESTIMATE, from a simple simulation (clip noise of 30 points per pair and task, 3 seeds, training luck independent between tasks):

| Spread between seeds | Useless part called helpful | +5 on both tasks found | +10 on both found | +10 on one task only found | Harmless belief kept |
|---|---|---|---|---|---|
| 1 point | 4 % | 95 % | 100 % | 90 % | 95 % |
| 3 points | 9 % | 79 % | 100 % | 71 % | 87 % |
| 5 points | 12 % | 56 % | 92 % | 51 % | 78 % |
| 10 points | 11 % | 31 % | 58 % | 28 % | about 66 % |

With only one usable task, a harmless belief is kept about 62 to 74 % of the time (computed by the reviewer). The real spread is read from CW1. Small gains can be missed, and one false "helps" among several comparisons is possible. **These are Development findings about our recipe.** They become claims about Test only if the version without the part is also run in CW3 and scored in CW4.

**Confidence test (O2).** Separate from whether D is kept. It decides only whether we may say that the model **knows how sure it is**.
- **Readout, the same steps for D and for the base:** on half A, fit a logistic readout of friction (0.05 or 0.8, the released values; penalty chosen by 5-fold cross-validation inside half A, pairs kept whole), then one temperature on the held-out folds. For D the readout sees the 16 means, and its probability is averaged over the curves (1,000 draws). For the base it sees the 32 numbers. Probabilities are kept between 0.001 and 0.999.
- **Test on half B. Pass if all hold.** Point 1 uses the log-loss averaged over the 3 seeds inside each pair; points 2 and 3 must hold in at least 2 of the 3 seeds.
  1. D's log-loss is lower than the base's, with the whole 95 % interval of the difference below 0;
  2. the calibration slope (logistic regression of the truth on the log-odds) is between 0.7 and 1.4;
  3. on clips with no clue, the median distance of "probability of slippery" from 50 % is at most 15 points.
- **What a failure means:** the released training data never shows a weak clue, so failing may mean "never saw this" rather than "belief does not work". We report it as "confidence not shown".

**Does it understand friction or remember one push?** All released friction clips show the same push at different places. So:
- For every version we report accuracy on the harder sets beside the control set `exam_same` (the released push, drawn by us). If the 95 % interval of `exam_same` minus Development lies wholly below 0, our drawing style matters, and the harder results carry that warning.
- If the best version's lower 95 % limit on the `history` set is not above 65 %, we say only that it **"solves the released push"**, never that it "works out friction". The limit is 65 % because the starting layout alone can give up to about 63 % there (CW0 report §5).

### Long run and the stop-or-continue check, at about 125 hours
Short runs cannot be compared with published scores from full recipes. So the best version gets **one long run per task** (seed 1), of the length CW3 can afford. The published numbers are Test scores and ours are Development scores, so this check is only a guide.

| Long run, point estimate | Recommendation to the owner |
|---|---|
| Within 5 points of the best published score, or better, on both tasks (friction 91.0, damping 79.9) | Continue to CW3 |
| That on one task only | Owner decides. We recommend continuing with the tasks like the one that worked, and one redesign for the other |
| On neither, but the short runs reach the authors' short COJA run within 5 points on at least one task (friction 80.9, damping 66.0; REPORTED, one seed, started from trained weights while ours start from zero) | Owner decides: a redesign, a longer recipe, or fewer tasks |
| None of these | Stop and report why |

"Continue" is not a promise to win: CW4 needs clearly more (§6). The owner decides in every case.

### Every other outcome
At most **two redesigns** in CW1 and CW2 together (`21_…` §6). After a redesign, every version still being compared is run again.

| What happens | Next step | Uses a redesign? |
|---|---|---|
| An eye test fails | Redesign 1 (4 px cells), then the eye tests again | Yes |
| It fails again | Stop and report | |
| A or B is unstable | Halve the learning rate for **all** versions once and repeat the 6 runs | No, but only once |
| Still unstable | If only A fails, continue without A and report that A failed. If B fails, stop and report | |
| Neither A nor B beats guessing | First time: next unused redesign, then repeat CW1. Second time: stop and report, as the plan says | Yes |
| B0, C or D is unstable in CW2 | It counts as "not shown". No rerun | No |
| A or B is unstable on damping in CW2 | Failed seeds count as 50 %. No rerun | No |
| Redesign 2 is needed (eye and predictor trained together) | The versions no longer share one fixed eye, so §3 to §5 need a written, reviewed amendment **before** it runs | Yes |

## 6. What "beats" will mean in CW4 (pending the owner's decision D-170)
**Test used:** the mean of 3 seeds, as a number of pairs out of 256 and rounded down, against the published score with an exact one-sided binomial test at 5 %. This is on the careful side, because it ignores that each pair gives two decisions and that three seeds are averaged.

| Measure | Published | We need at least |
|---|---|---|
| Friction accuracy / history | 91.0 / 92.8 | **94.1 / 95.7** |
| Damping accuracy / history | 79.9 / 81.8 | **84.4 / 85.9** |
| Arm mass accuracy / history | 91.0 / 93.6 | **94.1 / 96.5** |
| Gripper carry accuracy / history | 76.4 / 84.6 | **81.2 / 88.7**, and beat the copy trick |

- The official configuration files give 256 pairs for these tasks. If Test differs, the numbers are recomputed with the same formula.
- If D-170 = A, "beats" needs accuracy **and** history. If D-170 = B, NRE must be lower as well.
- Against the copy trick (gripper carry, 98.6 %) we compare pair by pair on the same clips, with an exact sign test. By the table's formula it would take 100 %, so a win there is unlikely.
- A published 100 % can only be matched; we say "matches". Pusher displacement (98.63) would need all 256 pairs right. Speed has its own number of clips, so its threshold is worked out before CW3.
- The result is about these three trained models. Published scores have their own uncertainty, mostly from single runs, which we cannot include. We say both.

## 7. Known weak points
- Three seeds give only a rough idea of training luck.
- The short recipe may favour versions that learn quickly.
- Three harder sets keep a weak hint in the starting layout (CW0 report §5). Our models never train on such pushes. If O3 later does, the hint must be removed or measured first.
- The confidence set and the harder sets are drawn by us, and the pictures differ slightly from the released ones (CW0 report §4).
- The learning rate is chosen on version A and may suit it better than the others. This works against our parts, not for them.
- The authors' log reports that small correction heads on a frozen encoder failed on damping, and that COJA **from zero** reached only 51.0 % there with the full recipe (49.4 % for a short run without COJA). Ours also starts from zero and may fail the same way (`21_…` §2).

## 8. Changes after freezing
Every change is listed here with its date and reason. None may be made after seeing the result it affects.

*(none)*

## 9. Independent review
**Review 1 (2026-12-30, fresh reviewer, files only): do not freeze.** 4 blockers, 10 major, 2 minor. We recomputed its statistics and agree with them.

| # | Point | What we did |
|---|---|---|
| 1 | Versions B to E could not be run as written | Every version is defined with one shared interface (`21_…` §3.3, §4); full decision path in §5 |
| 2 | B against A did not test the split rule | Control B0 added: same modules, ordinary training |
| 3 | Confidence test could not fail | Replaced: separate set with weak and missing clues, no fitting on it, three conditions; the belief's training loss is stated |
| 4 | The 125-hour check mixed method and training budget | Short runs are compared with short runs; one long run is compared with full recipes |
| 5 | Training luck ignored | Same sign in every seed, a limit on losses per task, "not shown" wording, error rates listed |
| 6 | Memorising the push would pass | Harder sets reported for every version, with a limit on what we may claim |
| 7 | "Beats" fixed something the owner has not decided | §6 marked pending D-170; history added |
| 8 | Weak formula for the thresholds | Exact binomial, one named test |
| 9 | CW1 left room to tune until it passes | Optimiser and search fixed; chosen by prediction error on held-out pairs; the exception is now an owner decision (D-172) |
| 10 | The eye check could miss a lost clue | Clue test added; position test now includes angle and the worst cases; a 4 px redesign counts as a redesign with reruns |
| 11 | The correction could do non-history work | Order and scaling stated; first guess's error and blank-history score reported. The scores themselves cannot be raised without history (§4) |
| 12 | O3 was confounded | Moved out of this pre-registration; its control is named |
| 13 | Negative evidence not cited | Added to `21_…` §2 and §5, and to §7 here |
| 14 | Part claims never reach Test | Labelled as Development findings |
| 15 | Wording and consistency | All corrected |
| 16 | Open prerequisites | CW0 report §5 filled in; D-171 still needs the owner |

**Review 2 (2026-12-30, another fresh reviewer, draft 2): do not freeze yet.** 3 blockers, 6 major, several minor; "all can be fixed in the text". We checked its citations and error rates and agree.

| # | Point | What we did in draft 3 |
|---|---|---|
| 1 | The correction was rescaled and never scaled back | The weight moved into the loss; the target is not rescaled |
| 2 | Confidence test unsound | Same readout steps for both versions, fitted on half A and tested on half B; every quantity defined; separated from keeping D |
| 3 | Dead ends and a wrong statement about the plan | Table "Every other outcome"; "best version" defined; A, B0 and B are never cut |
| 4 | B against B0 changed more than the split | Source weighting is now the same for all versions; S is defined to include the head start |
| 5 | The shared interface was not shared | 32 numbers in every version; draw in training, mean in scoring |
| 6 | The long run could not be afforded in CW3 | Capped at CW3's hours, set before any CW2 score; a row for mixed results |
| 7 | A harmless belief was often rejected | Margin −5; error rates listed |
| 8 | Evidence against us on damping was missing | Cited in `21_…` §2 and §7 here; rule for a chance-level task |
| 9 | The eye test left room to tune | Eye recipe fixed; control on raw pictures |
| 10 | Minor points | Fixed: stable check, blank-history check, thresholds, Test size, intervals, references |

**Re-check of draft 3 (2026-12-30, same reviewer as review 2):** the three blockers are gone. Freeze "yes" once three text gaps are closed and the owner has decided D-171 and D-172 (D-170 can stay open, because §6 covers both options). Closed in draft 4:

| # | Gap | Fix |
|---|---|---|
| N1 | A weak readout made the eye test easier | Readout chosen on raw pictures first; the limits never move |
| N2 | Some choices were still open after seeing results | One definition of "best version"; chance-level rule per comparison; failed seeds count as 50 %; redesign 2 needs a reviewed amendment |
| N3 | How the 3 seeds combine in the confidence test | Defined; pairs stay whole; friction values named |
| | The up-weighting in S does almost nothing with this optimiser | Removed from the design |

**Before freezing:** a short check that draft 4 matches these fixes.
