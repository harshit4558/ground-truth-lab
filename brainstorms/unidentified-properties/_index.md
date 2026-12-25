# Unidentified properties: index

**Status:** developing. Exploratory pilots only; nothing here is a confirmed result.

| Version | Date | Summary |
|---|---|---|
| [v1](unidentified-properties-v1.md) | 2026-12-25 | Why each property is hidden, 11 ideas, sources |

## Pilot 1 notes (exploratory, development seeds)
> **CORRECTION (2026-12-25, code review):** the simulated wrist torque read **twice** its true value, so its noise was
> in effect half of what was stated (2.5 cm lever, not 5 cm). Every "wrist torque" score below is too optimistic and
> must not be quoted. The drag, roll and missing-data handling also had defects. Pilot 3 replaces this table.

Score = share of prior variance explained by the guess (1 = known, 0 = nothing learned). 1,250 objects per shape, "expected" noise, gravity varying. These numbers were seen while the features were being tuned on the same objects, so they are optimistic.

| Property | Without wrist torque or reference puck | What helped | With it |
|---|---|---|---|
| Table friction scale | −0.20 to 0.06 | drag a known reference puck | 0.98–0.99 |
| Gravity | 0.78–0.90 | hold a known reference puck | 1.00 |
| CoM x, y (box, cylinder) | 0.53–0.64 | wrist torque in a level hold | 0.88–0.94 |
| CoM z (box, cylinder) | 0.10–0.12 | wrist torque in a 60° tilt, with a wrist-droop correction | 0.88–0.90 |
| CoM offset (sphere) | −0.16 | wrist torque | 0.64: still partial |
| Rolling friction | −0.10 to −0.03 (roll data not used) | motion fit to the coasting track | under test in pilot 3 |

## Decisions and open points
- The wrist-torque noise level is an **assumption** (PROPOSED: force noise × 5 cm lever). The owner needs to confirm it.
- The reference puck is extra equipment, so results with and without it are separate claims.
- The first pilot was stopped at 73 of 90 chunks because the rolling probe was replaced. Pilot 2 was stopped after the
  code review and is not used.
- Fixed before pilot 3: torque converted to physical units (checked against lever × weight); drag loads cut from 3/12 N to
  1/4 N because heavy loads tipped objects; each tap re-places the object and waits until it is still; a failed tap no
  longer discards the good one; missing values are marked, not set to 0; data chunks are stamped with the source version.
- Known weakness: tall high-friction cylinders can still tip while dragged (noise-free check on 14: 6 light and 2 heavy
  strokes more than 10% off). The seen tilt is now a feature, used to pick the better stroke.
- A press-force and tilt controller was tried for the drag and rejected: it made spheres much worse.
- A confirmatory run needs its own pre-registration, independent review and fresh seeds.

## Pilot 3 (2026-12-25, corrected probes, exploratory; replaces the pilot 1 table)
600 new objects per shape (480 to learn from, 120 to score), gravity varying, "expected" noise, torque noise = force noise × 5 cm (assumed). Score [lower confidence bound]. The bar for "identifiable" is a lower bound of at least 0.75. Several settings were compared without correction, so this is not a confirmed result.

| Property | Extra needed | Box | Cylinder | Sphere |
|---|---|---|---|---|
| Table friction scale | reference puck | 0.98 [0.97] | 0.98 [0.97] | 0.97 [0.96] |
| Table friction scale | none | −0.11 [−0.34] | 0.00 [−0.21] | −0.02 [−0.22] |
| Gravity | reference puck | 1.00 [1.00] | 1.00 [1.00] | 1.00 [1.00] |
| Gravity | none | 0.84 [0.80] | 0.74 [0.67] | 0.90 [0.86] |
| CoM x | wrist torque | 0.93 [0.90] | 0.84 [0.79] | n/a |
| CoM y | wrist torque | 0.87 [0.82] | 0.84 [0.79] | n/a |
| CoM z | wrist torque | 0.74 [0.63] | 0.85 [0.81] | n/a |
| CoM offset | none | n/a | n/a | 0.82 [0.69] |
| Rolling friction | none | n/a | 0.65 [0.44] | 0.81 [0.71] |

- Sphere rolling friction was 0.80-0.87 [0.68-0.82] across the four sensor sets: near the bar, not clearly over it.
- Cylinders visibly tilt more than 5° in a quarter of the drag strokes; friction is still read well (0.91 lower bound).
- The control targets that should be unlearnable stayed at about 0 or below, as they should.
- Next: test torque noise at several levels, then pre-register a confirmatory run on fresh seeds.

## Active learning (E0c-A, D-155): first development run, 2026-12-25
**Exploratory. Not pre-registered, not reviewed, and run on E0b data that was analysed before.** Module `src/gt/analysis/active.py` (6 tests), script `scripts/p0_active.py`. Original five actions; 300 test objects per shape, 1,000 two-object scenes. Mean score over all properties (1 = known) after 2 actions:

| | Random | Hand checklist | Best fixed order | Active | Oracle (cheats) |
|---|---|---|---|---|---|
| Box | 0.29 | 0.34 | 0.39 | 0.39 | 0.52 |
| Cylinder | 0.25 | 0.27 | 0.32 | 0.32 | 0.47 |
| Sphere | 0.39 | 0.39 | 0.46 | 0.48 | 0.59 |
| Attached + pinned both right | 0.841 | not run | 0.920 | 0.922 | not run |

- Active clearly beats random and the checklist early on, but mostly **ties with the best fixed order**. Sphere: small gain at steps 2 and 3 (error lower by 0.019 ± 0.016 and 0.014 ± 0.012). Cylinder: slightly worse at steps 3 and 4 (0.012 ± 0.010 and 0.016 ± 0.009). No correction for multiple comparisons.
- Likely reason (hypothesis): with five fixed actions, each run once, the same order suits almost every object. For boxes, all 300 objects got the same first three actions.
- The oracle picks actions by looking at the true error, so part of its lead is luck that no real chooser could get.
- Beliefs were overconfident; a noise factor learned on training objects helped. Mass is still too confident (90% intervals cover 76-83%).
- Next: add the new probes (same objects as pilot 3), then adjustable actions (choose force or speed) and a time cost, where adapting has more room to help.

### Second development run: original + new actions (10 for boxes, 11 for the others)
Same status: exploratory, not reviewed. Only 480 training and 120 test objects per shape (pilot 3). Mean score over all properties after 4 / 5 actions:

| | Random | Best fixed order | Active | Oracle (cheats) |
|---|---|---|---|---|
| Box | 0.33 / 0.42 | 0.75 / 0.77 | 0.67 / 0.74 | 0.86 / 0.87 |
| Cylinder | 0.37 / 0.43 | 0.67 / 0.75 | 0.64 / 0.72 | 0.83 / 0.86 |
| Sphere | 0.46 / 0.53 | 0.71 / 0.81 | 0.70 / 0.80 | 0.90 / 0.92 |

- **The new actions matter far more than the order.** All five original actions together reached 0.50 / 0.41 / 0.60 (box / cylinder / sphere); five well-chosen actions from the larger set reach 0.72-0.81. The two runs differ in training size (9,600 vs 480), which works against the new set.
- **Active does not beat the best fixed order** at any of the first seven steps; every difference is within its error bar. It is well ahead of random.
- **By robot time, mixed:** at 8 s the time-aware fixed order is better in all three shapes, and at 15 s in box and sphere; at 40 s active is better for spheres (error lower by 0.089 ± 0.031). Five budgets × three shapes with no multiplicity correction. Action times are rough guesses.
- **The test is not yet fair to active choice.** 90% intervals cover only 54-84% with 480 training objects, so its idea of what it does not know is unreliable. The fixed order does not depend on that.
- Next: more training objects, better calibration, adjustable action settings, then a pre-registered test.
