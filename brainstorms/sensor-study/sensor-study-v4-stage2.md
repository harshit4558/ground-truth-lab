# Sensor study (E0s), stage 2: the honest baseline (2026-12-26)

**Status:** exploratory (D-160). No criteria were pre-registered and no correction is made for many comparisons, so nothing here is a claim; stage 6 makes those.

> Scope (S4): these numbers describe what is learnable in principle in the simulator under stated sensor models. They are not evidence that a learned model or a real robot can do it.

**Run:** `base1`, seeds 520M, 3,000 objects per shape, 0 simulator errors, 95.7 min. Raw output: `reports/p0/_work/sensors/analysis_base1.json` (not in git). Fitted on 2,400, scored on 600 per shape. The sentinel gate passed in all 30 analyses.
**Score:** share of the prior uncertainty removed (a lower bound); in brackets the lower 95% limit. Bar: 0.75 on that limit. "Below the bar" does not mean "not identifiable".

## 1. How many properties clear the bar
| Sensor set | Box (9) | Cylinder (10) | Sphere (8) | Below the bar |
|---|---|---|---|---|
| E0c-N's help (known) | 9 | 10 | 7 | sphere ζ |
| Precise | 9 | 10 | 7 | sphere ζ |
| Typical | 9 | 9 | 7 | cylinder ζ 0.77 [0.73], sphere ζ 0.50 [0.44]; box ζ only just passes, 0.78 [0.75] |
| Rough | 4 | 7 | 6 | ζ and μ_T everywhere; box c_x, c_y, c_z; cylinder c_z |
| Typical, no wrist torque | 6 | 8 | 7 | also box c_x, c_y 0.62-0.63 and c_z 0.26; cylinder c_z 0.51 |
| Typical, puck not used | 8 | 8 | 6 | also μ_T, about 0 everywhere |

ζ is the contact damping ratio (how "dead" a bounce is). E0c-N made no claim about it.

## 2. What each piece of free help was worth (paired score lost)
| Help removed | Main loss |
|---|---|
| Exact object size (1 mm error) | c_z: 0.06 box, 0.05 cylinder. Nothing else above 0.01 |
| Exact probe position (0.1 mm noise) | ζ: 0.14 box and cylinder, 0.06 sphere |
| No force scale error (1%) | at most 0.02 (c_z) |
| Exact puck (0.5% mass, 5% friction) | μ_T: 0.12-0.14 |

All suites, including "known", have the robot aim 2 mm off and with a wrong size, so the cost of bad aiming is not measured here.

## 3. Reading
- **E0c-N's result does not depend on the free help** when sensors are typical: all its properties stay above the bar.
- **Table friction is limited by the puck, not by sensors.** A 5% error in the puck's friction alone caps μ_T at about 0.82 (1 − 0.05² / prior variance, a linear estimate); the suites with an uncertain puck gave 0.83-0.87 (rough: 0.68-0.76). At 2% the cap would be about 0.97. Remedy: measure the puck's friction better.
- **Wrist torque is needed** for the box's balance point and for the cylinder's height of it.
- **ζ needs a precise probe position or another action.** Seeing a bounce with fast tracking is the obvious candidate for stage 3.
- **The rough (pre-2017) wrist sensor is not enough** for balance point, ζ or μ_T.

## 4. Limits
The error sizes for scale, probe position, object size, puck and aim are ESTIMATES. Suites share objects and noise draws. Single split. Sensor cross-talk, occlusion and grip slip are not modelled.
