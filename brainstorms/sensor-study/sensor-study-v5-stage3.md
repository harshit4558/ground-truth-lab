# Sensor study (E0s), stage 3: all actions, better tracking, touch, accelerometer (2026-12-26)

**Status:** exploratory (D-160). No criteria were pre-registered, no correction for many comparisons, not independently reviewed. Nothing here is a claim; stage 6 makes those.

> Scope (S4): these numbers describe what is learnable in principle in the simulator under stated sensor models. They are not evidence that a learned model or a real robot can do it.

**Run:** `all1`, seeds 530M, 3,000 objects per shape (2,400 fitted, 600 scored), 0 simulator errors. Interrupted once at chunk 254 of 360 (full disk and possibly low memory) and resumed with the same source stamp. Raw output: `reports/p0/_work/sensors/analysis_all1.json` (not in git).
**Score and bar:** as in stage 2 (lower 95% limit at least 0.75; "below the bar" does not mean "not identifiable"). Counted from values rounded to two decimals.

## 1. Properties that clear the bar
| Sensors and actions | Box (9) | Cylinder (10) | Sphere (8) | Below the bar |
|---|---|---|---|---|
| **All actions, typical sensors** | 9 | 10 | 7 | sphere ζ 0.56 [0.51] |
| New actions only, typical | 9 | 9 | 7 | ζ of cylinder and sphere |
| Original five actions, camera only | 0 | 0 | 0 | everything |
| Original five, + force | 3 | 3 | 3 | |
| Original five, every sensor | 4 (g is at the bar) | 4 | 5 | μ_T about 0 everywhere |
| + touch / + accelerometer / motion capture (each alone) | 9 | 10 | 7 | sphere ζ 0.69-0.72 |
| Every sensor | 9 (gate failed) | 10 | 8 | none |
| No wrist torque | 6 | 9 | 7 | box c_x, c_y, c_z; cylinder c_z |
| No torque, motion capture + accelerometer | 6 | 9 | 8 | the same |
| Poor camera | 9 | 9 | 7 | cylinder μ_r 0.78 [0.73], sphere ζ |
| Rough sensors | 5 | 7 | 6 (gate failed) | ζ and μ_T everywhere; balance point |

The sentinel gate failed in 4 of 57 analyses: box "every sensor" and "precise, every sensor", cylinder "rough + motion capture + accelerometer", sphere "rough". Their numbers are not usable as certificates.

## 2. Reading
- **What the robot does matters more than how many sensors it has.** The original five actions with every sensor clear 13 of 27; the new actions with typical sensors clear 25 of 27.
- **An accelerometer is the most useful addition,** and only for ζ (how dead a bounce is): +0.13 box, +0.17 cylinder, +0.15 sphere.
- **Wrist torque cannot be replaced** by the camera, motion capture or accelerometer for the balance point.
- **Touch adds little** beyond sphere and cylinder ζ, for these properties and this simple touch model.
- **Table friction** stays at 0.84-0.85 with typical sensors whatever is added, as stage 2 explained: the puck is the limit.
- **Candidate smallest set** (to test in stage 5): typical camera, wrist force and torque, accelerometer. It misses only sphere ζ, 0.72 [0.67].

## 3. Limits
As in stage 2. Suites share objects and noise draws; single split. The new actions' summaries mix camera, force and probe position, so those sensors were not separated for them.
