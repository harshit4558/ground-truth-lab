# Making the unidentified properties identifiable (v1)

## Quick Context
- **Owner request (2026-12-25):** run a study on the properties shown unidentifiable or partial, and look for new ideas and inspirations to measure them after all.
- **Main conclusion:** most of the failures come from the *experiments*, not from the estimators. E0b used five fixed actions; several properties have no effect, or only a combined effect, on what those actions show.

## Session Log
| Version | Date | Energy | Mode | Methods | Summary |
|---|---|---|---|---|---|
| v1 | 2026-12-25 | Deep | Connected | First Principles, Forced Analogies (metrology, rheology), literature search, noise-free simulator checks | Diagnosis per property, 6 probe designs, exploratory pilot |

## 1. Diagnosis: why each property failed
Sources: `builder.pair_params`, `e0b.py`, E0b v2 results (best guess at expected noise, any action or pair, gravity unknown unless noted).

| Property | Best so far | Why it failed | Kind |
|---|---|---|---|
| μ_T, **table** friction scale | 0.07 | Table contact uses only the product μ_s·μ_T. Two worlds with the same product give identical records (tested) | **Structural**: impossible from one unknown object |
| g, gravity scale | 0.35 | Lifting measures m·g; no action measured mass without gravity | Confounded |
| μ_r, cylinder | 0.01 | An upright cylinder never rolls | **No effect** in the actions used |
| μ_r, sphere | 0.46 | Actions too fast or watched too briefly; few trajectory features | Weak signal |
| ζ, contact damping | 0.51 | Slow pressing shows stiffness; damping needs motion | Weak signal, tied to τ |
| c_x, c_y, CoM | 0.62–0.70 | Seen only as a small tilt against 3° pose noise | Noise-limited |
| c_z, CoM height | 0.14 | A level hold carries no information on height | **No effect** in the actions used |
| μ_s, sphere | 0.76 (0.72 with g unknown) | A pushed sphere rolls rather than slides | Weak signal |

*Naming note:* μ_T is not torsional friction. Torsional friction is a fixed constant in the generator and is not estimated.

## 2. Ideas
| # | Idea | Inspiration | Targets | Maturity |
|---|---|---|---|---|
| 1 | **Reference object:** the same drag and weighing on a puck of known mass and friction | Calibration weights | μ_T, g, then μ_s | Refined → pilot |
| 2 | **Drag while gripped:** friction force ÷ (press force + weight), at two loads | Tribometer; press-and-pull [1] | μ_s·μ_T, for spheres too | Refined → pilot |
| 3 | **Shake while held:** force ÷ acceleration is mass, without gravity | Robot payload identification [2] | g, m | Refined → pilot |
| 4 | **Tare before and after** each weighing, to cancel sensor bias and drift | Substitution weighing [3] | m, g, CoM | Refined → pilot |
| 5 | **Tilted hold with wrist torque:** torque ÷ weight is a lever arm | Tipping methods for CoM height [4] | c_x, c_y, c_z | Refined → pilot |
| 6 | **Tap and watch it coast,** at two speeds; lay cylinders on their side first | Rolling-resistance and pendulum tests [5] | μ_r, c_ecc | Refined → pilot |
| 7 | **Vibrate while pressing,** at three frequencies: force size and phase | Dynamic mechanical analysis | ζ, τ | Refined → pilot |
| 8 | Choose the next action by expected information gain | ASID [6] | all | Developing (after Phase 0's fixed-action map) |
| 9 | Pool many objects on one table: g and μ_T are shared | Hierarchical models | g, μ_T | Raw |
| 10 | Repeated drops from different heights to time free fall | Free-fall gravimetry | g without a reference | Raw (10 Hz vision and unknown delay hurt) |
| 11 | Report the identifiable *combination* when a split is impossible | Structural identifiability [7] | μ_s·μ_T | Developing (option B certifies "joint") |

**Pushback on idea 1.** A reference object is extra knowledge, not a better reading of the same data. "Identifiable with a calibrated puck" and "identifiable from the object alone" must stay separate claims.

## 3. What others have done
- [1] [Press-and-pull tipping (2609.33138)](https://arxiv.org/pdf/2609.33138): sliding observes only friction × mass; a second action recovers mass and CoM height without friction. Closest to idea 2.
- [2] [Payload identification for a force/torque sensor](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8777628/) and [joint bias and payload estimation (2612.35689)](https://arxiv.org/html/2612.35689): in a single pose, gravity on the payload looks the same as sensor bias.
- [3] [NIST SOP 4, double substitution](https://www.nist.gov/document/sop-4-double-substitution-20190506pdf): evenly spaced repeat weighings reduce drift.
- [4] [Before the Tipping Point (2609.12894)](https://arxiv.org/pdf/2609.12894): one sub-critical push for mass and CoM height.
- [5] [Spheres on a parabolic support (1411.0694)](https://arxiv.org/pdf/1411.0694): rolling friction from the decay of oscillation.
- [6] [ASID (2404.12308)](https://arxiv.org/pdf/2404.12308): exploration that maximises Fisher information.
- [7] [Structural and practical identifiability (2102.05100)](https://arxiv.org/pdf/2102.05100v1).
- **Reading level:** search summaries only; none was read in full. Check each before citing it in a paper.
- **Possible gap:** the searches found no work using a known reference object to split table from object friction. This is not evidence that none exists.

## 4. Skills searched
Community skills exist for simulation-based inference (BayesFlow) and Bayesian modelling (PyMC). **None installed:** they need heavy packages that Phase 0 excludes, they come from unreviewed sources, and none covers experiment design for system identification.
