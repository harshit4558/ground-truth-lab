# Phase 0 sensor-noise model

> **Scope (S4).** These results describe what is learnable **in principle** in the simulator under stated noise models, and validate the environment. They are **not** evidence that the Ground Truth model can learn these properties.

**Status:** fixed on 2026-12-16, before any identifiability (E0b) or ambiguity (E0c) run. Implementation: `src/gt/analysis/noise.py`; tests: `tests/analysis/test_noise.py`. Changing these values after E0b starts requires a logged deviation.

## Why a noise model is needed
MuJoCo is deterministic and its sensors are exact (F-13: measured weight 0.9645 N vs true 0.9645 N). Without injected noise, almost any property would look identifiable from tiny differences no real sensor could see. Every identifiability result is therefore stated **at a noise level**, and reported at all three.

## The model
| Channel | Rate | Optimistic | **Expected** | Pessimistic |
|---|---|---|---|---|
| Object position, per axis (Gaussian) | 10 Hz | 1 mm | **3 mm** | 10 mm |
| Object orientation, per rotation axis (Gaussian rotation vector) | 10 Hz | 1° | **3°** | 10° |
| Wrist force white noise, per axis | 100 Hz | 0.05 N | **0.2 N** | 1.0 N |
| Wrist force bias, per axis (constant within an episode) | – | 0.02 N | **0.1 N** | 0.5 N |
| Wrist force drift rate, per axis (constant within an episode) | – | 0.005 N/s | **0.02 N/s** | 0.1 N/s |
| Initial-condition jitter (all levels) | – | ±1 mm x/y, ±1° yaw | same | same |

Implementation details that matter for interpreting results:
- Noise is applied to **recorded observations only**. The rollout itself stays noise-free and exactly replayable, so one rollout can be observed at all three levels.
- Noise is i.i.d. between samples. **The sampling rate is therefore part of the model:** averaging 1 s of 100 Hz force samples reduces white noise 10×, but not bias or drift. Results must not be compared across different rates without this caveat.
- Orientation noise is a body-frame rotation. Its total angle has RMS √3·σ, e.g. ≈ 5.2° at the expected level.
- Jitter moves linked objects (attached or hinged) together, so constraints stay satisfied at t = 0. Jittered worlds still rest (test over 20 worlds).

## Justification and limits (honest status)
- **These are proposed design values, not measured sensor specifications.** I have not taken them from any particular sensor's datasheet, and no source is cited because none was used.
- The intent: *expected* ≈ what a decent camera- or marker-based tracker and a low-cost wrist force sensor might plausibly deliver on a tabletop. *Optimistic* ≈ a good motion-capture setup. *Pessimistic* ≈ rough monocular tracking.
- Whether "expected" is realistic must be checked against real data: the MIT Push dataset (Track R1) and the owner tabletop (Track R2). Until then, conclusions are stated per level, and the expected level carries no special claim to realism.
- Scale check: at the expected level the per-sample force noise is 0.2 N, about the weight of a 20 g object. A 0.1 kg object's weight (0.98 N) is resolved within a second of holding. A 50 g object's (0.49 N) is resolved too, but the bias (0.1 N) is about 20% of its weight, unless the experiment measures a difference, e.g. force before vs after lifting.

## Not modelled (assumptions recorded for the Phase 0 review)
- Occlusion, dropped frames, latency and time-stamp jitter.
- Correlated (non-white) noise, outliers, quantisation.
- Probe position noise: the probe is treated as perfectly known.
- Noise in the wrist torque channel, which is not used in the E0b summaries.
