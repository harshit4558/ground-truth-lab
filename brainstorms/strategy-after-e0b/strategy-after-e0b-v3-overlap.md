# Strategy: overlap check (v3, 2026-12-26)

**Trigger:** owner asked whether "in the end it is a world model" is what makes the project different. **Method:** eight web searches; abstracts read in full for five papers, full texts searched by keyword only (not read end to end). Not a systematic review and not a novelty claim.

| Work | Already does | Not found in what I read |
|---|---|---|
| PokeWorld ([2607.27017](https://arxiv.org/abs/2607.27017)) | World models on objects with hidden mass, drag, stiffness; first measures what the raw data can reveal, then what the model learned | One object, 2D, three properties; no "unknown" answer. States models with explicit episode-level latents as the natural next test |
| JaCA ([2612.16033](https://arxiv.org/abs/2612.16033)) | World model updates a Gaussian estimate of hidden physics from evidence; discusses which directions the evidence determines | One condition per environment, not per object |
| PhysiCalWorld ([2610.30125](https://arxiv.org/abs/2610.30125)) | World model adapts to hidden physics from a short interaction. Code release now listed (`physical-world/physical-world-release`) | See `01_…` §2.1 |
| AP-SysID ([2612.07122](https://arxiv.org/abs/2612.07122)) | Probes look-alike objects, estimates friction and planar CoM, real robot | Knowability map; world model |
| PhysGuide ([2612.13239](https://arxiv.org/abs/2612.13239)) | Lift, tilt etc. to estimate properties, then acts; four real tasks | Uncertainty or knowability |
| PileBelief ([2609.22858](https://arxiv.org/abs/2609.22858)) | World model with persistent physical memory | Rigid objects (it is about excavation) |
| Lee, I2I survey (under review; [reading list](https://github.com/yangminglee/Awesome-Physical-Property-Perception), updated 2026-12-19) | States the core idea: the action decides what is identifiable. 25 of 192 property-estimation abstracts report any uncertainty | Measured map |

**Reading:** "a world model", "hidden physics by interaction", "active probing" and "identifiability matters" are each taken. The combination that remains open as far as these searches show: a world model with separate, calibrated beliefs per object and per relation, able to answer "unknown", scored against a measured map of what the evidence can reveal.
**Consequence for Phase 1 (PROPOSED, not decided):** PokeWorld and JaCA become required baselines or comparisons next to PhysiCalWorld. Read both end to end before the world-model design is fixed.
