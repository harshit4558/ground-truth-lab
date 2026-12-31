# Ground Truth Lab

**An experimental world model that builds its own understanding of a physical environment by running experiments in it.**

<p align="center">
  <img src="docs/assets/lab_overview.png" alt="A generated Ground Truth Lab world: a tabletop with a ramp, ledge, scale plate, four objects (one stacked on another) and the red-tipped experimenter probe" width="760">
  <br><em>A procedurally generated lab world (MuJoCo render). Every object has hidden physical properties; some objects are secretly attached or pinned. Nothing here is produced by a learned model yet.</em>
</p>

> **Status: preparing for the main goal, beating [ContextWorld](https://arxiv.org/abs/2612.01530).**
> No world model has been trained yet. Everything below is labelled as *built*, *measured* or *planned*. See [Current status](#current-status).

## Main goal
ContextWorld shows a model a short history, then asks what happens next when two worlds look identical but have different hidden physics. We aim for a small model that beats the best known result on its nine tasks, or matches it where the score is already 100 %. We will also test it on a harder friction task of our own.

The targets, method and rules are in the [ContextWorld plan](docs/planning/20_CONTEXTWORLD_PLAN.md). The wider idea below is the longer-term vision.

---

## The idea

Most world models learn by **watching**. Ground Truth asks what happens when a small model can **act like a scientist**:

1. **Observe** a scene of unfamiliar objects.
2. **Form beliefs, with uncertainty,** about what it can't see: how heavy each object is, how slippery, where its centre of mass is, whether two objects are secretly attached, and how they affect one another.
3. **Choose the experiment** (push, strike, lift, drop, press…) that it expects to teach it the most.
4. **Update** its beliefs from the result, **remember** them for next time, and use them to **predict, plan and transfer**.

The internal model is a **belief over a scene graph**: environment-level physics, objects with hidden properties, and relations between objects, each with explicit uncertainty. A simulator with full ground truth lets every belief be checked against reality.

### Research questions (hypotheses, not claims)
| | Question |
|---|---|
| **K1** | Do structured object- and relation-level beliefs beat scene-level "physics descriptors" in multi-object scenes? |
| **K2** | Does choosing experiments by expected information gain about those beliefs beat curiosity, disagreement and coverage heuristics? |
| **K3** | Can evaluation score models only on what is actually *knowable*, using a measured identifiability and ambiguity map? |
| **K4** | Can a model remember physical properties across encounters, and tell a changed object from an identical-looking different one? |
| **K5** | An open benchmark with ground-truth hidden properties, relations and counterfactuals. |
| **K6** | A small real-world validation (hidden weights in identical boxes, phone camera, kitchen-scale ground truth). |

The full literature comparison and what is and isn't claimed as new is in [`docs/planning/01_RESEARCH_PROBLEM_AND_NOVELTY.md`](docs/planning/01_RESEARCH_PROBLEM_AND_NOVELTY.md). The nearest work includes PhysiCalWorld (scene-level in-context physics), CEE-US (curious exploration with GNN ensembles), FOCUS (object-centric exploration) and NRI (relational inference).

---

## Current status

### Built (Phase 0, in progress)
- **Simulation lab** on [MuJoCo](https://mujoco.org) 4.1.0: tabletop, walls, ramp, ledge and scale plate.
- **Hidden physics per object:** mass, centre-of-mass offset (exact inertia), sliding and rolling friction, contact softness. Environment-level table friction and gravity scale.
- **Hidden relations:** attached, pinned-to-table and hinged, pre-declared so they can be switched for counterfactuals.
- **Experimenter probe** with a wrist force sensor and a safety envelope. Primitives: `push`, `strike`, `lift`, `drop`, `press`, `nudge_pair`, `observe`.
- **Procedural world generator:** stacks, hidden relations, and "appearance predicts properties" world rules, including deliberately misleading ones.
- **Layered episode logs** with **bitwise-exact replay** from any interaction checkpoint (same machine and build).
- **Test suite:** 25 tests, including tests that pin MuJoCo behaviours verified during development.

### Measured so far
Full list with evidence: [`reports/p0/findings_log.md`](reports/p0/findings_log.md).
- MuJoCo combines two surfaces' friction by taking the maximum. The lab therefore declares every contact explicitly with a documented rule.
- **Trustworthy resting contact limits bounciness to about 0–0.18** (planned: 0.05–0.7). Lower contact damping makes resting objects creep by themselves. A [pre-registered, time-boxed comparison](reports/p0/d133_investigation.md) of 7 simulator configurations found no alternative that widens it without losing stability or speed, so this is accepted as a documented limitation (D-133).
- Sliding friction is within 4% of μg under the provisional settings. Physics runs at about 40–57k steps/s; 96 px rendering at about 243 fps.

### Next
The nine ContextWorld tasks are checked for shortcuts, the harder friction test is built, and our model and its training code are written and tested ([report](reports/cw/cw0_report.md), [rules for the first training](reports/cw/prereg_cw1_cw2.md)). Next is the first training run on friction. Alongside this, finish the Phase 0 study of which touches reveal which hidden properties.
Spec: [`docs/planning/19_PHASE_0_SPECIFICATION.md`](docs/planning/19_PHASE_0_SPECIFICATION.md) §10.

### Planned (not started)
First training (friction) → test which of our parts help → train on all nine tasks → final test → demo, model release and paper.
Roadmap: [`docs/planning/15_EXECUTION_ROADMAP.md`](docs/planning/15_EXECUTION_ROADMAP.md).

---

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/harshit4558/ground-truth-lab.git
cd ground-truth-lab
uv sync
uv run pytest
```

Run a few experiments and replay them exactly:

```python
import math
import numpy as np
from gt.lab.generator import sample_world
from gt.lab.runner import Runner, replay_continue

world = sample_world(seed=0)            # hidden properties live in `world` (ground truth)
runner = Runner(world)
runner.act("push", obj="obj3", direction_rad=math.pi / 2, distance_m=0.03)
lift = runner.act("lift", obj="obj3", height_m=0.05, hold_s=1.0)
fz = np.array(lift.force)[:, 2]
print("measured weight (N):", -np.median(fz[fz < -0.3]))      # wrist sensor while holding
print("true weight (N):    ", world.object("obj3").mass_kg * 9.81 * world.env.gravity_scale)
log = runner.finish()

replayed = replay_continue(log)          # exact re-simulation from the logged checkpoint
assert np.array_equal(replayed.checkpoint().state, log.final_checkpoint.state)
```

---

## Principles
- **Honest labelling.** Facts, measurements, estimates and hypotheses are labelled as such. Phase 0 results describe what is learnable *in principle* in the simulator. They are **not** evidence that a model can learn it.
- **Ground truth is isolated.** Hidden properties are only readable by evaluation code, never by the agent.
- **Failures are reported.** Negative results, measurement corrections and deviations from the plan are logged, not removed.
- **No visual over-claiming.** Demos will show what the model actually does, including failures.

## Repository layout
```text
src/gt/lab/        simulation lab: spec, MJCF builder, simulator wrapper, primitives, runner/replay, generator
src/gt/analysis/   Phase 0 analysis (identifiability, ambiguity): in progress
tests/             test suite
scripts/           study scripts (e.g. contact stability sweep)
reports/p0/        Phase 0 findings and reports
reports/cw/        ContextWorld reports and pre-registrations
docs/planning/     full research and engineering plan (21 documents) and decision log
docs/archive/      superseded plans
context/           original project vision documents
```

## Documentation
- [ContextWorld plan](docs/planning/20_CONTEXTWORLD_PLAN.md): the main goal, targets, stages and rules
- [Master plan](docs/planning/00_MASTER_PLAN.md): vision, architecture, milestones, consistency review
- [Identifiability & ambiguity](docs/planning/18_IDENTIFIABILITY_AND_AMBIGUITY.md): which experiments can reveal which properties, and when different physics looks the same
- [Decision log](docs/planning/17_DECISION_LOG.md): every design decision, its options and its status

## Licence
**Not yet chosen** (open decision D-116). Until a licence file is added, default copyright applies.

## Author
Harshit Sharma. A research project developed with AI assistance (Claude), with design decisions made and reviewed by the author.
