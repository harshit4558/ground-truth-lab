# Ground Truth
## Master Vision & Research Context

**Document type:** Foundational research and product context  
**Status:** Working vision; not a claim of achieved capability  
**Owner:** Harshit Sharma  
**Version:** 1.0  
**Purpose:** Give research and engineering collaborators a coherent explanation of the Ground Truth idea.

---

## 1. Executive vision

Ground Truth is an ambitious research and product direction focused on **physical intelligence for robots**.

The long-term ambition is to build an embodied physical-intelligence layer that helps robots discover how unfamiliar objects and environments behave through observation and deliberate physical interaction. A robot should not have to rely entirely on what it was told, shown, or exposed to during pretraining. It should be able to recognise what it does not know, perform safe and informative experiments, measure what happens, update its internal predictive model, and use the resulting knowledge to make better decisions.

The central idea is:

> A robot should be able to build and update a useful predictive model of the physical world through observation and interaction.

This is a research thesis, not an established result. The first goal is to test small, measurable parts of it.

## 2. The problem

Robots increasingly benefit from strong perception, language understanding, instruction following, and learned action policies. However, real environments contain physical variation that is difficult to infer from appearance alone.

Examples include:
- An unfamiliar object whose mass distribution is unknown.
- A surface with unexpected friction.
- An object that deforms, slips, tips, or behaves differently under contact.
- A payload whose centre of mass differs from what the robot expects.
- A new environment where the same action produces a different physical outcome.

A robot may recognise an object while still being uncertain about how that particular object will respond to a push, lift, press, drag, or other interaction.

The proposed gap is not simply a lack of more demonstrations. It is the ability to maintain and update a physical belief, identify uncertainty, deliberately test that belief, and use measured evidence to improve future predictions.

## 3. Core learning loop

The proposed loop is:

1. **Observe** — collect visual, depth, robot-state, and available physical sensor observations.
2. **Estimate** — infer relevant physical state and represent uncertainty.
3. **Predict** — predict the outcome of one or more candidate actions.
4. **Select** — choose a safe, useful experiment when more information is needed.
5. **Interact** — execute a controlled physical action.
6. **Measure** — record the actual physical response.
7. **Update** — compare prediction with outcome and update the model or belief.
8. **Reuse** — use the updated knowledge in later predictions and decisions.

The objective is not maximum experimentation. It is useful information per unit of risk, time, energy, and resource cost.

## 4. What Ground Truth is — and is not

### Intended direction
- A physical learning layer that can complement existing robot policies.
- A system that represents physical state, action-conditioned predictions, and uncertainty.
- A structured physical-experience data engine.
- Active experiment selection under safety and cost constraints.
- A longer-term model that may transfer across objects, environments, and robot embodiments.

### Not an initial requirement
- Building a complete humanoid robot.
- Replacing every perception, language, planning, or motor-control system.
- Training a frontier-scale foundation model from scratch.
- Claiming general physical understanding before it is demonstrated.
- Rebuilding a complete robot policy when a focused physical model can test the thesis.

The initial model should be a component that can work with existing perception systems, robot policies, simulators, or recorded datasets.

## 5. Proposed system layers

| Layer | Intended responsibility | Initial direction |
|---|---|---|
| Vision and perception | Scene, object, geometry, pose, spatial state | Reuse established RGB/RGB-D perception tools |
| General AI | Language, task context, knowledge, tool use | Use an existing pretrained model where useful |
| Physical world model | Physical state, dynamics, action-conditioned prediction, uncertainty | Research a focused temporal or dynamics model |
| Memory | Retain experiences and object/environment-specific information | Structured episode store; embeddings only where useful |
| Active learning | Select informative experiments | Information gain or uncertainty reduction subject to cost/risk |
| Robot policy | Turn task intent into body-specific actions | Existing or partner policy initially |
| Controller and safety | Execute motion within hard constraints | Robot-native deterministic controls and safety systems |

These are conceptual boundaries. A first prototype may combine or omit layers.

## 6. What counts as a physical experience?

A physical experience should connect what was observed, what action was taken, what happened, and what the system believed before and after.

A candidate episode record:

| Field | Example |
|---|---|
| Observation | RGB/depth frames, object pose, scene geometry |
| Initial state | Estimated object position, orientation, velocity |
| Action | Push at a particular contact point and speed |
| Robot state | Joint state, end-effector pose, controller state |
| Physical response | Force, displacement, acceleration, slip, contact |
| Outcome | Final pose, trajectory, stability, deformation |
| Prediction | Predicted outcome before acting |
| Uncertainty | Confidence or predictive distribution |
| Prediction error | Difference between predicted and observed outcome |
| Updated belief | Revised estimate after the interaction |
| Experiment rationale | Why this action was selected |
| Safety metadata | Constraints, limits, stop conditions, operator approval |

Not every dataset will contain every field. Missing data must be recorded as missing, not invented.

## 7. Data strategy

The intended data strategy combines:

1. **Public datasets** for research baselines and initial model development.
2. **Simulation** for controlled experiments, counterfactuals, and scalable data generation.
3. **Instrumented physical experiments** for grounded measurements and deliberate interventions.
4. **Deployed robot experience** as a possible longer-term source of diverse real-world episodes.

The long-term proprietary asset is not merely a large collection of videos. It is a structured corpus linking observation, action, physical response, prediction, uncertainty, and belief update.

Public data can help establish whether the research direction is promising. It does not automatically provide the complete experience structure envisioned here.

## 8. Working differentiation hypothesis

Ground Truth should not claim that physical intelligence, multimodal robot learning, world models, tactile sensing, or human-video training are inherently novel.

The working differentiation hypothesis is the combination of:
- Explicit representation of uncertainty about physical state.
- Deliberate physical information acquisition as a first-class capability.
- Selection of experiments according to expected information value and cost/risk.
- Recording the experiment-selection rationale and belief update alongside the physical response.
- Reusable physical representations that may augment different robot policies.

This hypothesis must be tested against current research and strong baselines. It may need to change.

## 9. Research questions

1. Does physical interaction improve prediction of unseen physical outcomes compared with vision-only approaches?
2. Can a model express useful uncertainty about hidden or partially observed physical state?
3. Can selected experiments reduce uncertainty more efficiently than random or fixed probing?
4. Does the learned representation transfer to unseen objects, materials, or environments?
5. Can physical knowledge transfer across robot embodiments?
6. Does improved physical prediction improve a downstream robot task?

A small first project should answer one question, not all six.

## 10. Principles

- **Evidence over claims:** distinguish demonstrated results, hypotheses, plans, and aspirations.
- **Narrow before general:** prove a measurable capability on a controlled task before expanding.
- **Baselines matter:** compare against simple and relevant alternatives.
- **Reproducibility:** preserve dataset versions, splits, configurations, seeds, and evaluation scripts.
- **Safety:** physical experimentation requires constraints and staged validation.
- **Licensing:** verify dataset, code, and model licences before use or redistribution.
- **Modularity:** complement existing robot systems rather than rebuilding the entire stack prematurely.
- **Honest publication:** report negative results, limitations, and failure cases.

## 11. Current maturity

The business model and investor pitch are working strategic documents. They describe a proposed company, product direction, research programme, illustrative commercial model, and future financing assumptions.

They do **not** establish that:
- A physical-experience device has been built.
- A proprietary physical dataset exists.
- A physical world model has been trained.
- Active experiment selection has been demonstrated.
- Cross-embodiment generalisation has been achieved.
- Any performance target has been met.

The first public research project should create the first independently inspectable technical evidence.

## 12. Immediate objective

Identify and execute one small, defensible research experiment using public data or simulation. Publish:
- Code and reproducible instructions.
- Dataset provenance and licence notes.
- A clearly scoped model or baseline.
- Evaluation results.
- A technical report and model card, if model weights are released.

The first publication should be a credible first step toward the Ground Truth thesis, not a claim to have solved it.
