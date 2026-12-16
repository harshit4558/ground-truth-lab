# Ground Truth
## Technical Research Blueprint

**Status:** Research planning document  
**Purpose:** Translate the Ground Truth vision into testable technical questions and an implementable research programme.

---

## 1. Research objective

Investigate whether a model can predict the physical outcome of an action on an object, represent uncertainty in that prediction, and improve its predictions when it receives additional observations or interaction data.

The first prototype should be deliberately narrow. A tabletop object interaction task—such as predicting the movement of an object after a push—is a candidate because the inputs, actions, and outcomes can be defined and evaluated.

## 2. Research hypotheses

### H1 — Action-conditioned prediction
A model conditioned on the initial observation/state and an action can predict a future physical state better than a simple persistence or constant-velocity baseline.

### H2 — Multimodal evidence
Where reliable physical measurements are available, adding them to visual observations improves prediction compared with a vision-only input.

### H3 — Uncertainty
A model can produce calibrated or at least empirically useful uncertainty estimates, and higher uncertainty can identify cases where predictions are less reliable.

### H4 — Learning from additional experience
Adding observations from new interactions improves prediction on relevant held-out conditions.

### H5 — Active experiment selection
A strategy that selects experiments based on expected information gain can reduce uncertainty more efficiently than random or fixed experiment selection.

These are hypotheses to test, not assumed outcomes. H1 is the most suitable initial target. H2–H5 may be follow-on work depending on data availability.

## 3. First task candidates

| Task | Inputs | Prediction target | Main challenge |
|---|---|---|---|
| Push outcome prediction | Initial object state, visual/depth features, push action | Future position/orientation or trajectory | Need consistent action and outcome labels |
| Sliding dynamics | Initial velocity/pose, surface context, intervention | Displacement and stopping behaviour | Friction and mass may be unobserved |
| Contact-rich manipulation | Images, robot state, force/tactile signals, action | Contact response or next state | Synchronisation and heterogeneous sensors |
| Deformable object response | Images, action, object representation | Shape/state change | More complex representation and evaluation |

**Recommended starting point:** choose the simplest task for which a public dataset provides sufficient aligned observations, actions, and outcomes. Do not choose a dataset merely because its name is well known.

## 4. Candidate model formulation

A general action-conditioned prediction problem can be written as:

\[
\hat{s}_{t+1:t+H} = f_\theta(o_{\leq t}, s_t, a_{t:t+H-1}, c)
\]

Where:
- \(o_{\leq t}\): observations available up to time \(t\), such as images or depth.
- \(s_t\): available estimated or measured state.
- \(a\): action or intervention.
- \(c\): optional context, such as robot embodiment or environment.
- \(\hat{s}\): predicted future state or trajectory.
- \(H\): prediction horizon.
- \(f_\theta\): learned model.

The actual formulation must follow the chosen dataset. If action labels or physical state are absent, do not pretend they are available.

Possible targets:
- Object centre position.
- Object orientation.
- 2D/3D trajectory.
- Displacement after an action.
- Contact/no-contact or slip event.
- Force response, only where force measurements exist.

## 5. Representation choices to investigate

Do not commit to a complex architecture before establishing the data structure and baseline.

Potential representations:
- **State-vector model:** predict a low-dimensional state such as position, orientation, and velocity.
- **Image/video model:** predict future frames or visual features.
- **Object-centric model:** represent objects and their relations explicitly.
- **Dynamics model:** predict state transitions conditioned on actions.
- **Probabilistic model:** output a distribution or ensemble of possible outcomes.

A small MLP, temporal convolution, recurrent model, or lightweight Transformer may be sufficient for a first benchmark. Architecture selection should be justified by the task and dataset.

## 6. Uncertainty approaches

Possible approaches include:
- Ensembles: train multiple models and measure disagreement.
- Heteroscedastic regression: predict both a mean and input-dependent variance.
- Quantile prediction: predict outcome intervals.
- Monte Carlo dropout: approximate predictive variation, with limitations.
- Calibration evaluation: test whether stated confidence corresponds to observed error frequency.

Uncertainty is useful only if evaluated. A model that outputs a confidence score without calibration or reliability analysis has not demonstrated useful uncertainty.

## 7. Active experiment selection

A later system may choose an action that is expected to reduce uncertainty.

A conceptual objective:

\[
a^* = \arg\max_{a \in \mathcal{A}_{safe}}
\frac{\mathbb{E}[\Delta U \mid a]}{C(a)}
\]

Where:
- \(\Delta U\): expected reduction in uncertainty.
- \(C(a)\): cost of the experiment, potentially combining time, energy, and resource use.
- \(\mathcal{A}_{safe}\): actions allowed by safety constraints.

This is a conceptual objective, not a validated algorithm. A prototype could compare random action selection with a simple uncertainty-based heuristic in simulation before any physical deployment.

## 8. Evaluation design

Minimum evaluation requirements:
- Split by object, environment, session, or another meaningful grouping to prevent leakage.
- Keep a held-out test set untouched during model selection.
- Compare against simple baselines.
- Report metrics in physical units where possible.
- Report mean and variation across multiple seeds when feasible.
- Inspect failure cases, not just aggregate scores.

Candidate metrics:
- Position error (cm or m).
- Orientation error (degrees or radians).
- Trajectory ADE/FDE where trajectories are available.
- RMSE/MAE for continuous state targets.
- Negative log-likelihood or interval coverage for probabilistic predictions.
- Calibration error, where an appropriate method is used.
- Uncertainty reduction per experiment cost for active learning.

The metric must match the prediction target. Do not report every metric by default.

## 9. Baselines

At minimum, investigate:
1. Persistence: assume the state does not change.
2. Constant velocity or simple kinematic extrapolation, if state history supports it.
3. A simple linear or MLP model.
4. A visual-only model if multimodal inputs are being evaluated.
5. A model with physical measurements added, if those measurements exist.

A sophisticated model is not meaningful if it cannot beat a relevant simple baseline.

## 10. Data and sensor considerations

Inspect:
- Sampling rate and timestamp consistency.
- Camera calibration and coordinate frames.
- Action semantics and units.
- Missing or corrupted observations.
- Whether force, tactile, depth, and robot-state channels are actually present.
- Whether episodes include enough pre-action and post-action context.
- Whether object identity and train/test splits are documented.

Synchronisation errors can invalidate physical prediction experiments. Data quality work is part of the research, not merely preprocessing.

## 11. Safety boundary

Any physical robot experiment requires:
- A controlled test environment.
- Defined action and force/velocity limits.
- Emergency stop and operator supervision.
- Hardware-specific safety procedures.
- A deterministic safety controller separate from the learned model.
- No direct deployment of an unvalidated learned policy into an uncontrolled environment.

The initial public-data experiment should not require autonomous real-world robot experimentation.

## 12. Research decision gates

| Gate | Evidence | Decision |
|---|---|---|
| R0: Data suitability | Dataset has sufficient aligned inputs and labels | Proceed or select another task |
| R1: Baseline | Reproducible baseline and valid split | Establish benchmark |
| R2: Prediction | Model improves on relevant baseline | Continue model work |
| R3: Uncertainty | Uncertainty predicts error or supports reliable intervals | Add uncertainty claims carefully |
| R4: Learning | New interaction data improves held-out performance | Investigate update mechanism |
| R5: Active learning | Selected experiments outperform random/fixed strategies | Consider embodied prototype |

## 13. Required research outputs

- Dataset audit and provenance.
- Data schema and preprocessing code.
- Reproducible train/validation/test split.
- Baseline implementation.
- Model implementation and configuration.
- Evaluation script.
- Results with limitations.
- Model card if weights are released.
- Technical report or paper draft.

## 14. Open questions for research

Claude Code and the researcher should investigate rather than assume:
- Which current public datasets have the right action/outcome alignment for the selected task?
- Which dataset licences permit research use and public redistribution of derived artefacts?
- What is the strongest relevant baseline?
- Does the selected task meaningfully test the Ground Truth thesis?
- Can the experiment be run on available compute?
- Is a pretrained model useful, or is a small model more defensible?
- What would count as a genuinely informative negative result?
