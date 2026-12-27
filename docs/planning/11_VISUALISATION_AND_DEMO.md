# 11 — Visualisation & Interactive Demo

> **Updated 2026-12-27 (D-164 to D-168):** the main goal is now to beat ContextWorld; see [`20_CONTEXTWORLD_PLAN.md`](20_CONTEXTWORLD_PLAN.md), which wins wherever the two disagree. First demo: two identical-looking objects with different hidden physics and the predictions for each. The honesty rules in §1 apply. The browser lab is postponed.

**Status:** PROP. The hosting route is **D-112 (needs approval)**. The visual experience is a primary deliverable. It is designed alongside the research, not bolted on at the end.

---

## 1. Honesty rules (non-negotiable)
1. Every visual element is drawn from **recorded agent outputs** (predictions, beliefs, scores) or **logged ground truth**, clearly distinguished. Nothing is hand-animated.
2. Ghost/predicted objects are rendered at the model's predicted states. They are never interpolated to look better.
3. Each video carries a caption strip: model checkpoint, commit, seed, split, and whether the clip is *selected* or *random*.
4. Every curated highlight reel has a **random-sample reel** and a **failure reel** next to it.
5. Probe-decoded property values are labelled "decoded estimate", and the true values are shown only in "reveal truth" mode.

## 2. Visual language: "an AI's laboratory notebook"
- **Scene panel (centre):** the MuJoCo lab at high resolution. The real objects are solid. **Predicted futures** are translucent ghosts, colour-coded per property hypothesis. The chosen experiment is shown as an annotated effector path.
- **Scene-graph overlay (in 3-D view, rev. 2):** edges drawn between objects for perceived contact/support (solid) and *believed* hidden relations (dashed, thickness = probability, e.g. "attached? 0.8"). Competing explanations are shown as a short list ("didn't move: heavy 40% · pinned 35% · attached 25%"). A counterfactual mode lets the user remove/alter an object and compares the model's prediction with the simulator's answer side by side.
- **Belief panel (right):** per-object cards (**one view of the internal model, not the whole of it**) (thumbnail + identity) with belief bars and error bars for each decoded property, which shrink as evidence arrives. A small "memory" badge appears when the belief came from a past encounter.
- **Experiment panel (left):** the top-k candidate experiments with their EIG/cost scores (like a scientist's shortlist), plus the chosen one and why ("expected to reveal mass of blue cylinder").
- **Timeline (bottom):** surprise (prediction error) over time; spikes mark "I was wrong" moments, followed by belief updates.
- **"Reveal truth" toggle:** overlays the hidden ground truth so viewers can judge the model.
- Style: dark neutral background, clean sans-serif, consistent colour semantics (blue = observed, amber = predicted, green = learned/confident, red = surprise). No generic dashboard chrome.

## 3. Deliverables

| Deliverable | Content | Tooling | Where |
|---|---|---|---|
| **V1 Research video reel** | 6–10 clips, 15–40 s each: learning by experiment; multiple futures collapsing; memory re-encounter; change detection; transfer to an unfamiliar rule; a task solved after experimenting; failure cases | MuJoCo offscreen render (720p–1080p) + our compositor (Pillow/OpenCV/matplotlib) → MP4 + GIF | README, HF model card, report |
| **V2 Interactive recordings** | Full episodes with every signal, scrubbable in 3-D | **Rerun** (SDK dual MIT/Apache-2.0 ✔; web viewer MIT ✔; viewer and SDK versions must match ✔) | GitHub Pages / HF Space embedding `.rrd` files |
| **V3 Live interactive demo** | User places objects, sets hidden properties (or picks a mystery object), clicks to push/lift/drop, or presses "Let the AI experiment". Model predictions and beliefs update live | Browser: **MuJoCo WASM** (official `@mujoco/mujoco` ✔) + **ONNX Runtime Web** running our exported model + three.js rendering | HF **Static** Space (free) and/or GitHub Pages |
| **V4 Figures** | Paper-quality plots | matplotlib | report |

## 4. Hosting options for the interactive demo (facts checked 2026-12-16)

| Option | Facts | Pros | Cons |
|---|---|---|---|
| **A. Static Space / GitHub Pages, everything in the browser** | HF docs: Static Spaces free for everyone ✔. MuJoCo official WASM bindings exist ✔. Community projects already pair MuJoCo WASM + ONNX Runtime + three.js ✔ | £0; real-time; no server; scales | Engineering effort (JS/TS); model must be exported to ONNX and run fast in the browser (EST ≤ 50 ms per prediction for a ~5–10 M-parameter model at small batch; must be measured); WASM support caveats (Windows experimental as of Nov 2025 README ✔) |
| B. Gradio Space on CPU (server-side Python) | HF docs list CPU Basic as free (2 vCPU, 16 GB) ✔, **but** docs also state Gradio/Docker Spaces need a paid plan to create for personal accounts, and 2026 forum reports say free accounts are blocked (conflicting) ◐ | All-Python; easy | May require HF PRO (paid); not real-time; cold starts |
| C. Gradio on ZeroGPU | Free accounts in good standing: up to 2 ZeroGPU Spaces, a few minutes of daily GPU quota (docs conflict between versions) ◐ | GPU for heavy inference | Tiny quota; our model doesn't need a GPU for inference |
| D. Recordings only (Rerun viewer, videos) | Static hosting ✔ | Zero risk | Not interactive with the model |

**Recommendation (D-112):** **A as the flagship**, with **D as a guaranteed fallback** built first (Phase 7a). B only if the owner opts for HF PRO. Server-side physics + model in Python remains the source of truth for all research numbers. The browser demo reuses the same MJCF scenes and an exported model, and a CI test checks browser/Python prediction parity on fixed inputs.

## 5. Demo scope and feasibility checks
| Feature | Feasible in browser? | Notes |
|---|---|---|
| Live physics of the lab | Yes (MuJoCo WASM) | Same MJCF |
| Perception from pixels in browser | Possibly (L1 encoder at 96 px is small) | Fallback: browser uses simulator state (L0) and is labelled "oracle perception mode" |
| World-model predictions + belief updates | Yes (ONNX Runtime Web) | Belief aggregation is closed-form JS |
| Experiment selection (EIG over N candidates) | Yes with N=32, S=8 | Latency to measure |
| Memory across sessions | Yes (browser localStorage) | — |
| Ghost futures | Yes (three.js instanced meshes at predicted poses) | — |

**Feasibility gate (Phase 7):** a spike prototype (1–2 days) that loads one MJCF in the browser, runs one ONNX forward pass and renders a ghost. If the gate fails, ship option D plus a Python desktop/Colab interactive notebook, and say so.

## 6. Production pipeline for videos
`scripts/record_episode.py` (runs the agent, logs everything to `.rrd` + JSON) → `scripts/render_reel.py` (re-renders from logged states at high resolution, composites panels, writes MP4/GIF with caption strip) → `reports/videos/manifest.json` (which clips are curated vs random, with commit/seed). GIFs are kept ≤ 10 MB for README embedding.

## 7. What the visuals must show, mapped to capabilities
| Capability | Clip |
|---|---|
| Observe/perceive | slot masks + identity tags over the camera view |
| Internal representation | belief cards; scene-graph overlay (relations, competing explanations); probe-decoded estimates vs revealed truth; counterfactual comparisons |
| Learn through interaction | identification curve animating alongside the scene |
| Multiple futures | hypothesis ghosts fanning out, then collapsing |
| Experimentation | candidate shortlist → chosen experiment → outcome |
| Uncertainty | error bars shrinking; surprise spikes |
| Memory | "seen before" badge, fewer experiments needed |
| Transfer | misleading-rule world: prior wrong → surprise → correction |
| Improve when wrong | continual run: error before/after consolidation |
