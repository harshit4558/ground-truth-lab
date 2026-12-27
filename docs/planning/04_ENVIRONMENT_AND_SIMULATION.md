# 04 — Environment & Simulation Design ("Ground Truth Lab")

> **Updated 2026-12-27 (D-164 to D-168):** the main goal is now to beat ContextWorld; see [`20_CONTEXTWORLD_PLAN.md`](20_CONTEXTWORLD_PLAN.md), which wins wherever the two disagree. The MuJoCo lab stays for Phase 0. The first world model trains on ContextWorld data; the harder friction test uses its PushT world (`20_…` §5).

**Revision 2 (2026-12-16).** Identifiability moved to `18_…`, spatial arrangements/support and counterfactual ground truth added, real-world validation restored (§7).
**Status:** PROP. Simulator **D-105: provisionally approved by owner (MuJoCo)**. Verified 2026-12-16: MuJoCo **4.1.0** on PyPI (meta-package `mujoco` → `mujoco-core`, Apache-2.0, wheels for macOS-arm64 and Linux x86-64/aarch64, cp312) and npm `@mujoco/mujoco` **4.1.0** (Apache-2.0, 12.5 MB unpacked). Python and browser can be pinned to the same version.

---

## 1. Requirements

| Requirement | Why |
|---|---|
| Rigid-body 3-D physics with contact, friction, restitution, mass distribution | Hidden properties must matter |
| Programmatic, procedural scene generation | Thousands of distinct worlds |
| Exact state save/restore and deterministic replay | Re-render any frame instead of storing video (`08_…`) |
| Fast headless rendering (RGB, depth, segmentation) at 64–128 px | Perception training |
| Force/torque sensing on the effector | Identifiability of mass etc. |
| Runs on macOS M1 (CPU) **and** Linux cloud GPUs | Local dev + free GPU training |
| Browser execution possible | Interactive demo without a paid server |
| Free, permissive licence | Publication |

## 2. Simulator options (researched 2026-12-16)

| Option | Facts found | Pros | Cons | Verdict |
|---|---|---|---|---|
| **MuJoCo** (Google DeepMind) | Apache-2.0 ✔ (PyPI/npm metadata, v4.1.0); official **JavaScript/WebAssembly bindings** maintained by DeepMind, published on npm as `@mujoco/mujoco` (README seen for v3.9.0) ✔; community browser projects combine MuJoCo WASM with ONNX Runtime and three.js (e.g. muwanx) ✔ | CPU-fast for small scenes; exact state control; offscreen rendering with segmentation; force sensors; MJX (JAX) for GPU batch sim if ever needed ○; **same physics in Python and browser** | Visual quality is basic (fine for a lab aesthetic); Windows WASM support marked experimental (Nov 2025 README) | **Recommended** |
| Genesis | Official docs list macOS Apple Silicon support incl. Metal GPU ✔ | Fast; GPU on Mac; nicer rendering | Younger project; browser path unclear; fewer research baselines use it | Alternative if MuJoCo rendering throughput is a bottleneck |
| ManiSkill3 (SAPIEN) | macOS: CPU sim + rendering only; GPU sim not supported on macOS ✔ | Rich manipulation tasks; GPU-parallel on Linux | Mac dev limited; heavier; Vulkan setup | Not chosen |
| PyBullet | ○ | Familiar | Less maintained; weaker contact model | Not chosen |
| Isaac Lab | ○ NVIDIA GPU required | Photoreal, scale | No Mac; heavy; not free-tier friendly | Not chosen |
| ThreeDWorld (used by Physion) | ○ Unity-based | Rich visuals | Heavy; hard to run headless on free tiers | Not chosen |
| Kubric | ○ Data-generation pipeline (PyBullet + Blender) | Beautiful datasets | Not interactive; slow rendering | Not chosen |

**Recommendation (D-105):** MuJoCo for physics and rendering in training and evaluation. The same MJCF scenes run in the browser demo through the official WASM bindings. Rendering for videos uses MuJoCo's renderer at high resolution with our overlays. Optional ray-traced "beauty renders" can be considered later (`11_…`) without changing physics.

## 3. Lab design

### 3.1 Scene
- Tabletop arena (~60 × 60 cm) with low walls on 3 sides (keeps objects in view), with a neutral, "lab-like" visual style.
- Fixed fixtures (configurable per world): a **ramp**, a **scale plate** (force sensor under a platform), a **ledge/drop zone**. These are instruments the agent can use. They're optional per world and used in specific protocols.
- Cameras: one fixed 3/4 overhead camera (primary, RGB-D 96×96 for training, PROP); one top-down camera (auxiliary). Higher-resolution cameras only for videos.

### 3.2 Objects
| Attribute | Range (PROP; train / OOD) |
|---|---|
| Shapes | box, cylinder, sphere, capsule, triangular prism, "L" and "T" composites (train); hexagonal prism, torus-like composite, wedge (held-out) |
| Size | 3–8 cm characteristic length |
| Count per scene | 1–4 (train); 5–6 (OOD count) |
| Appearance | colour + procedural texture class ("material look": wood, metal, rubber, plastic, stone, foam) |

### 3.3 Hidden properties θ_i (per object)
| Property | Train range | OOD | Revealed by (see §4) |
|---|---|---|---|
| Mass | 0.05–1.5 kg (log-uniform) | 1.5–3 kg | lift/weigh, constant-force push, collisions |
| Sliding friction μ | 0.1–0.8 | 0.8–1.1, 0.03–0.1 | strike-and-coast, push force |
| Restitution (bounciness) | MuJoCo `solref`/`solimp` contact settings mapped to effective restitution 0.05–0.7 (calibrated in Phase 0) | 0.7–0.85 | drop |
| CoM offset | 0–40% of half-extent | 40–60% | slow push (rotation), lift (tilt) |
| Compliance (softness) | contact stiffness range (calibrated) | — | press (force vs indentation) |

### 3.4 Hidden relations r_ij
| Relation | Implementation | Revealed by |
|---|---|---|
| Attached | weld/tendon equality constraint (invisible) | pushing one moves the other |
| Hinged / pinned | object pinned at a hidden pivot to the table | pushes cause rotation about the pivot, not translation |
| None | — | — |
Relations appear in a configurable fraction of worlds (e.g. 20%).

### 3.5 World rules ("material physics" of a world)
Each world samples a **rule**: a mapping from appearance class → property distribution (e.g. "metal-look ⇒ heavy"). Some worlds use **misleading rules** (appearance uncorrelated or inverted). This supports:
- learning priors from appearance (useful transfer);
- testing whether the model can **override a wrong prior with evidence** (H6, transfer to new rules);
- testing memory when identical-looking objects differ (identity ≠ appearance).

### 3.6 Experimenter effector
A **floating, actuated probe** (a mocap-driven body with a force/torque sensor and a "suction" attach mechanism), not a full robot arm.
- Why not a robot arm (e.g. Franka from MuJoCo Menagerie ○)? Arm kinematics, grasp planning and collisions add large engineering cost with no research value for this question. An arm is a possible **extension** for visual appeal (D-106 OPEN).
- Primitives: `push`, `strike`, `lift` (attach → raise → hold, which reads force = weight, and tilt reveals CoM), `drop` (from height h), `press` (vertical force ramp, measure indentation), `nudge-pair` (push A toward B to test attachment), `observe` (no-op, wait). Parameters in `06_…`.
- Safety envelope: maximum force, speed and height; a workspace box. Violations are rejected before execution. This mirrors the "safe experiment" requirement of the original vision (`context/02…` §11), in simulation only.

## 4. Identifiability and ambiguity
Moved to **`18_IDENTIFIABILITY_AND_AMBIGUITY.md`** (full property space, per-experiment identifiability, ambiguity catalogue A1–A10, measurement method). It is measured in Phase 0 (`19_…`).

## 5. Spatial arrangements, support and counterfactual ground truth
- **Arrangements:** world generation includes free placement, clusters, **stacks (2–3 high)**, objects leaning on walls/ramps, objects partially occluding others, and objects resting on the scale plate. Support/contact relations are logged as ground truth from MuJoCo contacts (`d.contact`) at every logged step.
- **Relational ground truth per step:** contact pairs, support graph (which object's weight is carried by which), attachment/pin constraints, visibility per camera.
- **Counterfactual ground truth:** any logged state can be restored and re-simulated under an intervention (remove object, change a property, cut/add a relation, apply a different action). This gives exact answers to "what would have happened if…", used for H11 (`01_…`) and the counterfactual demo view.
- **Procedural generation:** `WorldSpec` = seed → {fixtures, N objects, shapes, sizes, appearances, θ_i, relations, arrangement type, world rule, environment physics, lighting/camera jitter}. Each split (`08_…`) is defined by generator ranges plus seed ranges. Generation is deterministic.

## 6. Simulation fidelity checks
Specified as study E0a in `19_…`: thresholds for sliding deceleration, effective restitution, compliance, weight, stack stability, interpenetration, determinism, throughput.

## 7. Real-world validation (retained as a later research objective: D-128, H12)
Simulation stays the **primary training environment**. Transfer to reality remains an explicit objective, tested by a small, cheap, safe validation study after the simulation results are frozen (P8, `15_…`).

### 7.1 Track R1: offline real-data check (MIT Push)
- **Data:** MIT planar push dataset (arXiv 1604.04038): real pushes with object poses (Vicon) and pusher forces, 11 shapes × 4 surface materials. Downloadable as of 2026-12-16; **no dataset licence stated**, so it is for local research use only, with no redistribution and no release of weights fine-tuned on it unless the licence is clarified.
- **Test:** without real-data training (sim → real zero-shot), and with light fine-tuning, does the belief module infer the surface material (friction) from a few real pushes with force, and predict subsequent pushes better than the context-free baseline? Is uncertainty calibrated?
- **Scope:** planar pushing only; tests the push-dynamics and belief components, not the full 3-D system.

### 7.2 Track R2: small physical tabletop experiment (owner-run, human-in-the-loop)
- **Setup (EST cost £10–30):** 6–10 identical-looking boxes or containers with **hidden internal weights** (coins/washers taped at different positions, giving different mass and CoM). Optionally two pairs secretly joined with string/tape (attachment) and one stuck to the table (pinned). A printed ArUco/AprilTag marker on each object. A phone on a stand (top-down / 3/4 view). A ruler-guided pusher (pencil/ruler) and a kitchen scale for ground truth.
- **Ground truth:** mass by kitchen scale; CoM by balance test; relations by construction. All recorded **before** the experiment and sealed from the model.
- **Protocol:** the model proposes the next experiment from a reduced primitive set a human can execute reliably ("push box 3 at its left edge, 3 cm, slowly"; "lift box 2 by its handle and hold"). The owner performs it on camera. Poses come from the markers (this is **state-level transfer, L0-real**, labelled as such). The pixel perception track is a stretch goal. The model updates beliefs. Repeat for T steps.
- **Measures (H12):** ranking accuracy of hidden mass and CoM side vs ground truth; relation detection; calibration; whether EIG-chosen experiments beat a fixed checklist in pushes-to-confidence (small-n, reported with exact counts and no overstated significance).
- **Honest limits:** human-executed actions are noisy; small sample sizes; marker-based state is not pixel perception. Results are a **validation of transfer**, not a robot deployment.
- **Safety:** household objects, low forces; no robot.

### 7.3 Status
Both tracks are planned objectives (P8), **not optional extras that can silently disappear**. If either proves impossible (e.g. the MIT Push format is unusable), that is reported, and the other track still runs.
