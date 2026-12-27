# 08 — Data Collection & Dataset Strategy

> **Updated 2026-12-27 (D-164 to D-168):** the main goal is now to beat ContextWorld; see [`20_CONTEXTWORLD_PLAN.md`](20_CONTEXTWORLD_PLAN.md), which wins wherever the two disagree. The first model trains on released ContextWorld and original-environment data (`20_…` §7), kept on the GPU machine. Large lab data generation is postponed.

**Revision 2 (2026-12-16):** storage recomputed from first principles; real-world validation data added.

**Status:** FACT where stated; otherwise PROP/EST. No large downloads occur during planning (owner instruction).

---

## 1. Principle: all core data is self-generated in the Lab
- **Why:** we need ground-truth hidden properties, closed-loop interaction (the agent chooses experiments) and unlimited variation. No public dataset provides all three (archived dataset review: DROID/Open X-Embodiment lack object-state labels; Physion++/ComPhy are passive videos; Omnipush data is currently unavailable; MIT Push is planar pushing only).
- External datasets are used **only** for optional benchmarking/validation (§7).

## 2. Store states, not pixels (D-109)
MuJoCo can restore any logged simulator state and render it from any camera. So we log **simulator state** (plus actions, sensors and ground truth) and **re-render images on demand**.

**Storage arithmetic (revision 2, from first principles; EST until measured in Phase 0 E0e):**
- State per logged step for a 4-object scene: each free object has qpos 7 + qvel 6 = 13 floats; effector ~13; total ~65 float32 ≈ **260 bytes/step**.
- An episode of 15 interactions × ~2 s = 30 s simulated.
  - 10 Hz → 300 steps → ~78 KB
  - **20 Hz → 600 steps → ~156 KB** (default)
  - 50 Hz → 1,500 steps → ~390 KB
- Plus contact-window full-rate sensor traces (force/torque, ~1–2 s per interaction at 500 Hz, float16, summarised) ≈ 20–40 KB, plus actions/metadata ≈ 5 KB. Typical compression of float trajectories (zstd) gives ~1.5–2×.
- **Per episode at the 20 Hz default: ~100–200 KB on disk** for training states and sensors.
- **Rev. 3:** exact replay and counterfactuals need extra log layers (world spec, full-state checkpoints at each interaction, physics-rate controls; `19_…` §2.1). That gives **~220–300 KB per episode uncompressed, ~130–180 KB compressed**.

| Approach | 50k episodes (EST) | Pros | Cons |
|---|---|---|---|
| Store rendered 96×96 RGB-D video at 10 Hz | ~50k × 300 frames × 36 KB ≈ **540 GB raw** (~100–200 GB compressed) | Simple loading | Infeasible locally; costly to host |
| **Store states at 20 Hz (+ replay layers), re-render on demand** | **~7–15 GB raw, ~4–8 GB compressed** | Small; any camera/resolution later; exact | Rendering cost in the data loader (to be measured) |
| States at 10 Hz | ~3–5 GB | Smaller | Coarser frames for perception/dynamics (frames *between* logged steps cannot be re-rendered exactly) |
| Hybrid: cache a rendered subset for perception (cloud only) | +5–20 GB on the cloud machine | Faster perception epochs | Cloud disk only |

**Revision-1 correction:** the earlier figure "~2–10 GB at 40–200 KB/episode" was roughly right, but it wasn't derived. The derivation above gives **~7–15 GB raw (~4–8 GB compressed) for 50k episodes at 20 Hz including replay layers**. Data volume can scale down (e.g. 20k episodes ≈ 2–4 GB) if Phase 0 throughput is lower.

## 3. Dataset types

| Dataset | Collection policy | Size (EST) | Use |
|---|---|---|---|
| **D-RAND** | Random primitives on random objects (uniform over the action library, safety-filtered) | 50k episodes × 10–20 interactions | Pre-train perception, dynamics, beliefs |
| **D-SCRIPT** | Scripted "checklist" protocols (push/lift/drop each object) | 10k episodes | Ensures coverage of informative experiments |
| **D-ACTIVE** | Collected by the agent's own experimenter during closed-loop phases | grows over time | Reduces the active/random distribution shift; continual learning |
| **D-PERC** | Rendered frames + masks + states sampled from D-RAND | ~300k–1M frames (rendered on the fly) | Perception training |
| **D-EVAL** | Fixed seeds per split and protocol | ~2k worlds per split | Evaluation only (frozen) |

## 4. Episode schema (unified)

```text
episode/
  meta.json        world_spec (seed, objects, shapes, appearances, rule id), split, generator version
  truth.json       θ_i per object, relations, world physics params        (evaluation only)
  states.npz       qpos, qvel per step (float32), timestamps
  actions.jsonl    primitive, params, start/end step, safety flags, cost
  sensors.npz      effector force/torque, proprioception per step
  agent.jsonl      (closed-loop runs) beliefs μ,Σ per step, chosen-candidate scores, predictions
```
Packed as sharded Parquet/NPZ archives (e.g. 1,000 episodes per shard) with a `manifest.json` (counts, SHA-256 per shard, generator commit, config hash).

## 5. Splits (leak-free by construction)

| Split | Defined by |
|---|---|
| train / val / test-ID | disjoint world seeds; same generator ranges |
| test-shape | held-out shapes |
| test-count | 5–6 objects |
| test-θ-OOD | properties outside training ranges |
| test-rule | appearance→property rules never used in training |
| test-env | table friction / gravity scaling |
| test-rel | worlds with hidden relations (also appear in train at a lower rate) |
| test-mem | object re-encounter scenarios (sequences of worlds sharing objects) |
| test-cont | ordered world sequences for continual learning |

Rules: split membership is a deterministic function of seed ranges. Disjointness is unit-tested. Test splits are untouched until configurations are frozen (tag `freeze-*`).

## 6. Generation budget (EST, to be measured in Phase 0/1)

| Item | Estimate |
|---|---|
| Sim time per episode | 15 interactions × ~2 s = 30 s simulated → 15k steps at 2 ms |
| Physics throughput | ≥ 2,000 steps/s per core (4-object scene) → ~7 s per episode per core |
| D-RAND on 4 M1 performance cores | 50k × 7 s / 4 ≈ 24 h (or ~6–8 h on an 8–16 vCPU cloud CPU) |
| Disk (states + replay layers, 20 Hz) | ~4–8 GB compressed for D-RAND + D-SCRIPT + D-EVAL (derivation §2) |

If throughput is lower than estimated: reduce to 20k episodes for initial phases, or generate on cloud CPUs (Kaggle/Colab sessions provide multi-core CPUs at no cost ○).

## 7. Real-world data (validation only; D-128, `04_…` §7)

| Dataset | Status (checked 2026-12-16) | Licence | Use |
|---|---|---|---|
| **MIT Push** (arXiv 1604.04038) | Downloadable (Dropbox links live); ~6,000 pushes reported by arXiv 1710.04102 (○ to verify on download) | **Not stated**: local research use only; no redistribution | **Track R1:** sim→real check of push dynamics and friction belief. Download only after owner approval, with size checked first |
| **Own tabletop recordings** | To be recorded by the owner in P8 | Ours (CC BY 4.0 PROP) | **Track R2:** human-in-the-loop experimentation; publishable (phone videos, marker poses, ground truth) |
| Omnipush (arXiv 1910.00618) | Main data corrupted per dataset page; FTP unreachable | CC BY 4.0 | Only if recovered |
| Physion++ (arXiv 2306.15668) | Public (AWS) | MIT | Optional passive-video transfer test |
| ComPhy (arXiv 2205.01089) | ○ to check | ○ | Optional |

## 8. Publication of data
- HF dataset: Lab generator + **state-level datasets** (small) + a **rendered preview subset** (e.g. 1k episodes as MP4) + dataset card (generator version, ranges, rules, identifiability matrix, licence).
- Licence for our data: PROP CC BY 4.0 (D-116, owner).
- Because data is regenerable from code + seeds, the generator itself is the primary artefact.

## 9. Data quality checks (automated)
NaN/inf, interpenetration, energy sanity, settle detection, safety-flag rates (< 5%), distribution plots per split, determinism (regenerate 20 random episodes), split disjointness, truth never written into agent-facing files.
