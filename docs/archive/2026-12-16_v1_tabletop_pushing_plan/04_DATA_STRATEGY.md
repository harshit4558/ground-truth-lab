# 04 — Data Strategy

**Status:** AGREED: generate our own simulated data, and also train on real data with splits by object. Everything else here is PROPOSED. **No large downloads occur before owner approval** (`context/README_START_HERE.md`).

---

## 1. Sources at a glance

| Source | Role | Availability (checked 2026-12-16) | Licence | Use |
|---|---|---|---|---|
| **Own MuJoCo sim** | Training, active-learning loop, ground-truth θ | We generate it | Ours (PROPOSED: CC BY 4.0 for data, MIT/Apache-2.0 for code) | Train, validate, test, publish |
| **MIT Push dataset** (Yu et al. 2016, arXiv 1604.04038) | Real-world evaluation + fine-tuning | **Available** via Dropbox links on the project page | **No dataset licence stated** (the CC BY 3.0 text on the page is for the website template). Paper on DSpace: CC BY-NC-SA | Local use for research; **do not redistribute raw data**; publish derived metrics/code only |
| **Omnipush** (Bauza et al. 2019, arXiv 1910.00618) | Best real-world fit (hidden mass distribution, meta-learning benchmark) | **Main data unavailable.** Page states it was hacked/corrupted 13 Aug 2021; FTP host did not respond on port 21 in our test. CAD models and a video-prediction subset were recovered | **CC BY 4.0** (stated on dataset page) | If recovered: train/eval/benchmark; redistribution allowed with attribution |
| Physion++ (arXiv 2306.15668) | Video physics-property inference | Available (AWS), MIT licence | MIT | v0.2 image work only |
| DROID / Open X-Embodiment / AgiBot / Ego-Exo4D | — | — | — | **Not used:** no object-state outcome labels for this task (`context/03…`) |

## 2. Simulated data: specification

### 2.1 Scene (PROPOSED)
- Flat table (plane) and one rigid object resting on it with a **free joint**. Motion is effectively planar for low pushes. Tipping is possible physically but logged and filtered in v0.1 (`tipped` flag).
- Pusher: a small cylinder or sphere tip driven as a **mocap/kinematic body** (position-controlled) or by an applied force (force-controlled mode).
- Contact: MuJoCo elliptic friction cones and a fine timestep (≤ 2 ms) to reduce contact artefacts. **ASSUMPTION:** MuJoCo's soft-contact model is adequate for planar sliding. This is verified in E0 against analytical quasi-static predictions (R-03).

### 2.2 Objects
| Set | Shapes | Use |
|---|---|---|
| Train shapes | box (various aspect ratios), cylinder/disc, triangular prism, ellipse (approximated) | train/val |
| Held-out shapes | hexagon, L-shape (composite geoms), "butterfly"-like non-convex | test-unseen-shape |
| MIT Push replicas | 11 shapes rebuilt from published meshes/dimensions (rect1–3, tri1–3, ellip1–3, hex, butter) | sim↔real alignment (PROPOSED; meshes linked from MIT Push page; licence of meshes OPEN). **Leakage rule:** replicas of any shape used in a held-out split (sim test-shape or real-test) must be excluded from training in variant C′ |

Footprint 5–15 cm, height 2–5 cm (low, to limit tipping).

### 2.3 Hidden parameters θ (sampled per episode)

| Parameter | Train/val range (PROPOSED) | OOD test range | Notes |
|---|---|---|---|
| Total mass m | 0.1–1.5 kg | 1.5–3.0 kg | Inferable only with force / dynamic pushes (§3) |
| CoM offset (x,y) | within 0–40% of half-extent (via hidden internal weight geom) | 40–60% | Main driver of rotation in slow pushes |
| Surface friction μ_s | 0.1–0.6 | 0.6–0.9 and 0.05–0.1 | Inferable via force or strikes |
| Pusher–object friction μ_p | 0.1–0.5 | 0.5–0.8 | Affects stick/slip at contact |
| Optional: friction anisotropy / patchy table | off in v0.1 | — | v0.2 |

Sampling: log-uniform for m, uniform otherwise. θ ranges become part of the published dataset card.

### 2.4 Action space

| Mode | Parameters | Purpose |
|---|---|---|
| **Slow push** (position-controlled) | side/contact arc-length ∈ [0,1], angle ∈ [−60°, 60°] from normal, distance 2–5 cm, speed 1–5 cm/s | Matches MIT Push/Omnipush style; reveals CoM, μ_p |
| **Constant-force push** | contact, angle, force 1–15 N, duration 0.2–1 s | Separates m and μ_s |
| **Strike** | contact, angle, pusher speed 0.2–1 m/s, short stroke | Object coasts; reveals μ_s |

Whether v0.1 includes all three modes is **OPEN (Q-06)**. Recommendation: slow + constant-force in v0.1, and strike as an extension.

### 2.5 Observations recorded per push
- Object pose before and after settle (world frame) → Δpose in the object frame.
- Object trajectory subsampled (e.g. 20 waypoints). Not a v0.1 target, stored for future trajectory prediction.
- Pusher trajectory and **contact force trace** (sim sensor), stored as summary + downsampled series.
- Flags: `lost_contact`, `tipped`, `out_of_bounds`, `sim_unstable`.
- Hidden θ (ground truth; **never** fed to the model except in oracle/probe experiments).

### 2.6 Noise model
- Observation noise added at **load time** (not baked into stored data), so clean and noisy variants come from the same files: pose noise σ ≈ 0.5 mm / 0.5°, matching Omnipush's reported Vicon accuracy. Force noise ≈ 2% + 0.05 N (ESTIMATE).

## 3. Identifiability check (pre-condition for everything else)

Before any learning, experiment **E0** (`05_…`) must show empirically in our sim that:
1. With slow pushes and no force, outcomes are (near) invariant to m and μ_s at fixed CoM/μ_p (expected from quasi-static mechanics).
2. With force sensing or constant-force pushes, outcomes or force do vary with m and μ_s.

If (1) fails, the sim is not in the quasi-static regime we think it is, or contact parameters are wrong. That must be diagnosed before going further. If (2) fails, the hidden parameters are not inferable with the proposed actions, and the design must change (R-01).

## 4. Episode schema (unified, sim and real)

```text
episode
├── episode_id: str            # globally unique
├── source: {"sim","mit_push","omnipush"}
├── object: {shape_id, dims, mesh_ref}
├── theta: {mass, com_x, com_y, mu_s, mu_p} | null   # null for real where unknown
├── surface_id: str | null     # real data: material name
├── split_group: str           # key used for leak-free splitting
└── pushes: list[
      push_index, mode, action{contact, angle, distance|force|speed, duration},
      pose_before[x,y,θ], pose_after[x,y,θ], delta_obj_frame[dx,dy,dθ],
      force_summary{...} | null, traj_ref | null, flags{...}
    ]
```

Storage: Parquet (one row per push, episode columns repeated), plus a `manifest.json` with version, generator commit, config hash, counts, and SHA-256 per file. Parquet loads directly into Hugging Face `datasets`.

## 5. Volume and generation budget (ESTIMATES, to be profiled in M1/M2)

| Item | Estimate | Basis |
|---|---|---|
| Episodes (dataset v0.1) | 20,000 | Omnipush scale is 250 objects × 250 pushes; we need many distinct θ |
| Pushes per episode | 16 (≥ max context 8 + 8 queries) | |
| Total pushes | ~320,000 | |
| Sim steps per push | ~750–1,500 (2 ms step, 1.5–3 s incl. settle) | |
| Throughput | ~100–500 pushes/s per core (simple scene) | **Unverified**; MuJoCo is fast for tiny scenes; measure in M1 |
| Wall time | ~3–60 min on 4 performance cores | |
| Disk (Parquet, with force summaries + 20-pt trajectories) | ~0.2–0.6 GB | ~0.5–2 KB per push |

## 6. Splits (leak-free by construction)

| Split | Definition | Purpose |
|---|---|---|
| train | 70% of episodes with train shapes and in-range θ | fit |
| val | 15%, disjoint episodes, same distribution | early stopping, calibration fitting, hyper-parameters |
| test-ID | 15%, disjoint episodes | headline in-distribution numbers |
| test-OOD-θ | in-range shapes, θ outside training ranges | generalisation (idea 5) |
| test-shape | held-out shapes | generalisation to unseen geometry |
| real-test | held-out **objects** (MIT Push: held-out shapes; and/or held-out surfaces) | sim→real (H7) |
| real-train/val | remaining real objects | fine-tuning (H7b) |

Rules: no episode or object appears in two splits. Context and query pushes for a test object both come from the test split. Split manifests (lists of IDs) are versioned in git. Test splits are not evaluated until a model configuration is frozen (pre-registration).

## 7. Real-data audit plan (milestone M6, after owner approval)

1. Download **one** small MIT Push archive (e.g. one surface/shape JSON zip; the page links `rect1_json.zip`) and inspect it. No bulk download.
2. Verify fields: timestamps, units (page states metres), sampling rate (250 Hz per later paper arXiv 1710.04102), force channels, push parameters encoded in file names (`a`, `v`, `i`, `s`, `t`), and the `unreliable_files.txt` list.
3. Confirm the dataset count (~6,000 pushes per arXiv 1710.04102, to verify) and the per-object physical data (mass per shape).
4. Write the adapter and unit tests (round-trip of frames/units on a known push).
5. Decide the real split (Q-09): held-out shapes vs held-out surfaces vs both.
6. Record everything in `docs/dataset_audit.md`.

**Omnipush:** ask the authors whether the corrupted data has backups (owner action, Q-08). Contact details are on the dataset page. If recovered, repeat the audit. Its benchmark target (Δx, Δy, Δθ from pusher x, y and angle) maps directly onto our schema.

## 8. Data quality (QA) checks, automated

- No NaN/inf. All poses within workspace. |Δθ| < π per push.
- Physical sanity: energy not increasing without input, object at rest at settle time (velocity < threshold), contact occurred when expected.
- Distribution plots per split (θ, actions, outcomes). Flag rates (tipped, lost contact) under 5%, otherwise the sim config is revised.
- Determinism: regenerate 20 random episodes from seed and require byte-identical outcomes (or tolerance-equal if MuJoCo threading prevents bitwise equality).
- Leakage test: assert that the split ID sets are disjoint.

## 9. Publication of data
- HF dataset `ground-truth-push-sim-v0.1` (name PROPOSED): Parquet, manifest, dataset card (generator version, θ ranges, licence, intended use, limitations, citation).
- Real data is **not** re-uploaded unless the licence permits it (Omnipush CC BY 4.0 would permit it with attribution; MIT Push would not, absent a stated licence).
