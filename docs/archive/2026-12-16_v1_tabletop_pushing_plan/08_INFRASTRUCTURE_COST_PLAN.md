# 08 — Infrastructure & Cost Plan

**Status:** AGREED: no paid hardware. Free tools by default. Paid options are listed for information only and require owner approval (none are needed for v0.1).

---

## 1. Local machine (FACT, measured 2026-12-16)

| Resource | Value | Implication |
|---|---|---|
| CPU | Apple M1, 4 performance + 4 efficiency cores | Sim generation parallelises well across ~4–6 workers |
| RAM | 8 GB | Keep datasets streamable; batch sizes modest; v0.1 data (< 1 GB) fits in memory |
| GPU | M1 integrated, PyTorch MPS available (torch 2.8.0) | Enough for ~1–5 M-parameter models |
| Disk free | **12 GB** (94% used) | **Main constraint.** Fine for v0.1; tight for v0.2 images |
| OS / Python | macOS 26.0, Python 3.12.7 (Anaconda base) | Use a separate env |

## 2. Resource budget for v0.1 (ESTIMATES; validated at M1/M2/M4)

| Item | Disk | Time |
|---|---|---|
| New Python env (torch, mujoco, deps) | 1.5–3 GB | 10 min |
| Sim dataset v0.1 (~320k pushes) | 0.2–0.6 GB | 3–60 min generation |
| MIT Push subset (audit + selected shapes/surfaces) | ≤ 2 GB (size to be checked **before** download) | — |
| Checkpoints (≈ 100 runs × ≤ 20 MB) | ≤ 2 GB (prune non-best) | — |
| Training + evaluation, all experiments | — | ~15–40 h machine time (`05_…` §4) |
| **Total disk** | **~4–8 GB** | |

**Risk:** this leaves only ~4–8 GB headroom on a 94%-full disk. Recommended owner action before M2: free ≥ 10 GB, or use an external drive for `data/` and `runs/` (R-08).

## 3. v0.2 (images) budget, for planning only

| Item | Estimate |
|---|---|
| 64×64 RGB, 2 frames per push, 320k pushes | ~7.9 GB raw uint8 (~2–4 GB PNG/WebP compressed) |
| + depth | roughly ×1.3 |
| Mitigation | fewer episodes (100k pushes), 48×48, on-the-fly rendering during training (no storage), external disk |
| Training | CNN encoder; likely needs free Colab GPU for reasonable iteration speed |

## 4. Cloud and services

| Service | Use | Tier | Cost |
|---|---|---|---|
| GitHub | code, CI (Actions) | Free (public repo) | £0 |
| Hugging Face Hub | dataset, model weights, model/dataset cards | Free | £0 |
| Hugging Face Spaces | interactive demo | Free CPU tier | £0 (demo must be CPU-light) |
| Google Colab | optional GPU for sweeps/v0.2 | Free tier (availability not guaranteed) | £0 |
| Weights & Biases | optional experiment tracking | Free personal tier | £0 |
| arXiv | optional preprint | Free (may need endorsement for first-time submitters) | £0 |

Paid options (not needed, **not approved**): Colab paid tiers, HF Pro / paid Space hardware, cloud GPUs. Current prices must be checked at the time of any decision. None are planned.

## 5. Financial estimate

| Category | v0.1 cost |
|---|---|
| Hardware | £0 (existing laptop) |
| Compute | £0 (local + free tiers) |
| Data | £0 (self-generated + free research datasets) |
| Hosting/publication | £0 |
| Optional external SSD if disk can't be freed | ~£40–80 one-off (owner decision; indicative UK retail, not a quote) |
| Electricity for ~40 h of laptop compute | negligible (M1 under load ≈ 20–30 W → ~1 kWh) |
| **Total** | **£0 (optional ≤ £80)** |

The original `context/` budget (£250k pre-seed) applies to the paused startup, not this project.

## 6. Demo hosting constraints
- The free CPU Space must run inference with a ~1–5 M-parameter ensemble on CPU. Expected latency is well under 1 s per prediction (ESTIMATE).
- Running MuJoCo inside the Space is possible (CPU wheels) but adds build risk. Fallback: the demo replays pre-generated sim episodes and the model predicts live.
