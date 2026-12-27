# 13 — Infrastructure & Cost Plan

> **Updated 2026-12-27 (D-164 to D-168):** the main goal is now to beat ContextWorld; see [`20_CONTEXTWORLD_PLAN.md`](20_CONTEXTWORLD_PLAN.md), which wins wherever the two disagree. GPU needs are in `20_…` §7. The laptop now has about 120 GB free (measured 2026-12-27), so the old disk limit no longer applies; heavy data still stays on the GPU machine.

**Revision 2 (2026-12-16), owner review point 5.** Every number carries one of three labels:
- **VERIFIED:** measured on the owner's machine, or quoted from an official page or package registry today.
- **ESTIMATE:** our calculation. Assumptions are stated, and the number will be replaced by a measurement.
- **UNCERTAIN 3RD-PARTY:** a limit set by an external service that isn't officially published, or that can change without notice.

**No paid infrastructure without owner approval.**

---

## 1. Local machine (VERIFIED, measured 2026-12-16)

| Item | Value |
|---|---|
| CPU / RAM | Apple M1, 4 performance + 4 efficiency cores, 8 GB |
| OS | macOS 26.0 |
| Python / PyTorch | 3.12.7 (anaconda); torch 2.8.0 with MPS available; installed torch occupies 382 MB |
| MuJoCo | not installed |
| Disk | 228 GiB total, **13 GiB free (94% used)** (12 GiB earlier the same day) |
| Git | project folder is not yet a repository |

**Role:** development, tests, Phase 0 entirely, state-level (L0) science, small datasets, video rendering, web demo.
**Not suitable for:** pixel perception training at scale (L1/L2), large ablation sweeps. (ESTIMATE: 8 GB unified memory limits batch sizes. MPS throughput for our models is unmeasured.)

## 2. Software sizes (VERIFIED from PyPI/npm metadata, 2026-12-16)

| Package | Version | Download size (macOS arm64, cp312) | Licence |
|---|---|---|---|
| `mujoco` → `mujoco-core` | 4.1.0 | 10.2 MB (core wheel; meta-package also pulls `mujoco-studio`, glfw, pyopengl) | Apache-2.0 |
| `@mujoco/mujoco` (npm, browser) | 4.1.0 | 12.5 MB unpacked | Apache-2.0 |
| `torch` | 2.15.0 latest (2.8.0 installed) | 138.6 MB (Linux x86-64 wheel 539 MB) | BSD-style ○ |
| `rerun-sdk` | 0.46.1 | 167.1 MB | MIT/Apache ✔ (earlier check) |
| `onnxruntime` | 1.32.0 | 22.5 MB | MIT ○ |

**Phase 0 environment (ESTIMATE):** MuJoCo + numpy + test tooling ≈ **< 0.5 GB** including the uv cache. Torch is not needed in Phase 0. **Full project environment (ESTIMATE):** 1.5–3 GB (torch, rerun, onnx, plotting, uv cache).

## 3. Free and cheap external compute

| Resource | What is VERIFIED (official page, 2026-12-16) | What is UNCERTAIN 3RD-PARTY | Role |
|---|---|---|---|
| **Kaggle Notebooks** | Nothing. The official docs pages (`kaggle.com/docs/notebooks`, `/efficient-gpu-usage`) are JavaScript-rendered and couldn't be read by our tools | Weekly GPU quota (**~30 h/week commonly reported**), GPU type (P100 / 2×T4), session cap (reported 9–12 h), disk, dataset limits. **Owner to confirm in their account settings (Q-206)** | Planned primary free GPU |
| **Google Colab (free)** | FAQ: "Colab resources are not guaranteed and not unlimited"; "Colab does not publish these limits"; free version notebooks run "for at most 12 hours"; GPU access in the free version "is heavily restricted" | Actual GPU availability on any given day | Secondary, opportunistic. **Not plannable** |
| **HF Spaces** | "Static Spaces are free for everyone." "Gradio and Docker Spaces … require a paid plan to create: PRO for personal accounts". CPU Basic 2 vCPU/16 GB has no hourly cost. Free accounts may still host up to 2 Gradio Spaces on ZeroGPU | Static-Space size limits (not stated) | **Browser demo on a Static Space** (D-112). Server demo would need PRO |
| **HF PRO** | $9/month; adds hosting of Gradio/Docker Spaces on compute, 8× ZeroGPU quota | — | Optional only |
| **HF Hub storage** | Free private storage 100 GB. Free public storage "Best-effort" ("generous… please use this resource responsibly"). Single file hard limit 500 GB. ≤ 10k files per folder | What "best-effort" tolerates long-term | Public dataset (~4–8 GB compressed) and weights (< 1 GB). **Shard into ≤ a few thousand files** |
| **GitHub / Actions / Pages** | Not re-verified this session ○ | — | Code, CI, demo mirror |

## 4. GPU need, recomputed (ESTIMATE)

| Work | Basis of estimate | GPU-hours |
|---|---|---|
| L0 science (P2–P4, E1–E10): state-level models of 3–8 M params on vector inputs | Small models; runs on M1 CPU/MPS overnight or cloud CPU. GPU only to speed up seed sweeps | 0–30 |
| L1 perception (segmenter + object encoder) | 3–5 h per config; ~4–6 configs incl. tuning; **rendering is the bottleneck**, so frames are cached on the cloud machine | 15–30 |
| Pixel-system re-runs (E11) and dynamics fine-tuning on perceived states | ~3 seeds × main comparisons | 20–40 |
| L2 unsupervised slots (SAVi-style) | Literature-scale slot training is long (○); time-boxed budget | 30–90 |
| Pixel ablations, external baselines (optional DINO-WM/LeWM), failure analysis | — | 15–40 |
| **Total** | | **~80–230 GPU-hours** (central ≈ 130) |

**What this means in calendar time:**
- **If** the commonly reported Kaggle quota (~30 h/week) holds, 130 h ≈ 4–5 weeks of quota, spread across P5–P6.
- **If** quotas are lower or GPUs unavailable, the fallback is paid GPU. At indicative budget-provider prices of £0.3–1/GPU-h (prices **not verified**, check at decision time), the full need costs ≈ £40–230.
- The L0 science (the core research questions H1–H7, H9–H11) **does not depend on any cloud GPU**. Only the pixel-perception track does.

## 5. Storage, recomputed

| Item | Size | Label | Location |
|---|---|---|---|
| Phase 0 env + outputs (reports, small study data, videos) | < 2 GB | ESTIMATE | local, **fits today's 13 GiB** |
| Full Python env | 1.5–3 GB | ESTIMATE | local |
| State datasets at 20 Hz incl. replay layers (50k episodes, all splits) | 4–8 GB compressed, 7–15 GB raw (derivation in `08_…` §2) | ESTIMATE | HF/Kaggle full; local working subset 1–3 GB |
| Rendered frame caches for perception | 10–50 GB | ESTIMATE | **cloud machines only** |
| Checkpoints | 1–5 GB (pruned) | ESTIMATE | HF Hub private (100 GB free VERIFIED) + local best-only |
| Videos / recordings | 1–3 GB | ESTIMATE | local + release assets |
| **Local total from Phase 1 onward** | **~6–15 GB** | ESTIMATE | |

**Conclusion:** Phase 0 fits the current 13 GiB free. **Phase 1 onward does not fit comfortably** (the OS also needs headroom). This is owner decision D-122: free ≥ 30 GB, **or** an external SSD (indicative £40–80, not a quote), **or** cloud-first data with small local subsets. It must be decided before Phase 1, not before Phase 0.

## 6. Inference targets (ESTIMATE, measured in P2/P7)
| Setting | Target |
|---|---|
| Python CPU (M1), one prediction (5 objects, 1 hypothesis) | < 20 ms |
| EIG decision (N=256 candidates, S=16 samples, M=5) on CUDA | < 1 s |
| Browser (ONNX Runtime Web), one prediction | < 50 ms |
| Browser EIG (N=32, S=8) | < 1.5 s |

## 7. Budget

| Item | Default | Optional (needs approval) |
|---|---|---|
| Hardware | £0 | external SSD ~£40–80 (ESTIMATE) |
| GPU compute | £0 (Kaggle/Colab free, UNCERTAIN) | paid GPU fallback ≈ £40–230 (ESTIMATE) |
| Hosting | £0 (Static Space VERIFIED free; HF Hub; GitHub Pages) | HF PRO $9/month (VERIFIED) for a server demo; not planned |
| Real-world validation kit | — | £10–30 (boxes, coins/washers, printed markers, phone stand; kitchen scale if not owned) |
| **Total** | **£0** | **≤ ~£350** if every option is taken |

## 8. Accounts (owner action)
GitHub (public repo at release), Hugging Face (dataset/model/Space), Kaggle (GPU; the account page shows the real quota). The owner creates the accounts. No credentials go in the repo, and tokens are read only from environment variables.
