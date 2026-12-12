# Drafts on Two Clocks — Exact Chunked Prefill & Continuous-Batching Engine

Exact, cache-owning continuous-batching inference engine for **Qwen2.5-1.5B FP16** (`Qwen/Qwen2.5-1.5B`, revision `8faed761d45a263340a0528343f099c05c9a4323`) targeting hosted Google Colab Tesla T4 (`torch==2.12.0+cu126`, `transformers==5.15.1`).

![Drafts on Two Clocks — Colab T4 Benchmark & Stress Summary](results/results_overview.png)

- **Animated Execution Explainer:** [results/two-clocks-explainer.gif](results/two-clocks-explainer.gif) (live T4 Pressure replay & verified scoreboard)

## Problem Statement

Running a language model on a single GPU creates a two-clock scheduling conflict whenever newly arriving prompts compete with requests that are already decoding token by token:

1. **First Clock (Time-to-First-Token / Queue Latency — Burst Workload):** New requests arrive across tight bursts (`12` to `24` requests, prompt lengths up to `768` tokens, active slot cap `max_active=8`) and wait for queued prefills ahead of them to clear before receiving their first committed token (scored on **Burst p95 TTFT** and makespan).
2. **Second Clock (Inter-Token Stream Smoothness — Pressure Workload):** Four steady decode streams (`s0–s3`) must continue emitting tokens smoothly without stalling when delayed long prompts arrive mid-flight (scored on **Streaming Pressure p95 worst consecutive inter-token gap**, plus makespan and Pressure p95 TTFT eligibility guards).
3. **Strict Correctness & API Contract:** Every request calls `engine.step(arrivals, emit)` on quantized steps, commits at most `8` tokens per request per step, continues through EOS up to exact `output_tokens`, emits each decided token before cache bookkeeping, and must match an independent single-request greedy oracle (`argmax`, lowest token ID breaking ties) token for token across every trial.

## What We Built & Engineering Progression

Instead of relying on ad-hoc heuristics, we designed a clean, deterministic inference scheduler and refined every design choice through controlled ablations and failure diagnostics on Colab T4:

1. **Per-Request KV-Cache Ownership & Bounded Chunked Prefill (`engine/cache.py`, `engine/scheduler.py`):**
   - Each active request owns its own unpadded Hugging Face `DynamicCache`, freed immediately (`req.cache = None`) upon finishing so peak T4 memory stays around `3.18–3.32 GiB` (`< 23%` of `15 GiB`).
   - Every `step(arrivals, emit)` admits pending arrivals FIFO up to `max_active=8`, executes one decode round across active decoding requests, and then advances at most one `128`-token chunk of prefill on the head prefill request.
   - Inside batched decode, `build_batched_decode_inputs` left-pads active caches with an explicit binary `attention_mask` and contiguous per-request `position_ids`. Decided batched greedy tokens call `emit(...)` *immediately before* `unpack_batched_decode_caches(...)` so host timestamps capture token readiness without cache-unpacking delay.

2. **Controlled Ablation: Isolating Batched Decode (`baseline` vs `ablation` vs `optimized`):**
   - In this codebase, `ReferenceBaselineEngine` (`BASELINE_CONFIG`, `engine/baseline.py`) and `ABLATION_CONFIG` share identical `128/128` chunked-prefill scheduling with `batched_decode=False` (serving as side-by-side unbatched controls: `7512.41 ms` vs `7447.59 ms` Burst TTFT, `317.67 ms` vs `396.90 ms` Pressure worst gap).
   - Enabling continuous batched decode (`batched_decode=True`) alongside `128`-token chunking amortizes decoder weight reads across active streams, cutting Burst p95 TTFT by **2.28x** (`3297.81 ms`, `0.4390x`) and Pressure worst inter-token gap by **2.12x** (`150.12 ms`, `0.4726x`), earning **`70.0 / 70`** on Public Practice.

3. **Rejecting Load-Aware Dynamic Chunking (`256/128/64`) After Stress Regressions:**
   - We tested an adaptive challenger (`LOAD_AWARE_CONFIG` in [results/stress.json](results/stress.json)) that enlarged idle prefill chunks (`256`) and shrank chunks under heavy decode load (`64`). Larger idle chunks inflated Burst queueing (`14.02/20` on `burst_s1`), smaller heavy chunks slowed Pressure makespan (`0.716x` vs `0.460x`), and the run still failed exactness on `burst_s2` (`23/24`), so we kept balanced fixed `128/128` chunks.

4. **Root-Causing & Eliminating FP16 Batched Greedy Divergence (`burst_s2_r3` & `sdpa_math_decode=True`):**
   - Default FP16 batched decode diverged on a single 24-request stress sequence (`burst_s2_r3`, `23/24` exact -> `0/20` ineligible). Oracle margin inspection ([results/t4_tune.json](results/t4_tune.json), [results/burst_s2_diag.json](results/burst_s2_diag.json)) traced the flip to `pos=2` (`token 11469` at `20.0625` vs `token 5646` at `20.046875` — `1` FP16 ULP gap of `0.015625`) and `pos=4` (an exact FP16 tie `18.828125 == 18.828125` where lowest token ID `501` must beat `1790`).
   - Disabling reduced-precision FP16 GEMM reduction alone (`fp32_matmul_accum=True`) still failed `burst_s2` (`23/24`). Adding a logit-margin guard (`near_tie_margin=1.0`) recovered `100%` exactness across all 6 stress traces, *but* forced `54` Burst / `76` Pressure single-request fallbacks in tuning (`248.68 ms` Pressure gap, `64.91/70`).
   - Scoping only batched decode inside `torch.nn.attention.sdpa_kernel(SDPBackend.MATH)` (`sdpa_math_decode=True`, `near_tie_margin=0.0`) restored `100%` exact greedy parity across every public, screening, and held-out trial with **`0` fallbacks** (note: the T4 probe in [results/sdpa_math_verification.json](results/sdpa_math_verification.json) verified `flash_enabled`, `mem_efficient_enabled`, and `math_enabled` availability without exposing the default dispatched kernel via `_fused_sdp_choice`).

## Summary Results (Tesla T4)

All results below were measured on hosted Colab `Tesla T4` (`torch 2.12.0+cu126`, `transformers 5.15.1`, `100%` greedy token-for-token oracle parity across every request and trial):

| Benchmark | Metric | Baseline (Chunk-128 Unbatched) | Ablation (Chunk-128 Unbatched) | Optimized (Chunk-128 + Batched + Math SDPA) | Ratio vs Baseline |
|---|---|---:|---:|---:|---:|
| Public Burst (3 trials) | p95 TTFT | `7512.41 ms` | `7447.59 ms` | **`3297.81 ms`** | **`0.4390x`** (`20.00/20`) |
| Public Burst (3 trials) | Makespan | `11329.06 ms` | `11183.55 ms` | **`4733.13 ms`** | **`0.4178x`** |
| Public Pressure (3 trials) | p95 Worst Gap (`s0–s3`) | `317.67 ms` | `396.90 ms` | **`150.12 ms`** | **`0.4726x`** (`20.00/20`) |
| Public Pressure (3 trials) | p95 TTFT | `11767.25 ms` | `11870.72 ms` | **`5066.91 ms`** | **`0.4306x`** |
| Public Pressure (3 trials) | Makespan | `13401.91 ms` | `13230.32 ms` | **`6193.53 ms`** | **`0.4621x`** |
| Held-Out Stress `burst_h1` (20 reqs, 3 trials) | p95 TTFT | `16223.63 ms` | — | **`5945.71 ms`** | **`0.3665x`** (`20.00/20`) |
| Held-Out Stress `pressure_h1` (18 reqs, 3 trials) | p95 Worst Gap | `365.86 ms` | — | **`150.71 ms`** | **`0.4119x`** (`20.00/20`) |

- **Public Practice Score ([results/practice.json](results/practice.json)):** **`70.0 / 70`** (`30.0` exactness + `20.0` Burst + `20.0` Pressure), peak VRAM `3252.70–3324.14 MiB` (`3.18–3.25 GiB / 15 GiB`).
- **4-Trace Seeded Stress Screening ([results/stress_sdpa_math.json](results/stress_sdpa_math.json)):** **`70.0 / 70`** (`1.00` exact, `mean_primary_ratio=0.3877`, `mean_makespan_ratio=0.4345`).
- **Held-Out Stress (`burst_h1`, `pressure_h1`, 3 trials each, [results/stress_sdpa_math.json](results/stress_sdpa_math.json)):** **`1.00` exact** and **`20.0 / 20`** on both traces (`3348.58–3354.79 MiB` peak VRAM).

## Architecture Overview

1. **`submission.py` (`make_engine(context, variant)`):** Dispatches `"baseline"` (`ReferenceBaselineEngine`), `"ablation"` (`ChunkedBatchEngine(context, ABLATION_CONFIG)`), and `"optimized"` (`ChunkedBatchEngine(context, OPTIMIZED_CONFIG)`).
2. **`engine/scheduler.py` (`ChunkedBatchEngine` & `SchedulerConfig`):**
   - `OPTIMIZED_CONFIG`: `decode_prefill_chunk=128`, `idle_prefill_chunk=128`, `batched_decode=True`, `sdpa_math_decode=True`, `near_tie_margin=0.0`.
   - `ABLATION_CONFIG`: `decode_prefill_chunk=128`, `idle_prefill_chunk=128`, `batched_decode=False` (matching `BASELINE_CONFIG` in `engine/baseline.py` to isolate batched decode cleanly).
3. **`engine/cache.py` (`can_batch_caches`, `build_batched_decode_inputs`, `unpack_batched_decode_caches`):** Packs/unpacks per-request `DynamicCache` tensors with left-padding masks and contiguous per-request position IDs, ensuring zero cross-request KV leakage.

## Raw Result Artifacts

- [results/practice.json](results/practice.json) — Verified hosted T4 public practice output (`70.0/70`, 18 trials)
- [results/stress_sdpa_math.json](results/stress_sdpa_math.json) — Seeded stress screening (`burst_s1`, `burst_s2`, `pressure_s1`, `pressure_s2`) + 3-trial held-out generalization (`burst_h1`, `pressure_h1`)
- [results/sdpa_math_verification.json](results/sdpa_math_verification.json) — SDPA backend availability telemetry + combined verification summary
- [results/t4_tune.json](results/t4_tune.json) — `fp32_matmul_accum`, `near_tie_margin`, and `sdpa_math_decode` sweep + `burst_s2_r3` oracle logit margins
- [results/burst_s2_diag.json](results/burst_s2_diag.json) — Near-tie margin diagnostic sweep (`0.0` through `1.0`)
- [results/stress.json](results/stress.json) — Early stress comparison (`load_aware` vs `fixed_128` with `near_tie_margin=1.0`)

## Quickstart & Exact Reproduction

### 1. Environment Setup (Colab T4 or CUDA Machine)

Install pinned T4 dependencies (`requirements.txt` adds no external packages beyond `benchmark/requirements-t4.txt`):

```bash
python benchmark/setup_t4.py
python -m benchmark.t4_check
```

### 2. Local Tests & Interface Canary (CPU or GPU)

```bash
python -m unittest discover -s tests -v
python tests/test_canary.py
```

### 3. Single Command to Reproduce `results/practice.json`

Runs all 3 variants (`baseline`, `ablation`, `optimized`) for 3 trials on both public Burst and Pressure workloads and writes `results/practice.json`:

```bash
python -m benchmark.practice
```

To regenerate the summary figure after updating results:

```bash
python -m benchmark.plot_results
```
