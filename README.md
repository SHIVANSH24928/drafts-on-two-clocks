# Drafts on Two Clocks — Exact Chunked Prefill & Continuous-Batching Engine

Exact, cache-owning continuous-batching inference engine for **Qwen2.5-1.5B FP16** (`Qwen/Qwen2.5-1.5B`, revision `8faed761d45a263340a0528343f099c05c9a4323`) targeting Google Colab Tesla T4 (`torch==2.12.0+cu126`, `transformers==5.15.1`).

![Drafts on Two Clocks — Colab T4 Benchmark & Stress Summary](results/results_overview.png)

- **Animated Execution Explainer:** [results/two-clocks-explainer.gif](results/two-clocks-explainer.gif) (real T4 Pressure replay & scoreboard)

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
   - Executes at most **one replay step per `step(arrivals, emit)` call**: queues arrivals FIFO into active slots up to `context.max_active`, runs one decode round across active decoding requests (emitting decided batched tokens before unpacking KV caches), and then prefills at most one chunk (`128` tokens) on the head prefill request.
   - `OPTIMIZED_CONFIG`: `decode_prefill_chunk=128`, `idle_prefill_chunk=128`, `batched_decode=True`, `sdpa_math_decode=True`, `near_tie_margin=0.0`.
   - **`baseline` vs `ablation` scheduling (`engine/baseline.py` & `engine/scheduler.py`):** `ReferenceBaselineEngine` (`BASELINE_CONFIG`) and `ABLATION_CONFIG` share identical `128/128` chunked-prefill, unbatched-decode scheduling (`batched_decode=False`). Comparing both against `optimized` isolates `batched_decode=True` + `sdpa_math_decode=True` as the throughput driver (`0.4390x` Burst p95 TTFT, `0.4726x` Pressure worst gap) while showing normal T4 run-to-run variation (`0.9914x` Burst, `1.2494x` Pressure).
   - **Exactness Engineering (`sdpa_math_decode=True`):** Under default FP16 batched decode on T4, left-padded `burst_s2_r3` diverges at greedy decode step `pos=2` (`top1=11469` at `20.0625` vs `top2=5646` at `20.046875`, margin `0.015625`) and step `pos=4` (exact tie `18.828125 == 18.828125`). The hardware probe in [results/sdpa_math_verification.json](results/sdpa_math_verification.json) confirmed all three PyTorch SDPA backends (`flash`, `mem_efficient`, `math`) were globally enabled (`true`) without exposing the default dispatched kernel via `_fused_sdp_choice`; empirically, disabling reduced FP16 GEMM reduction alone (`fp32_matmul_accum=True`) still failed `burst_s2`, whereas scoping batched decode inside `torch.nn.attention.sdpa_kernel(SDPBackend.MATH)` restored `100%` bit-exact greedy parity (`0` single-request fallbacks) without sacrificing batched decode throughput.
3. **`engine/cache.py` (`can_batch_caches`, `build_batched_decode_inputs`, `unpack_batched_decode_caches`):** Packs/unpacks per-request Hugging Face `DynamicCache` tensors with explicit left-padding masks and contiguous per-request position IDs, ensuring zero cross-request KV leakage and clean cache release on completion.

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
