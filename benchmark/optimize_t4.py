"""Fast T4 tuning experiment for exactness-guard overhead and Pressure stall reduction."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import torch
import transformers
from transformers import AutoTokenizer, Qwen2ForCausalLM

from benchmark.oracle import oracle_tokens
from benchmark.practice import _write_json_atomic
from benchmark.prepare_inputs import PUBLIC_DATA, TARGET, TARGET_REVISION, prepare
from benchmark.replay import metrics, replay
from benchmark.stress import (
    WARMUP_REQUESTS,
    _evaluate_candidate,
    _inspect_request_margins,
    build_prompt_pools,
    build_stress_traces,
)
from engine.baseline import ReferenceBaselineEngine
from engine.scheduler import ChunkedBatchEngine, SchedulerConfig


def build_tune_candidates() -> list[tuple[str, SchedulerConfig]]:
    """Return candidate configurations probing precision flags, margins, and chunking."""
    return [
        ("fp32acc_m0.0", SchedulerConfig(128, 128, True, fp32_matmul_accum=True)),
        ("fp32acc_m0.25", SchedulerConfig(128, 128, True, near_tie_margin=0.25, fp32_matmul_accum=True)),
        ("fp32acc_m0.5", SchedulerConfig(128, 128, True, near_tie_margin=0.5, fp32_matmul_accum=True)),
        ("sdpa_math_m0.0", SchedulerConfig(128, 128, True, sdpa_math_decode=True)),
        ("sdpa_math_m0.25", SchedulerConfig(128, 128, True, near_tie_margin=0.25, sdpa_math_decode=True)),
        ("fp16_m0.7", SchedulerConfig(128, 128, True, near_tie_margin=0.7)),
        ("fp16_m1.0_base", SchedulerConfig(128, 128, True, near_tie_margin=1.0)),
        (
            "fp16_m1.0_skip_h64",
            SchedulerConfig(
                128,
                128,
                True,
                heavy_decode_prefill_chunk=64,
                heavy_decode_threshold=4,
                near_tie_margin=1.0,
                skip_prefill_on_fallback=True,
            ),
        ),
    ]


def _run_trial(context, engine_factory, rows: list[dict], expected: dict[str, list[int]], steady: list[str]) -> tuple[dict, dict, dict]:
    engine = engine_factory(context)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    trial = replay(engine, rows, pressure=bool(steady))
    mem_mib = torch.cuda.max_memory_allocated() / 2**20
    m = metrics(trial, expected, steady)
    m["peak_allocated_mib"] = mem_mib
    telemetry = {
        "batched_decode_tokens": getattr(engine, "batched_decode_tokens", 0),
        "fallback_count": getattr(engine, "fallback_count", 0),
        "skipped_prefills": getattr(engine, "skipped_prefills", 0),
    }
    del engine
    return m, telemetry, trial


def run_tuning(context, burst_s2_trace: dict, workloads: dict[str, list[dict]], environment: dict) -> dict:
    """Screen candidates on burst_s2 exactness, then benchmark exact winners on public workloads."""
    s2_rows = burst_s2_trace["rows"]
    s2_expected = {r["request_id"]: oracle_tokens(context.target, r, context.device) for r in s2_rows}
    r3 = next((r for r in s2_rows if r["request_id"] == "burst_s2_r3"), s2_rows[0])
    r3_margins = _inspect_request_margins(context.target, r3, context.device, max_positions=8)
    print(f"[tune] burst_s2_r3 B=1 margins[0..7]: {r3_margins}", flush=True)

    replay(ReferenceBaselineEngine(context), WARMUP_REQUESTS)
    s2_base_m, _, _ = _run_trial(context, ReferenceBaselineEngine, s2_rows, s2_expected, [])

    pub_expected: dict[str, dict[str, list[int]]] = {}
    pub_steady: dict[str, list[str]] = {}
    pub_base: dict[str, dict] = {}
    for family, rows in workloads.items():
        pub_expected[family] = {r["request_id"]: oracle_tokens(context.target, r, context.device) for r in rows}
        pub_steady[family] = [r["request_id"] for r in rows if family == "pressure" and r["steady"]]
        pub_base[family], _, _ = _run_trial(
            context, ReferenceBaselineEngine, rows, pub_expected[family], pub_steady[family]
        )
        print(f"[tune] public baseline {family}: {pub_base[family]}", flush=True)

    candidates = build_tune_candidates()
    replay(ChunkedBatchEngine(context, candidates[0][1]), WARMUP_REQUESTS)

    burst_s2_results: list[dict] = []
    exact_configs: list[tuple[str, SchedulerConfig]] = []
    for name, cfg in candidates:
        m, tel, trial = _run_trial(
            context,
            lambda ctx, c=cfg: ChunkedBatchEngine(ctx, c),
            s2_rows,
            s2_expected,
            [],
        )
        ev = _evaluate_candidate(m, s2_base_m, "burst")
        mismatches = [
            rid
            for rid, exp in s2_expected.items()
            if trial["token_ids"].get(rid, []) != exp
        ]
        burst_s2_results.append(
            {
                "name": name,
                "config": asdict(cfg),
                "summary": m,
                "evaluation": ev,
                "telemetry": tel,
                "mismatches": mismatches,
            }
        )
        print(
            f"[tune:s2] {name:18s} exact={m['exact_fraction']:.4f} "
            f"fb={tel['fallback_count']}/{tel['batched_decode_tokens']} "
            f"mk={m['makespan_ms']:.1f} ttft={m['p95_ttft_ms']:.1f} pts={ev['points']:.2f} "
            f"mismatches={mismatches[:3]}",
            flush=True,
        )
        if m["exact_fraction"] == 1.0:
            exact_configs.append((name, cfg))

    # Prioritize fastest exact candidates by burst_s2 p95_ttft_ms + always test skip/heavy_chunk variants.
    by_ttft = sorted(
        [r for r in burst_s2_results if r["summary"]["exact_fraction"] == 1.0],
        key=lambda r: r["summary"]["p95_ttft_ms"],
    )
    selected_names = [r["name"] for r in by_ttft[:4]]
    cfg_map = dict(exact_configs)
    bench_list: list[tuple[str, SchedulerConfig]] = [(n, cfg_map[n]) for n in selected_names]
    if by_ttft:
        best_fast_cfg = cfg_map[by_ttft[0]["name"]]
        if not best_fast_cfg.skip_prefill_on_fallback or best_fast_cfg.heavy_decode_prefill_chunk is None:
            bench_list.append(
                (
                    f"{by_ttft[0]['name']}_skip_h64",
                    replace(
                        best_fast_cfg,
                        heavy_decode_prefill_chunk=64,
                        heavy_decode_threshold=4,
                        skip_prefill_on_fallback=True,
                    ),
                )
            )
    if "fp16_m1.0_skip_h64" in cfg_map and "fp16_m1.0_skip_h64" not in [n for n, _ in bench_list]:
        bench_list.append(("fp16_m1.0_skip_h64", cfg_map["fp16_m1.0_skip_h64"]))

    public_results: list[dict] = []
    for name, cfg in bench_list:
        entry: dict = {"name": name, "config": asdict(cfg), "workloads": {}}
        replay(ChunkedBatchEngine(context, cfg), WARMUP_REQUESTS)
        total_pts = 30.0
        all_exact = True
        for family, rows in workloads.items():
            m, tel, _ = _run_trial(
                context,
                lambda ctx, c=cfg: ChunkedBatchEngine(ctx, c),
                rows,
                pub_expected[family],
                pub_steady[family],
            )
            ev = _evaluate_candidate(m, pub_base[family], family)
            entry["workloads"][family] = {"summary": m, "evaluation": ev, "telemetry": tel}
            total_pts += ev["points"]
            if m["exact_fraction"] != 1.0:
                all_exact = False
        entry["projected_score_70"] = round(total_pts if all_exact else 0.0, 2)
        public_results.append(entry)
        b = entry["workloads"]["burst"]
        p = entry["workloads"]["pressure"]
        print(
            f"[tune:pub] {name:24s} score={entry['projected_score_70']:.2f}/70 | "
            f"burst: ttft={b['summary']['p95_ttft_ms']:.1f} ({b['evaluation']['points']:.2f}/20) | "
            f"pressure: gap={p['summary']['p95_worst_gap_ms']:.1f} ({p['evaluation']['points']:.2f}/20) "
            f"fb={p['telemetry']['fallback_count']} skip={p['telemetry']['skipped_prefills']}",
            flush=True,
        )

    public_results.sort(key=lambda r: (-r["projected_score_70"], r["workloads"]["pressure"]["summary"]["p95_worst_gap_ms"]))
    return {
        "environment": environment,
        "r3_b1_margins": r3_margins,
        "burst_s2_base": s2_base_m,
        "burst_s2_sweep": burst_s2_results,
        "public_baseline": pub_base,
        "public_candidates": public_results,
        "best_candidate": public_results[0]["name"] if public_results else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/t4_tune.json"))
    args = parser.parse_args()

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("Select one hosted Colab T4 and run benchmark/setup_t4.py first.")
    gpu = torch.cuda.get_device_name(0)
    if gpu.split()[-1] != "T4" or torch.__version__ != "2.12.0+cu126" or transformers.__version__ != "5.15.1":
        raise SystemExit("Use the kit's pinned hosted T4 environment.")

    environment = {
        "gpu": gpu,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "target_revision": TARGET_REVISION,
    }
    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    workloads = prepare(json.loads(PUBLIC_DATA.read_text(encoding="utf-8")), tokenizer)
    pools = build_prompt_pools(tokenizer)
    burst_s2 = next(t for t in build_stress_traces(pools)["screening"] if t["name"] == "burst_s2")

    target = (
        Qwen2ForCausalLM.from_pretrained(
            TARGET,
            revision=TARGET_REVISION,
            dtype=torch.float16,
            attn_implementation="sdpa",
        )
        .eval()
        .to("cuda")
    )
    context = SimpleNamespace(
        target=target,
        device="cuda",
        eos_id=tokenizer.eos_token_id,
        max_active=8,
    )
    results = run_tuning(context, burst_s2, workloads, environment)
    _write_json_atomic(args.out, results)
    print(f"Wrote {args.out} | best={results['best_candidate']}", flush=True)


if __name__ == "__main__":
    main()
