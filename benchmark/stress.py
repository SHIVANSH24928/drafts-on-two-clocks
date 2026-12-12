"""Seeded unseen-envelope screening and held-out T4 comparison experiment."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean, median
from types import SimpleNamespace
from typing import Callable

import torch
import transformers
from transformers import AutoTokenizer, Qwen2ForCausalLM

from benchmark.oracle import oracle_tokens
from benchmark.practice import _write_json_atomic
from benchmark.prepare_inputs import PUBLIC_DATA, TARGET, TARGET_REVISION
from benchmark.replay import metrics, replay
from engine.baseline import ReferenceBaselineEngine
from engine.scheduler import LOAD_AWARE_CONFIG, OPTIMIZED_CONFIG, ChunkedBatchEngine, SchedulerConfig

SCREENING_SEEDS = {
    "burst_s1": 101,
    "burst_s2": 102,
    "pressure_s1": 201,
    "pressure_s2": 202,
}

HELDOUT_SEEDS = {
    "burst_h1": 301,
    "pressure_h1": 401,
}

WARMUP_REQUESTS = [
    {"request_id": "warm-a", "arrival_ms": 0, "prompt_ids": [17] * 32, "output_tokens": 3},
    {"request_id": "warm-b", "arrival_ms": 0, "prompt_ids": [21] * 160, "output_tokens": 3},
]

BASE_FIXED_128_CONFIG = SchedulerConfig(
    decode_prefill_chunk=128,
    idle_prefill_chunk=128,
    batched_decode=True,
)

CANDIDATE_FACTORIES: dict[str, Callable[[object], object]] = {
    "baseline": lambda ctx: ReferenceBaselineEngine(ctx),
    "fixed_128": lambda ctx: ChunkedBatchEngine(ctx, OPTIMIZED_CONFIG),
    "load_aware": lambda ctx: ChunkedBatchEngine(ctx, LOAD_AWARE_CONFIG),
}


def build_prompt_pools(tokenizer) -> list[list[int]]:
    """Encode public manifest records into reusable token pools without special tokens."""
    manifest = json.loads(PUBLIC_DATA.read_text(encoding="utf-8"))
    records = manifest["records"]
    return [
        tokenizer.encode(
            manifest["common"] + "\n".join(records[i:] + records[:i]) + "\nNext entry:",
            add_special_tokens=False,
        )
        for i in range(len(records))
    ]


def _sample_prompt(rng: random.Random, pools: list[list[int]], length: int, *, shared: bool) -> list[int]:
    if shared:
        base = pools[0]
    else:
        base = pools[rng.randrange(len(pools))]
        shift = rng.randrange(len(base))
        base = base[shift:] + base[:shift]
    return (base * ((length + len(base) - 1) // len(base)))[:length]


def _generate_burst_trace(
    name: str,
    seed: int,
    pools: list[list[int]],
    num_requests: int,
    max_arrival_ms: int,
) -> dict:
    rng = random.Random(seed)
    edge_lengths = [1, 65, 127, 128, 129, 255, 513, 768]
    rows = []
    for idx in range(num_requests):
        plen = edge_lengths[idx] if idx < len(edge_lengths) else rng.choice([33, 129, 257, 384, 512, 641, 768])
        olen = 1 if idx == 0 else (64 if idx == 1 else rng.randint(4, 48))
        arrival = 0 if idx < 4 else rng.randint(0, max_arrival_ms)
        shared = idx % 4 == 0
        rows.append(
            {
                "request_id": f"{name}_r{idx}",
                "arrival_ms": float(arrival),
                "prompt_ids": _sample_prompt(rng, pools, plen, shared=shared),
                "output_tokens": olen,
                "steady": False,
            }
        )
    rows.sort(key=lambda r: r["arrival_ms"])
    return {"name": name, "family": "burst", "seed": seed, "rows": rows}


def _generate_pressure_trace(
    name: str,
    seed: int,
    pools: list[list[int]],
    num_delayed: int,
    max_offset_ms: int,
) -> dict:
    rng = random.Random(seed)
    rows = []
    for idx in range(4):
        plen = rng.choice([128, 129, 193, 257])
        olen = rng.choice([24, 36, 48, 64])
        rows.append(
            {
                "request_id": f"{name}_s{idx}",
                "arrival_ms": 0.0,
                "prompt_ids": _sample_prompt(rng, pools, plen, shared=(idx == 0)),
                "output_tokens": olen,
                "steady": True,
            }
        )
    for idx in range(num_delayed):
        # At least one delayed request must arrive at offset 0 after trigger.
        offset = 0 if idx == 0 else rng.randint(0, max_offset_ms)
        plen = 768 if idx < 2 else rng.choice([129, 257, 511, 640, 768])
        olen = rng.randint(8, 32)
        rows.append(
            {
                "request_id": f"{name}_p{idx}",
                "arrival_ms": float(offset),
                "prompt_ids": _sample_prompt(rng, pools, plen, shared=(idx % 3 == 0)),
                "output_tokens": olen,
                "steady": False,
            }
        )
    return {"name": name, "family": "pressure", "seed": seed, "rows": rows}


def build_stress_traces(pools: list[list[int]]) -> dict[str, list[dict]]:
    """Generate the 4 seeded screening traces and 2 distinct held-out traces."""
    screening = [
        _generate_burst_trace("burst_s1", SCREENING_SEEDS["burst_s1"], pools, num_requests=16, max_arrival_ms=1200),
        _generate_burst_trace("burst_s2", SCREENING_SEEDS["burst_s2"], pools, num_requests=24, max_arrival_ms=2200),
        _generate_pressure_trace("pressure_s1", SCREENING_SEEDS["pressure_s1"], pools, num_delayed=12, max_offset_ms=600),
        _generate_pressure_trace("pressure_s2", SCREENING_SEEDS["pressure_s2"], pools, num_delayed=20, max_offset_ms=1200),
    ]
    held_out = [
        _generate_burst_trace("burst_h1", HELDOUT_SEEDS["burst_h1"], pools, num_requests=20, max_arrival_ms=1800),
        _generate_pressure_trace("pressure_h1", HELDOUT_SEEDS["pressure_h1"], pools, num_delayed=14, max_offset_ms=900),
    ]
    return {"screening": screening, "held_out": held_out}


def _evaluate_candidate(
    summary: dict,
    base_summary: dict,
    family: str,
) -> dict:
    """Compute kit eligibility and normalized score (0..20) for one trace summary."""
    is_pressure = family == "pressure"
    mk_ratio = summary["makespan_ms"] / max(0.001, base_summary["makespan_ms"])
    ttft_ratio = summary["p95_ttft_ms"] / max(0.001, base_summary["p95_ttft_ms"])
    eligible = summary["exact_fraction"] == 1.0 and mk_ratio <= 1.25
    if is_pressure:
        eligible = eligible and ttft_ratio <= 1.25
    primary = "p95_worst_gap_ms" if is_pressure else "p95_ttft_ms"
    primary_ratio = summary[primary] / max(0.001, base_summary[primary])
    points = 20.0 * min(1.0, base_summary[primary] / (2.0 * max(0.001, summary[primary]))) if eligible else 0.0
    return {
        "eligible": eligible,
        "points": round(points, 4),
        "primary_metric": primary,
        "primary_ratio": round(primary_ratio, 4),
        "makespan_ratio": round(mk_ratio, 4),
        "ttft_ratio": round(ttft_ratio, 4),
    }


def _summarize_trials(trials: list[dict], expected: dict[str, list[int]], steady: list[str]) -> dict:
    per_trial = [metrics(t, expected, steady) for t in trials]
    summary = {k: median(m[k] for m in per_trial) for k in per_trial[0]}
    summary["exact_fraction"] = min(m["exact_fraction"] for m in per_trial)
    summary["peak_allocated_mib"] = median(t["peak_allocated_mib"] for t in trials)
    return summary


def rank_screening_candidates(
    screening_records: dict[str, dict],
    challengers: tuple[str, ...],
) -> tuple[str, list[dict]]:
    """Rank exact, guard-passing challengers using kit Burst + Pressure scoring."""
    rows: list[dict] = []
    for name in challengers:
        burst_pts: list[float] = []
        pressure_pts: list[float] = []
        prim_ratios: list[float] = []
        mk_ratios: list[float] = []
        all_exact = True
        all_eligible = True
        for trace_data in screening_records.values():
            cand = trace_data["candidates"][name]
            ev = cand["evaluation"]
            if cand["summary"]["exact_fraction"] != 1.0:
                all_exact = False
            if not ev["eligible"]:
                all_eligible = False
            if trace_data["family"] == "burst":
                burst_pts.append(ev["points"])
            else:
                pressure_pts.append(ev["points"])
            prim_ratios.append(ev["primary_ratio"])
            mk_ratios.append(ev["makespan_ratio"])

        burst_avg = mean(burst_pts)
        pressure_avg = mean(pressure_pts)
        total_score = (30.0 if all_exact else 0.0) + burst_avg + pressure_avg
        rows.append(
            {
                "candidate": name,
                "all_exact": all_exact,
                "all_eligible": all_eligible,
                "burst_points": round(burst_avg, 2),
                "pressure_points": round(pressure_avg, 2),
                "screening_score_70": round(total_score, 2),
                "mean_primary_ratio": round(mean(prim_ratios), 4),
                "mean_makespan_ratio": round(mean(mk_ratios), 4),
            }
        )

    rows.sort(
        key=lambda r: (
            not r["all_exact"],
            not r["all_eligible"],
            -r["screening_score_70"],
            r["mean_primary_ratio"],
            r["mean_makespan_ratio"],
        )
    )
    return rows[0]["candidate"], rows


def _run_one_replay(
    context,
    variant_name: str,
    rows: list[dict],
    *,
    pressure: bool,
    factory: Callable[[object], object] | None = None,
) -> dict:
    engine_factory = factory or CANDIDATE_FACTORIES[variant_name]
    engine = engine_factory(context)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    trial = replay(engine, rows, pressure=pressure)
    trial["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
    trial["batched_decode_tokens"] = getattr(engine, "batched_decode_tokens", 0)
    trial["fallback_count"] = getattr(engine, "fallback_count", 0)
    del engine
    return trial


def _inspect_request_margins(target, row: dict, device: str, max_positions: int = 4) -> list[dict]:
    """Run B=1 oracle decode on one request and record top-2 logits/margins."""
    prompt_ids = row["prompt_ids"]
    limit = min(max_positions, int(row["output_tokens"]))
    records: list[dict] = []
    with torch.inference_mode():
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        out = target(input_ids=input_ids, use_cache=True)
        cache = out.past_key_values
        for pos in range(limit):
            row_logits = out.logits[0, -1]
            top2_vals, top2_idx = torch.topk(row_logits, k=2)
            tok = int(torch.argmax(row_logits, dim=-1).item())
            records.append(
                {
                    "pos": pos,
                    "top1_id": int(top2_idx[0].item()),
                    "top2_id": int(top2_idx[1].item()),
                    "top1_logit": float(top2_vals[0].item()),
                    "top2_logit": float(top2_vals[1].item()),
                    "margin": float((top2_vals[0] - top2_vals[1]).item()),
                    "greedy_id": tok,
                }
            )
            if pos + 1 < limit:
                next_ids = torch.tensor([[tok]], dtype=torch.long, device=device)
                out = target(input_ids=next_ids, past_key_values=cache, use_cache=True)
                cache = out.past_key_values
    return records


def diagnose_burst_s2(
    context,
    traces_by_stage: dict[str, list[dict]],
    environment: dict,
    *,
    margins: tuple[float, ...] = (0.0, 0.05, 0.1, 0.25, 0.5, 1.0),
) -> dict:
    """Measure burst_s2_r3 near-tie margins and sweep near_tie_margin on burst_s2."""
    burst_s2 = next(t for t in traces_by_stage["screening"] if t["name"] == "burst_s2")
    rows = burst_s2["rows"]
    expected = {r["request_id"]: oracle_tokens(context.target, r, context.device) for r in rows}

    r3 = next((r for r in rows if r["request_id"] == "burst_s2_r3"), rows[0])
    r3_margins = _inspect_request_margins(context.target, r3, context.device, max_positions=4)
    print(f"[diag] {r3['request_id']} B=1 margins: {r3_margins}", flush=True)

    replay(ReferenceBaselineEngine(context), WARMUP_REQUESTS)
    base_trial = _run_one_replay(context, "baseline", rows, pressure=False)
    base_summary = _summarize_trials([base_trial], expected, [])
    if base_summary["exact_fraction"] != 1.0:
        raise RuntimeError("Baseline differs from oracle on burst_s2")
    print(
        f"[diag] baseline: exact={base_summary['exact_fraction']:.4f} "
        f"mk={base_summary['makespan_ms']:.1f} ttft={base_summary['p95_ttft_ms']:.1f} "
        f"mem={base_summary['peak_allocated_mib']:.1f}MiB",
        flush=True,
    )

    sweep: list[dict] = []
    replay(ChunkedBatchEngine(context, BASE_FIXED_128_CONFIG), WARMUP_REQUESTS)
    for margin in margins:
        cfg = replace(BASE_FIXED_128_CONFIG, near_tie_margin=margin)
        trial = _run_one_replay(
            context,
            f"fixed_128_m{margin}",
            rows,
            pressure=False,
            factory=lambda ctx, c=cfg: ChunkedBatchEngine(ctx, c),
        )
        summary = _summarize_trials([trial], expected, [])
        ev = _evaluate_candidate(summary, base_summary, "burst")
        mismatches = []
        for rid, exp_toks in expected.items():
            got_toks = trial["token_ids"].get(rid, [])
            if got_toks != exp_toks:
                pos = next(
                    (i for i, (a, b) in enumerate(zip(got_toks, exp_toks)) if a != b),
                    min(len(got_toks), len(exp_toks)),
                )
                mismatches.append(
                    {
                        "request_id": rid,
                        "pos": pos,
                        "got": got_toks[pos] if pos < len(got_toks) else None,
                        "exp": exp_toks[pos] if pos < len(exp_toks) else None,
                    }
                )
        entry = {
            "near_tie_margin": margin,
            "summary": summary,
            "evaluation": ev,
            "batched_decode_tokens": trial["batched_decode_tokens"],
            "fallback_count": trial["fallback_count"],
            "mismatches": mismatches,
        }
        sweep.append(entry)
        print(
            f"[diag] margin={margin:.2f}: exact={summary['exact_fraction']:.4f} "
            f"fb={trial['fallback_count']}/{trial['batched_decode_tokens']} "
            f"mk={summary['makespan_ms']:.1f} ttft={summary['p95_ttft_ms']:.1f} "
            f"mem={summary['peak_allocated_mib']:.1f}MiB elig={ev['eligible']} "
            f"pts={ev['points']:.2f}/20 mismatches={mismatches}",
            flush=True,
        )

    return {
        "environment": environment,
        "trace": "burst_s2",
        "r3_b1_margins": r3_margins,
        "baseline": base_summary,
        "sweep": sweep,
    }


def run_stress_experiment(
    context,
    traces_by_stage: dict[str, list[dict]],
    environment: dict,
    *,
    checkpoint_path: Path | None = None,
    heldout_trials: int = 3,
    challengers: tuple[str, ...] = ("fixed_128", "load_aware"),
    factories: dict[str, Callable[[object], object]] | None = None,
    configs_metadata: dict | None = None,
) -> dict:
    """Run screening (1 trial/candidate) and held-out (N trials for baseline + winner)."""
    active_factories = factories or CANDIDATE_FACTORIES
    default_configs = {
        "fixed_128": asdict(replace(BASE_FIXED_128_CONFIG, near_tie_margin=environment.get("near_tie_margin", 1.0))),
        "load_aware": asdict(replace(LOAD_AWARE_CONFIG, near_tie_margin=environment.get("near_tie_margin", 0.0))),
    }
    results = {
        "environment": {
            **environment,
            "screening_seeds": SCREENING_SEEDS,
            "heldout_seeds": HELDOUT_SEEDS,
            "configs": configs_metadata if configs_metadata is not None else default_configs,
        },
        "screening": {},
        "ranking": [],
        "winner": None,
        "held_out": {},
    }

    warmed: set[str] = set()

    def ensure_warmup(variant_name: str) -> None:
        if variant_name not in warmed:
            replay(active_factories[variant_name](context), WARMUP_REQUESTS)
            warmed.add(variant_name)

    for trace in traces_by_stage["screening"]:
        tname = trace["name"]
        family = trace["family"]
        rows = trace["rows"]
        steady = [r["request_id"] for r in rows if family == "pressure" and r["steady"]]
        expected = {r["request_id"]: oracle_tokens(context.target, r, context.device) for r in rows}

        trace_out = {
            "family": family,
            "seed": trace["seed"],
            "request_count": len(rows),
            "candidates": {},
        }
        results["screening"][tname] = trace_out

        base_summary = None
        for cname in ("baseline", *challengers):
            ensure_warmup(cname)
            trial = _run_one_replay(
                context,
                cname,
                rows,
                pressure=bool(steady),
                factory=active_factories[cname],
            )
            summary = _summarize_trials([trial], expected, steady)
            if cname == "baseline":
                base_summary = summary
                if summary["exact_fraction"] != 1.0:
                    raise RuntimeError(f"Baseline differs from oracle on screening trace {tname}")
            assert base_summary is not None
            evaluation = _evaluate_candidate(summary, base_summary, family)
            trace_out["candidates"][cname] = {
                "summary": summary,
                "evaluation": evaluation,
                "trials": [trial],
            }
            if checkpoint_path is not None:
                _write_json_atomic(checkpoint_path, results)
            print(
                f"[screen] {tname} {cname}: exact={summary['exact_fraction']:.2f} "
                f"mk={summary['makespan_ms']:.1f} ttft={summary['p95_ttft_ms']:.1f} "
                f"gap={summary.get('p95_worst_gap_ms', 0.0):.1f} mem={summary['peak_allocated_mib']:.1f}MiB "
                f"elig={evaluation['eligible']} pts={evaluation['points']:.2f}/20",
                flush=True,
            )

    winner, ranking = rank_screening_candidates(results["screening"], challengers)
    results["winner"] = winner
    results["ranking"] = ranking
    if checkpoint_path is not None:
        _write_json_atomic(checkpoint_path, results)
    print(f"[winner] Froze screening winner: {winner} | ranking={ranking}", flush=True)

    for trace in traces_by_stage["held_out"]:
        tname = trace["name"]
        family = trace["family"]
        rows = trace["rows"]
        steady = [r["request_id"] for r in rows if family == "pressure" and r["steady"]]
        expected = {r["request_id"]: oracle_tokens(context.target, r, context.device) for r in rows}

        trace_out = {
            "family": family,
            "seed": trace["seed"],
            "request_count": len(rows),
            "variants": {},
        }
        results["held_out"][tname] = trace_out

        base_summary = None
        for cname in ("baseline", winner):
            trials: list[dict] = []
            trace_out["variants"][cname] = {"trials": trials}
            replay(active_factories[cname](context), WARMUP_REQUESTS)
            for _ in range(heldout_trials):
                trial = _run_one_replay(
                    context,
                    cname,
                    rows,
                    pressure=bool(steady),
                    factory=active_factories[cname],
                )
                trials.append(trial)
                if checkpoint_path is not None:
                    _write_json_atomic(checkpoint_path, results)
            summary = _summarize_trials(trials, expected, steady)
            if cname == "baseline":
                base_summary = summary
                if summary["exact_fraction"] != 1.0:
                    raise RuntimeError(f"Baseline differs from oracle on held-out trace {tname}")
            assert base_summary is not None
            evaluation = _evaluate_candidate(summary, base_summary, family)
            trace_out["variants"][cname]["summary"] = summary
            trace_out["variants"][cname]["evaluation"] = evaluation
            if checkpoint_path is not None:
                _write_json_atomic(checkpoint_path, results)
            print(
                f"[held-out] {tname} {cname}: exact={summary['exact_fraction']:.2f} "
                f"mk={summary['makespan_ms']:.1f} ttft={summary['p95_ttft_ms']:.1f} "
                f"gap={summary.get('p95_worst_gap_ms', 0.0):.1f} mem={summary['peak_allocated_mib']:.1f}MiB "
                f"elig={evaluation['eligible']} pts={evaluation['points']:.2f}/20",
                flush=True,
            )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--heldout-trials", type=int, default=3)
    parser.add_argument("--near-tie-margin", type=float, default=0.0)
    parser.add_argument("--diagnose-burst-s2", action="store_true")
    args = parser.parse_args()

    out_path = args.out or (
        Path("results/burst_s2_diag.json") if args.diagnose_burst_s2 else Path("results/stress.json")
    )

    if args.near_tie_margin > 0.0:
        fixed_cfg = replace(BASE_FIXED_128_CONFIG, near_tie_margin=args.near_tie_margin)
        load_cfg = replace(LOAD_AWARE_CONFIG, near_tie_margin=args.near_tie_margin)
        CANDIDATE_FACTORIES["fixed_128"] = lambda ctx, c=fixed_cfg: ChunkedBatchEngine(ctx, c)
        CANDIDATE_FACTORIES["load_aware"] = lambda ctx, c=load_cfg: ChunkedBatchEngine(ctx, c)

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
        "near_tie_margin": args.near_tie_margin,
    }
    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    pools = build_prompt_pools(tokenizer)
    traces = build_stress_traces(pools)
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
    if args.diagnose_burst_s2:
        results = diagnose_burst_s2(context, traces, environment)
        _write_json_atomic(out_path, results)
        print(f"Wrote {out_path}")
        return

    partial = out_path.with_name(f"{out_path.stem}.partial.json")
    results = run_stress_experiment(
        context,
        traces,
        environment,
        checkpoint_path=partial,
        heldout_trials=args.heldout_trials,
    )
    _write_json_atomic(out_path, results)
    if partial.exists():
        partial.unlink()
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
