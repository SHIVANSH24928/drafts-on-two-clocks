"""Full T4 verification for sdpa_math_decode=True without promoting submission.py."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch
import transformers
from transformers import AutoTokenizer, Qwen2ForCausalLM

from benchmark.practice import _write_json_atomic, experiment as run_practice_experiment
from benchmark.prepare_inputs import PUBLIC_DATA, TARGET, TARGET_REVISION, prepare
from benchmark.replay import metrics
from benchmark.stress import (
    _evaluate_candidate,
    build_prompt_pools,
    build_stress_traces,
    run_stress_experiment,
)
from engine.baseline import ReferenceBaselineEngine
from engine.scheduler import ChunkedBatchEngine, SchedulerConfig
from submission import make_engine

SDPA_MATH_CONFIG = SchedulerConfig(
    decode_prefill_chunk=128,
    idle_prefill_chunk=128,
    batched_decode=True,
    near_tie_margin=0.0,
    sdpa_math_decode=True,
)


def probe_sdpa_kernels(device: str) -> dict:
    """Probe which SDPA backend PyTorch selects for B=1 unmasked vs B=2 masked decode."""
    info: dict[str, object] = {}
    if not torch.cuda.is_available() or device == "cpu":
        return {"device": device, "note": "CUDA unavailable; kernel probe skipped"}
    try:
        dtype = torch.float16
        q1 = torch.randn((1, 12, 1, 128), device=device, dtype=dtype)
        k1 = torch.randn((1, 12, 129, 128), device=device, dtype=dtype)
        v1 = torch.randn((1, 12, 129, 128), device=device, dtype=dtype)
        q2 = torch.randn((2, 12, 1, 128), device=device, dtype=dtype)
        k2 = torch.randn((2, 12, 129, 128), device=device, dtype=dtype)
        v2 = torch.randn((2, 12, 129, 128), device=device, dtype=dtype)
        mask2 = torch.zeros((2, 1, 1, 129), device=device, dtype=dtype)
        mask2[0, :, :, :10] = float("-inf")
        choice_fn = getattr(torch.backends.cuda, "_fused_sdp_choice", None) or getattr(
            torch._C, "_fused_sdp_choice", None
        )
        if choice_fn is not None:
            info["b1_unmasked_choice"] = int(choice_fn(q1, k1, v1, None, 0.0, False))
            info["b2_masked_choice"] = int(choice_fn(q2, k2, v2, mask2, 0.0, False))
        info["flash_enabled"] = bool(torch.backends.cuda.flash_sdp_enabled())
        info["mem_efficient_enabled"] = bool(torch.backends.cuda.mem_efficient_sdp_enabled())
        info["math_enabled"] = bool(torch.backends.cuda.math_sdp_enabled())
    except Exception as exc:  # pragma: no cover - best-effort hardware telemetry
        info["probe_error"] = str(exc)
    return info


def summarize_practice(practice_raw: dict) -> dict:
    """Compute baseline/optimized/ablation medians and latency points from practice JSON."""
    workloads_out: dict[str, dict] = {}
    total_pts = 30.0
    all_exact = True
    all_eligible = True

    for family in ("burst", "pressure"):
        expected = practice_raw["workloads"][family]["baseline"]["trials"][0]["token_ids"]
        steady = [k for k in expected if k.startswith("s")] if family == "pressure" else []
        summaries: dict[str, dict] = {}
        fam_out: dict[str, dict] = {}
        for variant in ("baseline", "ablation", "optimized"):
            trials = practice_raw["workloads"][family][variant]["trials"]
            ms = [metrics(t, expected, steady) for t in trials]
            s = {k: median(m[k] for m in ms) for k in ms[0]}
            s["exact_fraction"] = min(m["exact_fraction"] for m in ms)
            s["peak_allocated_mib"] = median(t["peak_allocated_mib"] for t in trials)
            summaries[variant] = s
            ev = _evaluate_candidate(s, summaries["baseline"], family)
            fam_out[variant] = {"summary": s, "evaluation": ev}
        opt = fam_out["optimized"]
        if opt["summary"]["exact_fraction"] != 1.0:
            all_exact = False
        if not opt["evaluation"]["eligible"]:
            all_eligible = False
        total_pts += opt["evaluation"]["points"]
        workloads_out[family] = fam_out

    return {
        "all_exact": all_exact,
        "all_eligible": all_eligible,
        "practice_score_70": round(total_pts if all_exact else 0.0, 2),
        "workloads": workloads_out,
    }


def run_sdpa_math_verification(
    context,
    traces: dict[str, list[dict]],
    workloads: dict[str, list[dict]],
    environment: dict,
    *,
    stress_out: Path,
    practice_out: Path,
    heldout_trials: int = 3,
) -> dict:
    """Verify SDPA_MATH_CONFIG across all 6 stress traces and 3 public practice trials."""
    kernel_probe = probe_sdpa_kernels(context.device)
    print(f"[verify] SDPA kernel probe: {kernel_probe}", flush=True)

    factories = {
        "baseline": lambda ctx: ReferenceBaselineEngine(ctx),
        "sdpa_math": lambda ctx: ChunkedBatchEngine(ctx, SDPA_MATH_CONFIG),
    }
    stress_partial = stress_out.with_name(f"{stress_out.stem}.partial.json")
    stress_results = run_stress_experiment(
        context,
        traces,
        environment,
        checkpoint_path=stress_partial,
        heldout_trials=heldout_trials,
        challengers=("sdpa_math",),
        factories=factories,
        configs_metadata={"sdpa_math": asdict(SDPA_MATH_CONFIG)},
    )
    _write_json_atomic(stress_out, stress_results)
    if stress_partial.exists():
        stress_partial.unlink()

    def practice_factory(ctx, variant: str):
        if variant == "optimized":
            return ChunkedBatchEngine(ctx, SDPA_MATH_CONFIG)
        return make_engine(ctx, variant)  # type: ignore[arg-type]

    practice_partial = practice_out.with_name(f"{practice_out.stem}.partial.json")
    practice_results = run_practice_experiment(
        context,
        workloads,
        environment,
        checkpoint_path=practice_partial,
        engine_factory=practice_factory,
    )
    _write_json_atomic(practice_out, practice_results)
    if practice_partial.exists():
        practice_partial.unlink()

    stress_ranking = stress_results["ranking"][0]
    heldout_exact = all(
        trace["variants"]["sdpa_math"]["summary"]["exact_fraction"] == 1.0
        for trace in stress_results["held_out"].values()
    )
    heldout_eligible = all(
        trace["variants"]["sdpa_math"]["evaluation"]["eligible"]
        for trace in stress_results["held_out"].values()
    )
    practice_summary = summarize_practice(practice_results)

    ready_to_promote = (
        stress_ranking["all_exact"]
        and stress_ranking["all_eligible"]
        and heldout_exact
        and heldout_eligible
        and practice_summary["all_exact"]
        and practice_summary["all_eligible"]
    )
    verdict = {
        "environment": environment,
        "config": asdict(SDPA_MATH_CONFIG),
        "kernel_probe": kernel_probe,
        "stress": {
            "screening_ranking": stress_ranking,
            "held_out": {
                k: {
                    "summary": v["variants"]["sdpa_math"]["summary"],
                    "evaluation": v["variants"]["sdpa_math"]["evaluation"],
                }
                for k, v in stress_results["held_out"].items()
            },
            "heldout_exact": heldout_exact,
            "heldout_eligible": heldout_eligible,
        },
        "practice": practice_summary,
        "ready_to_promote": ready_to_promote,
    }
    print(
        f"[verify] VERDICT ready_to_promote={ready_to_promote} | "
        f"stress_exact={stress_ranking['all_exact'] and heldout_exact} | "
        f"practice_score={practice_summary['practice_score_70']:.2f}/70",
        flush=True,
    )
    return verdict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stress-out", type=Path, default=Path("results/stress_sdpa_math.json"))
    parser.add_argument("--practice-out", type=Path, default=Path("results/practice_sdpa_math.json"))
    parser.add_argument("--summary-out", type=Path, default=Path("results/sdpa_math_verification.json"))
    parser.add_argument("--heldout-trials", type=int, default=3)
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
        "sdpa_math_decode": True,
    }
    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    workloads = prepare(json.loads(PUBLIC_DATA.read_text(encoding="utf-8")), tokenizer)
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
    verdict = run_sdpa_math_verification(
        context,
        traces,
        workloads,
        environment,
        stress_out=args.stress_out,
        practice_out=args.practice_out,
        heldout_trials=args.heldout_trials,
    )
    _write_json_atomic(args.summary_out, verdict)
    print(f"Wrote {args.summary_out}", flush=True)


if __name__ == "__main__":
    main()
