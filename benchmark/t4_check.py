"""T4 smoke check, envelope exactness suite, first-divergence diagnostics, and chunk sweep."""

from __future__ import annotations

import json
from types import SimpleNamespace

import torch
import transformers
from transformers import AutoTokenizer, Qwen2ForCausalLM

from benchmark.oracle import oracle_tokens
from benchmark.prepare_inputs import PUBLIC_DATA, TARGET, TARGET_REVISION, prepare
from benchmark.replay import metrics, replay
from engine.scheduler import ChunkedBatchEngine, SchedulerConfig
from submission import make_engine


def first_divergence_report(target, req: dict, actual: list[int], expected: list[int], device: str) -> str:
    """Return a concise diagnostic for the first divergent token in a request."""
    for idx, (got, exp) in enumerate(zip(actual, expected)):
        if got != exp:
            prefix = req["prompt_ids"] + expected[:idx]
            with torch.inference_mode():
                inp = torch.tensor([prefix], dtype=torch.long, device=device)
                logits = target(input_ids=inp).logits[0, -1]
                top2 = torch.topk(logits, 2)
                margin = float((top2.values[0] - top2.values[1]).item())
            return (
                f"{req['request_id']} pos={idx}/{len(expected)} "
                f"prompt_len={len(req['prompt_ids'])} got={got} expected={exp} "
                f"top2_margin={margin:.6f}"
            )
    return f"{req['request_id']} length mismatch got={len(actual)} expected={len(expected)}"


def build_envelope_trace(tokenizer) -> list[dict]:
    """Build an adversarial trace covering edge prompt lengths, output budgets, >8 queue, and repeats."""
    base_ids = tokenizer.encode(
        "Read these notes from the materials room and continue the inventory in the same format.\n"
        "A volunteer labels a blue crate with the inspection date and returns the clipboard to the desk.",
        add_special_tokens=False,
    )

    def make_prompt(length: int, offset: int = 0) -> list[int]:
        shifted = base_ids[offset:] + base_ids[:offset]
        return (shifted * ((length + len(shifted) - 1) // len(shifted)))[:length]

    lengths = [1, 127, 128, 129, 768, 128, 129, 768, 1, 511, 513, 256]
    outputs = [1, 3, 12, 64, 8, 16, 4, 16, 64, 5, 7, 10]
    rows = []
    for idx, (plen, olen) in enumerate(zip(lengths, outputs)):
        # Include repeated prompts (idx 5 repeats idx 2's prefix/length pattern with offset=0).
        offset = 0 if idx in (1, 2, 5) else idx % len(base_ids)
        rows.append(
            {
                "request_id": f"env-{idx}",
                "arrival_ms": 0 if idx < 10 else 50,
                "prompt_ids": make_prompt(plen, offset=offset),
                "output_tokens": olen,
            }
        )
    return rows


def run_smoke_and_sweep() -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("Select one hosted Colab T4 and run benchmark/setup_t4.py first.")
    gpu = torch.cuda.get_device_name(0)
    if gpu.split()[-1] != "T4" or torch.__version__ != "2.12.0+cu126" or transformers.__version__ != "5.15.1":
        raise SystemExit(f"Unexpected environment: gpu={gpu}, torch={torch.__version__}, transformers={transformers.__version__}")

    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    workloads = prepare(json.loads(PUBLIC_DATA.read_text(encoding="utf-8")), tokenizer)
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
    warmup = [
        dict(request_id="warm-a", arrival_ms=0, prompt_ids=[17] * 32, output_tokens=3),
        dict(request_id="warm-b", arrival_ms=0, prompt_ids=[21] * 160, output_tokens=3),
    ]

    print("=== 1. Envelope exactness check ===", flush=True)
    env_rows = build_envelope_trace(tokenizer)
    env_expected = {r["request_id"]: oracle_tokens(target, r, "cuda") for r in env_rows}
    for variant in ("baseline", "ablation", "optimized"):
        replay(make_engine(context, variant), warmup)
        trial = replay(make_engine(context, variant), env_rows)
        exact = sum(trial["token_ids"][k] == v for k, v in env_expected.items())
        print(f"envelope {variant}: exact={exact}/{len(env_rows)}", flush=True)
        for row in env_rows:
            rid = row["request_id"]
            if trial["token_ids"][rid] != env_expected[rid]:
                print("  DIVERGENCE:", first_divergence_report(target, row, trial["token_ids"][rid], env_expected[rid], "cuda"), flush=True)
                break

    print("\n=== 2. Public 1-trial smoke + chunk sweep ===", flush=True)
    configs = [
        ("baseline", None),
        ("ablation(128,128)", SchedulerConfig(decode_prefill_chunk=128, idle_prefill_chunk=128, batched_decode=True)),
        ("opt(32,512)", SchedulerConfig(decode_prefill_chunk=32, idle_prefill_chunk=512, batched_decode=True)),
        ("opt(48,512)", SchedulerConfig(decode_prefill_chunk=48, idle_prefill_chunk=512, batched_decode=True)),
        ("opt(64,512)", SchedulerConfig(decode_prefill_chunk=64, idle_prefill_chunk=512, batched_decode=True)),
        ("opt(64,256)", SchedulerConfig(decode_prefill_chunk=64, idle_prefill_chunk=256, batched_decode=True)),
    ]
    for family, rows in workloads.items():
        expected = {r["request_id"]: oracle_tokens(target, r, "cuda") for r in rows}
        steady = [r["request_id"] for r in rows if family == "pressure" and r["steady"]]
        base_summary = None
        print(f"\n-- {family} --", flush=True)
        for label, cfg in configs:
            if cfg is None:
                replay(make_engine(context, "baseline"), warmup)
                trial = replay(make_engine(context, "baseline"), rows, pressure=bool(steady))
            else:
                replay(ChunkedBatchEngine(context, cfg), warmup)
                trial = replay(ChunkedBatchEngine(context, cfg), rows, pressure=bool(steady))
            m = metrics(trial, expected, steady)
            if base_summary is None:
                base_summary = m
            eligible = m["exact_fraction"] == 1.0 and m["makespan_ms"] <= 1.25 * base_summary["makespan_ms"]
            if steady:
                eligible = eligible and m["p95_ttft_ms"] <= 1.25 * base_summary["p95_ttft_ms"]
            print(f"{label:18s} | exact={m['exact_fraction']:.3f} | mk={m['makespan_ms']:.1f} | ttft_p95={m['p95_ttft_ms']:.1f} | gap_p95={m.get('p95_worst_gap_ms', 0.0):.1f} | eligible={eligible}", flush=True)
            if m["exact_fraction"] < 1.0:
                for row in rows:
                    rid = row["request_id"]
                    if trial["token_ids"][rid] != expected[rid]:
                        print("  DIVERGENCE:", first_divergence_report(target, row, trial["token_ids"][rid], expected[rid], "cuda"), flush=True)
                        break


if __name__ == "__main__":
    run_smoke_and_sweep()
