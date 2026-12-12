"""Run the participant-kit practice experiment on a hosted Colab T4."""

import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from tempfile import NamedTemporaryFile

import torch
import transformers
from transformers import AutoTokenizer, Qwen2ForCausalLM

from benchmark.oracle import oracle_tokens
from benchmark.prepare_inputs import PUBLIC_DATA, TARGET, TARGET_REVISION, prepare
from benchmark.replay import metrics, replay
from submission import make_engine


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        json.dump(payload, tmp, indent=2)
        tmp.write("\n")
    Path(tmp.name).replace(path)


def experiment(
    context,
    workloads,
    environment,
    *,
    checkpoint_path: Path | None = None,
    engine_factory=make_engine,
):
    results = {"environment": environment, "workloads": {}}
    warmup = [
        dict(request_id="warm-a", arrival_ms=0, prompt_ids=[17] * 32, output_tokens=3),
        dict(request_id="warm-b", arrival_ms=0, prompt_ids=[21] * 160, output_tokens=3),
    ]
    for family, rows in workloads.items():
        expected = {r["request_id"]: oracle_tokens(context.target, r, context.device) for r in rows}
        steady = [r["request_id"] for r in rows if family == "pressure" and r["steady"]]
        variants = results["workloads"][family] = {}
        summaries = {}
        for variant in ("baseline", "optimized", "ablation"):
            trials = []
            variants[variant] = {"trials": trials}
            replay(engine_factory(context, variant), warmup)
            measurements = []
            for _ in range(3):
                engine = engine_factory(context, variant)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                trial = replay(engine, rows, pressure=bool(steady))
                trial["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
                trials.append(trial)
                if checkpoint_path is not None:
                    _write_json_atomic(checkpoint_path, results)
                measured = metrics(trial, expected, steady)
                if variant == "baseline" and measured["exact_fraction"] != 1:
                    raise RuntimeError(f"Baseline differs from independent oracle on {family}")
                measurements.append(measured)
                del engine
            summary = {k: median(m[k] for m in measurements) for k in measurements[0]}
            summary["exact_fraction"] = min(m["exact_fraction"] for m in measurements)
            summary["peak_allocated_mib"] = median(t["peak_allocated_mib"] for t in trials)
            summaries[variant] = summary
            base = summaries["baseline"]
            eligible = summary["exact_fraction"] == 1 and summary["makespan_ms"] <= 1.25 * base["makespan_ms"]
            if steady:
                eligible = eligible and summary["p95_ttft_ms"] <= 1.25 * base["p95_ttft_ms"]
            primary = "p95_worst_gap_ms" if steady else "p95_ttft_ms"
            points = 20 * min(1, base[primary] / (2 * max(0.001, summary[primary]))) if eligible else 0
            print(f"{family} {variant}: {summary}, eligible={eligible}, practice latency points={points:.2f}/20", flush=True)
    return results


def main():
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("Select one hosted Colab T4 and run benchmark/setup_t4.py first.")
    gpu = torch.cuda.get_device_name(0)
    if gpu.split()[-1] != "T4" or torch.__version__ != "2.12.0+cu126" or transformers.__version__ != "5.15.1":
        raise SystemExit("Use the kit's pinned hosted T4 environment.")
    environment = dict(gpu=gpu, torch=torch.__version__, transformers=transformers.__version__,
                       target_revision=TARGET_REVISION)
    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    workloads = prepare(json.loads(PUBLIC_DATA.read_text(encoding="utf-8")), tokenizer)
    target = Qwen2ForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=torch.float16,
                                             attn_implementation="sdpa").eval().to("cuda")
    context = SimpleNamespace(target=target, device="cuda", eos_id=tokenizer.eos_token_id, max_active=8)
    output = Path("results/practice.json")
    partial = Path("results/practice.partial.json")
    results = experiment(context, workloads, environment, checkpoint_path=partial)
    _write_json_atomic(output, results)
    if partial.exists():
        partial.unlink()
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
