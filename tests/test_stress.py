"""CPU tests for benchmark.stress trace generation, ranking, checkpointing, and held-out runs."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.optimize_t4 import run_tuning
from benchmark.stress import (
    build_stress_traces,
    diagnose_burst_s2,
    rank_screening_candidates,
    run_stress_experiment,
)
from benchmark.verify_sdpa_math import run_sdpa_math_verification
from engine.scheduler import LOAD_AWARE_CONFIG
from tests.test_engine import DeterministicTableTarget


class StressBenchmarkTests(unittest.TestCase):
    def test_load_aware_chunk_selection_tiers(self) -> None:
        self.assertEqual(LOAD_AWARE_CONFIG.select_prefill_chunk(0), 256)
        self.assertEqual(LOAD_AWARE_CONFIG.select_prefill_chunk(1), 128)
        self.assertEqual(LOAD_AWARE_CONFIG.select_prefill_chunk(2), 128)
        self.assertEqual(LOAD_AWARE_CONFIG.select_prefill_chunk(3), 64)
        self.assertEqual(LOAD_AWARE_CONFIG.select_prefill_chunk(8), 64)

    def test_trace_envelope_bounds_and_determinism(self) -> None:
        pools = [[(i % 30) + 1 for i in range(800)] for _ in range(8)]
        traces_a = build_stress_traces(pools)
        traces_b = build_stress_traces(pools)
        self.assertEqual(traces_a, traces_b)
        self.assertEqual(len(traces_a["screening"]), 4)
        self.assertEqual(len(traces_a["held_out"]), 2)

        for trace in traces_a["screening"] + traces_a["held_out"]:
            rows = trace["rows"]
            self.assertGreaterEqual(len(rows), 16)
            self.assertLessEqual(len(rows), 24)
            for row in rows:
                self.assertGreaterEqual(len(row["prompt_ids"]), 1)
                self.assertLessEqual(len(row["prompt_ids"]), 768)
                self.assertGreaterEqual(row["output_tokens"], 1)
                self.assertLessEqual(row["output_tokens"], 64)
            if trace["family"] == "pressure":
                steady_rows = [r for r in rows if r["steady"]]
                delayed_rows = [r for r in rows if not r["steady"]]
                self.assertEqual(len(steady_rows), 4)
                self.assertTrue(any(r["arrival_ms"] == 0.0 for r in delayed_rows))

    def test_rank_screening_prefers_exact_guard_passing_higher_score(self) -> None:
        records = {
            "burst_s1": {
                "family": "burst",
                "candidates": {
                    "fixed_128": {"summary": {"exact_fraction": 1.0}, "evaluation": {"eligible": True, "points": 20.0, "primary_ratio": 0.40, "makespan_ratio": 0.45}},
                    "load_aware": {"summary": {"exact_fraction": 1.0}, "evaluation": {"eligible": True, "points": 20.0, "primary_ratio": 0.35, "makespan_ratio": 0.42}},
                },
            },
            "pressure_s1": {
                "family": "pressure",
                "candidates": {
                    "fixed_128": {"summary": {"exact_fraction": 1.0}, "evaluation": {"eligible": True, "points": 18.0, "primary_ratio": 0.55, "makespan_ratio": 0.50}},
                    "load_aware": {"summary": {"exact_fraction": 1.0}, "evaluation": {"eligible": True, "points": 20.0, "primary_ratio": 0.45, "makespan_ratio": 0.48}},
                },
            },
        }
        winner, ranking = rank_screening_candidates(records, ("fixed_128", "load_aware"))
        self.assertEqual(winner, "load_aware")
        self.assertEqual(ranking[0]["candidate"], "load_aware")

    def test_end_to_end_stress_pipeline_and_checkpointing(self) -> None:
        pools = [[(i % 28) + 1 for i in range(160)] for _ in range(4)]
        traces = {
            "screening": [
                {
                    "name": "burst_s1",
                    "family": "burst",
                    "seed": 101,
                    "rows": [
                        {"request_id": "b0", "arrival_ms": 0.0, "prompt_ids": pools[0][:10], "output_tokens": 4, "steady": False},
                        {"request_id": "b1", "arrival_ms": 0.0, "prompt_ids": pools[1][:135], "output_tokens": 4, "steady": False},
                    ],
                },
                {
                    "name": "pressure_s1",
                    "family": "pressure",
                    "seed": 201,
                    "rows": [
                        {"request_id": f"s{i}", "arrival_ms": 0.0, "prompt_ids": pools[i][:8], "output_tokens": 5, "steady": True}
                        for i in range(4)
                    ]
                    + [
                        {"request_id": "p0", "arrival_ms": 0.0, "prompt_ids": pools[0][:140], "output_tokens": 3, "steady": False},
                    ],
                },
            ],
            "held_out": [
                {
                    "name": "burst_h1",
                    "family": "burst",
                    "seed": 301,
                    "rows": [
                        {"request_id": "hb0", "arrival_ms": 0.0, "prompt_ids": pools[2][:20], "output_tokens": 3, "steady": False},
                    ],
                },
                {
                    "name": "pressure_h1",
                    "family": "pressure",
                    "seed": 401,
                    "rows": [
                        {"request_id": f"hs{i}", "arrival_ms": 0.0, "prompt_ids": pools[i][:12], "output_tokens": 5, "steady": True}
                        for i in range(4)
                    ]
                    + [
                        {"request_id": "hp0", "arrival_ms": 0.0, "prompt_ids": pools[1][:130], "output_tokens": 2, "steady": False},
                    ],
                },
            ],
        }
        context = SimpleNamespace(target=DeterministicTableTarget(), device="cpu", eos_id=0, max_active=8)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "stress.partial.json"
            with patch("torch.cuda.synchronize"), patch("torch.cuda.reset_peak_memory_stats"), patch(
                "torch.cuda.max_memory_allocated", return_value=4 * 2**20
            ), redirect_stdout(io.StringIO()):
                result = run_stress_experiment(
                    context,
                    traces,
                    {"gpu": "synthetic"},
                    checkpoint_path=ckpt,
                    heldout_trials=3,
                )
            self.assertTrue(ckpt.is_file())
            saved = json.loads(ckpt.read_text(encoding="utf-8"))
            self.assertIn(result["winner"], ("fixed_128", "load_aware"))
            self.assertEqual(saved["winner"], result["winner"])
            for hname in ("burst_h1", "pressure_h1"):
                for vname in ("baseline", result["winner"]):
                    trials = result["held_out"][hname]["variants"][vname]["trials"]
                    self.assertEqual(len(trials), 3)
                    self.assertEqual(result["held_out"][hname]["variants"][vname]["summary"]["exact_fraction"], 1.0)
                    self.assertEqual(trials[0]["peak_allocated_mib"], 4.0)

    def test_diagnose_burst_s2_sweep(self) -> None:
        traces = {
            "screening": [
                {
                    "name": "burst_s2",
                    "family": "burst",
                    "seed": 102,
                    "rows": [
                        {"request_id": "burst_s2_r0", "arrival_ms": 0.0, "prompt_ids": [1, 2], "output_tokens": 4, "steady": False},
                        {"request_id": "burst_s2_r3", "arrival_ms": 0.0, "prompt_ids": [3, 4, 5], "output_tokens": 5, "steady": False},
                    ],
                }
            ],
            "held_out": [],
        }
        context = SimpleNamespace(target=DeterministicTableTarget(), device="cpu", eos_id=0, max_active=8)
        with patch("torch.cuda.synchronize"), patch("torch.cuda.reset_peak_memory_stats"), patch(
            "torch.cuda.max_memory_allocated", return_value=2 * 2**20
        ), redirect_stdout(io.StringIO()):
            report = diagnose_burst_s2(context, traces, {"gpu": "synthetic"}, margins=(0.0, 0.25))
        self.assertEqual(len(report["r3_b1_margins"]), 4)
        self.assertEqual(len(report["sweep"]), 2)
        self.assertEqual(report["sweep"][1]["summary"]["exact_fraction"], 1.0)

    def test_optimize_t4_run_tuning_smoke(self) -> None:
        burst_s2 = {
            "name": "burst_s2",
            "family": "burst",
            "seed": 102,
            "rows": [
                {"request_id": "burst_s2_r0", "arrival_ms": 0.0, "prompt_ids": [1, 2], "output_tokens": 4, "steady": False},
                {"request_id": "burst_s2_r3", "arrival_ms": 0.0, "prompt_ids": [3, 4, 5], "output_tokens": 9, "steady": False},
            ],
        }
        workloads = {
            "burst": [
                {"request_id": "b0", "arrival_ms": 0.0, "prompt_ids": [1, 2, 3], "output_tokens": 3},
            ],
            "pressure": [
                {"request_id": f"s{i}", "arrival_ms": 0.0, "prompt_ids": [i + 1, i + 2], "output_tokens": 5, "steady": True}
                for i in range(4)
            ]
            + [
                {"request_id": "p0", "arrival_ms": 0.0, "prompt_ids": [9] * 20, "output_tokens": 2, "steady": False},
            ],
        }
        context = SimpleNamespace(target=DeterministicTableTarget(), device="cpu", eos_id=0, max_active=8)
        with patch("torch.cuda.synchronize"), patch("torch.cuda.reset_peak_memory_stats"), patch(
            "torch.cuda.max_memory_allocated", return_value=3 * 2**20
        ), redirect_stdout(io.StringIO()):
            report = run_tuning(context, burst_s2, workloads, {"gpu": "synthetic"})
        self.assertEqual(len(report["r3_b1_margins"]), 8)
        self.assertTrue(report["public_candidates"])
        self.assertIsNotNone(report["best_candidate"])

    def test_verify_sdpa_math_end_to_end(self) -> None:
        pools = [[(i % 28) + 1 for i in range(160)] for _ in range(4)]
        traces = {
            "screening": [
                {
                    "name": "burst_s1",
                    "family": "burst",
                    "seed": 101,
                    "rows": [
                        {"request_id": "b0", "arrival_ms": 0.0, "prompt_ids": pools[0][:10], "output_tokens": 3, "steady": False},
                        {"request_id": "b1", "arrival_ms": 0.0, "prompt_ids": pools[1][:135], "output_tokens": 3, "steady": False},
                    ],
                },
                {
                    "name": "pressure_s1",
                    "family": "pressure",
                    "seed": 201,
                    "rows": [
                        {"request_id": f"s{i}", "arrival_ms": 0.0, "prompt_ids": pools[i][:8], "output_tokens": 4, "steady": True}
                        for i in range(4)
                    ]
                    + [
                        {"request_id": "p0", "arrival_ms": 0.0, "prompt_ids": pools[0][:140], "output_tokens": 2, "steady": False},
                    ],
                },
            ],
            "held_out": [
                {
                    "name": "burst_h1",
                    "family": "burst",
                    "seed": 301,
                    "rows": [
                        {"request_id": "hb0", "arrival_ms": 0.0, "prompt_ids": pools[2][:20], "output_tokens": 3, "steady": False},
                    ],
                }
            ],
        }
        workloads = {
            "burst": [
                {"request_id": "wb0", "arrival_ms": 0.0, "prompt_ids": pools[0][:12], "output_tokens": 3},
            ],
            "pressure": [
                {"request_id": f"s{i}", "arrival_ms": 0.0, "prompt_ids": pools[i][:8], "output_tokens": 4, "steady": True}
                for i in range(4)
            ]
            + [
                {"request_id": "wp0", "arrival_ms": 0.0, "prompt_ids": pools[1][:130], "output_tokens": 2, "steady": False},
            ],
        }
        context = SimpleNamespace(target=DeterministicTableTarget(), device="cpu", eos_id=0, max_active=8)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            stress_out = tmp / "stress_sdpa_math.json"
            practice_out = tmp / "practice_sdpa_math.json"
            with patch("torch.cuda.synchronize"), patch("torch.cuda.reset_peak_memory_stats"), patch(
                "torch.cuda.max_memory_allocated", return_value=2 * 2**20
            ), redirect_stdout(io.StringIO()):
                verdict = run_sdpa_math_verification(
                    context,
                    traces,
                    workloads,
                    {"gpu": "synthetic"},
                    stress_out=stress_out,
                    practice_out=practice_out,
                    heldout_trials=3,
                )
            self.assertTrue(stress_out.is_file())
            self.assertTrue(practice_out.is_file())
            self.assertTrue(verdict["practice"]["all_exact"])
            self.assertEqual(verdict["stress"]["screening_ranking"]["candidate"], "sdpa_math")


if __name__ == "__main__":
    unittest.main()
