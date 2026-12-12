"""Exercise the event clock and the full practice loop without downloading weights."""

import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from benchmark.replay import metrics, p95, replay


class ReplayTests(unittest.TestCase):
    def test_trigger_offsets_and_metric(self):
        class FakeClock:
            ms = 0

            def read(self):
                return self.ms / 1000

            def sleep(self, seconds):
                self.ms += seconds * 1000

        clock = FakeClock()
        class Engine:
            def __init__(self):
                self.remaining = {}
                self.delivered = []

            def step(self, arrivals, emit):
                for row in arrivals:
                    assert "steady" not in row
                    self.delivered.append(row["request_id"])
                    self.remaining[row["request_id"]] = row["output_tokens"]
                for key in list(self.remaining):
                    clock.ms += 1
                    emit(key, 0)
                    self.remaining[key] -= 1
                    if self.remaining[key] == 0:
                        del self.remaining[key]

        rows = [dict(request_id=str(i), arrival_ms=0, prompt_ids=[4], output_tokens=5, steady=True)
                for i in range(4)]
        for key, offset in [("later", 40), ("immediate", 0), ("same", 0)]:
            rows.append(dict(request_id=key, arrival_ms=offset, prompt_ids=[2], output_tokens=1, steady=False))
        engine = Engine()
        trial = replay(engine, rows, pressure=True, clock=clock.read, sleep=clock.sleep)
        trigger = trial["commit_ms"]["0"][3]
        self.assertEqual(trial["scheduled_arrival_ms"]["immediate"], trigger)
        self.assertEqual(trial["scheduled_arrival_ms"]["later"], trigger + 40)
        self.assertEqual(engine.delivered[-3:], ["immediate", "same", "later"])
        self.assertGreaterEqual(trial["commit_ms"]["later"][0], trigger + 40)
        result = metrics(trial, {r["request_id"]: [0] * r["output_tokens"] for r in rows}, ["0", "1", "2", "3"])
        self.assertEqual(result["exact_fraction"], 1)
        self.assertAlmostEqual(result["p95_worst_gap_ms"], 4)
        self.assertEqual(p95(range(1, 21)), 19)

    def test_all_practice_trials_with_local_target(self):
        from benchmark.practice import experiment
        from test_engine import DeterministicTableTarget

        context = SimpleNamespace(target=DeterministicTableTarget(), device="cpu", eos_id=0, max_active=8)
        burst = [dict(request_id="a", arrival_ms=0, prompt_ids=[2] * 131, output_tokens=4)]
        pressure = [dict(request_id=str(i), arrival_ms=0, prompt_ids=[1, 2], output_tokens=5, steady=True)
                    for i in range(4)]
        pressure.append(dict(request_id="later", arrival_ms=0, prompt_ids=[3], output_tokens=1, steady=False))
        with patch("torch.cuda.synchronize"), patch("torch.cuda.reset_peak_memory_stats"), patch(
            "torch.cuda.max_memory_allocated", return_value=2**20
        ), redirect_stdout(io.StringIO()) as summary:
            result = experiment(context, {"burst": burst, "pressure": pressure}, {"gpu": "synthetic"})
        for family, rows in [("burst", burst), ("pressure", pressure)]:
            variants = result["workloads"][family]
            for variant in ("baseline", "optimized", "ablation"):
                self.assertEqual(len(variants[variant]["trials"]), 3)
                for trial in variants[variant]["trials"]:
                    self.assertEqual(trial["peak_allocated_mib"], 1)
                    self.assertEqual(trial["token_ids"], variants["baseline"]["trials"][0]["token_ids"])
                    for row in rows:
                        self.assertEqual(len(trial["commit_ms"][row["request_id"]]), row["output_tokens"])
        self.assertEqual(summary.getvalue().count("'exact_fraction': 1.0"), 6)
