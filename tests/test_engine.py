"""Contract and exact-output tests for ReferenceBaselineEngine and ChunkedBatchEngine."""

from __future__ import annotations

import sys
import unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.scheduler import ChunkedBatchEngine, SchedulerConfig
from submission import make_engine
from tests.test_canary import run_canary


class DeterministicTableTarget:
    """Stateless mock target whose next token depends deterministically on sequence length and last token."""

    def __init__(self, vocab_size: int = 32, eos_id: int = 0) -> None:
        self.vocab_size = vocab_size
        self.eos_id = eos_id
        self.calls: list[int] = []

    def __call__(self, input_ids: torch.Tensor, past_key_values=None, **kwargs) -> SimpleNamespace:
        batch, seq_len = input_ids.shape
        self.calls.append(batch)
        prev_len = 0 if past_key_values is None else int(past_key_values)
        logits = torch.zeros((batch, seq_len, self.vocab_size), dtype=torch.float32)
        for b in range(batch):
            last_tok = int(input_ids[b, -1].item())
            pos = prev_len + seq_len
            # Trigger EOS occasionally (pos % 3 == 0) and ties occasionally (pos % 5 == 0).
            if pos % 3 == 0:
                logits[b, -1, self.eos_id] = 10.0
            elif pos % 5 == 0:
                logits[b, -1, 4] = 9.0
                logits[b, -1, 11] = 9.0
            else:
                target_tok = (last_tok * 7 + pos * 3 + 1) % self.vocab_size
                logits[b, -1, target_tok] = 10.0
        return SimpleNamespace(logits=logits, past_key_values=prev_len + seq_len)


def run_single_request_oracle(target, req: dict, chunk_size: int = 128) -> list[int]:
    """Independent single-request greedy oracle."""
    prompt = list(req["prompt_ids"])
    cache = None
    pos = 0
    tokens: list[int] = []
    with torch.inference_mode():
        while pos < len(prompt):
            chunk = prompt[pos : min(pos + chunk_size, len(prompt))]
            inp = torch.tensor([chunk], dtype=torch.long)
            kwargs = {"use_cache": True}
            if cache is not None:
                kwargs["past_key_values"] = cache
            out = target(input_ids=inp, **kwargs)
            cache = out.past_key_values
            pos += len(chunk)
        first = int(torch.argmax(out.logits[0, -1], dim=-1).item())
        tokens.append(first)
        last = first
        while len(tokens) < req["output_tokens"]:
            inp = torch.tensor([[last]], dtype=torch.long)
            out = target(input_ids=inp, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            nxt = int(torch.argmax(out.logits[0, -1], dim=-1).item())
            tokens.append(nxt)
            last = nxt
    return tokens


class EngineContractTests(unittest.TestCase):
    def test_adapter_canary_all_variants(self) -> None:
        for variant in ("baseline", "ablation", "optimized"):
            self.assertEqual(run_canary(variant), [5, 2, 0, 7])

    def test_empty_arrivals_eos_ties_and_queuing_over_max_active(self) -> None:
        requests = [
            {
                "request_id": f"r{i}",
                "arrival_ms": 0.0,
                "prompt_ids": list(range(1, 3 + (i % 4) * 40)),
                "output_tokens": 1 if i == 0 else (7 + (i % 5)),
            }
            for i in range(12)
        ]

        oracle_target = DeterministicTableTarget()
        expected = {
            r["request_id"]: run_single_request_oracle(oracle_target, r)
            for r in requests
        }

        for variant in ("baseline", "ablation", "optimized"):
            target = DeterministicTableTarget()
            ctx = SimpleNamespace(target=target, device="cpu", eos_id=0, max_active=8)
            engine = make_engine(ctx, variant)  # type: ignore[arg-type]

            emitted: dict[str, list[int]] = defaultdict(list)
            steps = 0

            def emit(req_id: str, tok: int) -> None:
                self.assertIs(type(tok), int)
                emitted[req_id].append(tok)

            # Deliver first 10 at step 0 (> max_active=8), then empty steps, then last 2.
            engine.step(requests[:10], emit)
            steps += 1
            for _ in range(5):
                engine.step([], emit)
                steps += 1
            engine.step(requests[10:], emit)
            steps += 1

            while any(len(emitted[r["request_id"]]) < r["output_tokens"] for r in requests):
                per_step_before = {k: len(v) for k, v in emitted.items()}
                engine.step([], emit)
                for r in requests:
                    delta = len(emitted[r["request_id"]]) - per_step_before.get(r["request_id"], 0)
                    self.assertLessEqual(delta, 8)
                steps += 1
                self.assertLess(steps, 500)

            for r in requests:
                self.assertEqual(emitted[r["request_id"]], expected[r["request_id"]])
                self.assertEqual(len(emitted[r["request_id"]]), r["output_tokens"])

    def test_tiny_qwen2_batched_decode_matches_oracle(self) -> None:
        from transformers import Qwen2Config, Qwen2ForCausalLM

        torch.manual_seed(42)
        cfg = Qwen2Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        model = Qwen2ForCausalLM(cfg).eval()

        requests = [
            {"request_id": "q0", "arrival_ms": 0.0, "prompt_ids": [1], "output_tokens": 6},
            {"request_id": "q1", "arrival_ms": 0.0, "prompt_ids": [(i % 63) + 1 for i in range(17)], "output_tokens": 5},
            {"request_id": "q2", "arrival_ms": 0.0, "prompt_ids": [(i * 3 % 63) + 1 for i in range(130)], "output_tokens": 4},
            {"request_id": "q3", "arrival_ms": 0.0, "prompt_ids": [(i * 5 % 63) + 1 for i in range(260)], "output_tokens": 3},
        ]
        oracle = {r["request_id"]: run_single_request_oracle(model, r) for r in requests}

        for variant in ("baseline", "ablation", "optimized"):
            ctx = SimpleNamespace(target=model, device="cpu", eos_id=0, max_active=8)
            engine = make_engine(ctx, variant)  # type: ignore[arg-type]
            emitted: dict[str, list[int]] = defaultdict(list)

            def emit(req_id: str, tok: int) -> None:
                emitted[req_id].append(tok)

            engine.step(requests[:2], emit)
            engine.step([], emit)
            engine.step(requests[2:], emit)
            for _ in range(100):
                if all(len(emitted[r["request_id"]]) == r["output_tokens"] for r in requests):
                    break
                engine.step([], emit)

            for r in requests:
                self.assertEqual(
                    emitted[r["request_id"]],
                    oracle[r["request_id"]],
                    f"Mismatch in variant={variant} req={r['request_id']}",
                )

    def test_near_tie_batched_decode_falls_back_to_single_request(self) -> None:
        from transformers import DynamicCache

        class NearTieMockTarget:
            def __call__(self, input_ids: torch.Tensor, past_key_values=None, **kwargs) -> SimpleNamespace:
                batch, seq_len = input_ids.shape
                prev_len = 0 if past_key_values is None else past_key_values.get_seq_length()
                logits = torch.zeros((batch, seq_len, 16), dtype=torch.float32)
                if batch > 1:
                    # Simulate a batched FP16 numerical perturbation flipping a near-tie.
                    logits[:, -1, 7] = 9.05
                    logits[:, -1, 3] = 9.00
                else:
                    logits[:, -1, 3] = 9.10
                    logits[:, -1, 7] = 8.95

                new_cache = DynamicCache()
                total_len = prev_len + seq_len
                k = torch.ones((batch, 1, total_len, 4), dtype=torch.float32)
                v = torch.ones((batch, 1, total_len, 4), dtype=torch.float32)
                new_cache.update(k, v, 0)
                return SimpleNamespace(logits=logits, past_key_values=new_cache)

        target = NearTieMockTarget()
        requests = [
            {"request_id": "a", "arrival_ms": 0.0, "prompt_ids": [1, 2], "output_tokens": 3},
            {"request_id": "b", "arrival_ms": 0.0, "prompt_ids": [4, 5], "output_tokens": 3},
        ]
        oracle = {r["request_id"]: run_single_request_oracle(target, r) for r in requests}

        def run_with_margin(margin: float) -> tuple[dict[str, list[int]], int]:
            ctx = SimpleNamespace(target=target, device="cpu", eos_id=0, max_active=8)
            cfg = SchedulerConfig(decode_prefill_chunk=128, idle_prefill_chunk=128, batched_decode=True, near_tie_margin=margin)
            engine = ChunkedBatchEngine(ctx, cfg)
            emitted: dict[str, list[int]] = defaultdict(list)
            engine.step(requests, lambda rid, tok: emitted[rid].append(tok))
            for _ in range(10):
                if all(len(emitted[r["request_id"]]) == r["output_tokens"] for r in requests):
                    break
                engine.step([], lambda rid, tok: emitted[rid].append(tok))
            return dict(emitted), engine.fallback_count

        no_guard_tokens, no_guard_fb = run_with_margin(0.0)
        self.assertEqual(no_guard_fb, 0)
        self.assertEqual(no_guard_tokens["a"], [3, 3, 7])

        guarded_tokens, guarded_fb = run_with_margin(0.25)
        self.assertGreater(guarded_fb, 0)
        self.assertEqual(guarded_tokens, oracle)

    def test_skip_prefill_on_fallback_avoids_starvation(self) -> None:
        from transformers import DynamicCache

        class AlwaysNearTieTarget:
            def __call__(self, input_ids: torch.Tensor, past_key_values=None, **kwargs) -> SimpleNamespace:
                batch, seq_len = input_ids.shape
                prev_len = 0 if past_key_values is None else past_key_values.get_seq_length()
                logits = torch.zeros((batch, seq_len, 16), dtype=torch.float32)
                logits[:, -1, 5] = 9.02
                logits[:, -1, 6] = 9.00
                new_cache = DynamicCache()
                total_len = prev_len + seq_len
                k = torch.ones((batch, 1, total_len, 4), dtype=torch.float32)
                v = torch.ones((batch, 1, total_len, 4), dtype=torch.float32)
                new_cache.update(k, v, 0)
                return SimpleNamespace(logits=logits, past_key_values=new_cache)

        target = AlwaysNearTieTarget()
        requests = [
            {"request_id": "d0", "arrival_ms": 0.0, "prompt_ids": [1, 2], "output_tokens": 5},
            {"request_id": "d1", "arrival_ms": 0.0, "prompt_ids": [3, 4], "output_tokens": 5},
            {"request_id": "p0", "arrival_ms": 0.0, "prompt_ids": [7] * 30, "output_tokens": 3},
        ]
        oracle = {r["request_id"]: run_single_request_oracle(target, r) for r in requests}
        ctx = SimpleNamespace(target=target, device="cpu", eos_id=0, max_active=8)
        cfg = SchedulerConfig(
            decode_prefill_chunk=10,
            idle_prefill_chunk=10,
            batched_decode=True,
            near_tie_margin=0.5,
            skip_prefill_on_fallback=True,
        )
        engine = ChunkedBatchEngine(ctx, cfg)
        emitted: dict[str, list[int]] = defaultdict(list)
        engine.step(requests, lambda rid, tok: emitted[rid].append(tok))
        for _ in range(30):
            if all(len(emitted[r["request_id"]]) == r["output_tokens"] for r in requests):
                break
            engine.step([], lambda rid, tok: emitted[rid].append(tok))
        self.assertGreater(engine.skipped_prefills, 0)
        self.assertEqual(dict(emitted), oracle)

    def test_optimized_config_uses_sdpa_math_decode(self) -> None:
        from transformers import DynamicCache

        class DynamicCacheTarget:
            def __call__(
                self,
                input_ids: torch.Tensor,
                past_key_values=None,
                attention_mask=None,
                **kwargs,
            ) -> SimpleNamespace:
                batch, seq_len = input_ids.shape
                prev_len = 0 if past_key_values is None else past_key_values.get_seq_length()
                logits = torch.zeros((batch, seq_len, 16), dtype=torch.float32)
                for b in range(batch):
                    eff_len = (
                        int(attention_mask[b].sum().item())
                        if attention_mask is not None
                        else prev_len + seq_len
                    )
                    tok = (int(input_ids[b, -1].item()) * 3 + eff_len) % 15 + 1
                    logits[b, -1, tok] = 10.0
                new_cache = DynamicCache()
                total_len = prev_len + seq_len
                k = torch.ones((batch, 1, total_len, 4), dtype=torch.float32)
                v = torch.ones((batch, 1, total_len, 4), dtype=torch.float32)
                new_cache.update(k, v, 0)
                return SimpleNamespace(logits=logits, past_key_values=new_cache)

        target = DynamicCacheTarget()
        ctx = SimpleNamespace(target=target, device="cpu", eos_id=0, max_active=8)
        engine = make_engine(ctx, "optimized")
        self.assertTrue(engine._config.sdpa_math_decode)
        self.assertEqual(engine._config.near_tie_margin, 0.0)
        self.assertTrue(engine._config.batched_decode)
        self.assertEqual(engine._config.decode_prefill_chunk, 128)
        self.assertEqual(engine._config.idle_prefill_chunk, 128)

        requests = [
            {"request_id": "m0", "arrival_ms": 0.0, "prompt_ids": [1, 2, 3, 4], "output_tokens": 5},
            {"request_id": "m1", "arrival_ms": 0.0, "prompt_ids": [5, 6, 7], "output_tokens": 5},
        ]
        oracle = {r["request_id"]: run_single_request_oracle(target, r) for r in requests}
        emitted: dict[str, list[int]] = defaultdict(list)
        engine.step(requests, lambda rid, tok: emitted[rid].append(tok))
        for _ in range(15):
            if all(len(emitted[r["request_id"]]) == r["output_tokens"] for r in requests):
                break
            engine.step([], lambda rid, tok: emitted[rid].append(tok))
        self.assertEqual(engine.fallback_count, 0)
        self.assertGreater(engine.batched_decode_tokens, 0)
        self.assertEqual(dict(emitted), oracle)

    def test_batched_decode_emits_before_unpacking_caches(self) -> None:
        from unittest.mock import patch
        from transformers import DynamicCache

        events: list[str] = []

        class DynamicCacheTarget:
            def __call__(
                self,
                input_ids: torch.Tensor,
                past_key_values=None,
                attention_mask=None,
                **kwargs,
            ) -> SimpleNamespace:
                batch, seq_len = input_ids.shape
                prev_len = 0 if past_key_values is None else past_key_values.get_seq_length()
                logits = torch.zeros((batch, seq_len, 16), dtype=torch.float32)
                for b in range(batch):
                    eff_len = (
                        int(attention_mask[b].sum().item())
                        if attention_mask is not None
                        else prev_len + seq_len
                    )
                    tok = (int(input_ids[b, -1].item()) * 3 + eff_len) % 15 + 1
                    logits[b, -1, tok] = 10.0
                new_cache = DynamicCache()
                total_len = prev_len + seq_len
                k = torch.ones((batch, 1, total_len, 4), dtype=torch.float32)
                v = torch.ones((batch, 1, total_len, 4), dtype=torch.float32)
                new_cache.update(k, v, 0)
                return SimpleNamespace(logits=logits, past_key_values=new_cache)

        import engine.scheduler as sched_mod

        orig_unpack = sched_mod.unpack_batched_decode_caches

        def wrapped_unpack(cache, seq_lens):
            events.append("unpack")
            return orig_unpack(cache, seq_lens)

        target = DynamicCacheTarget()
        ctx = SimpleNamespace(target=target, device="cpu", eos_id=0, max_active=8)
        engine = make_engine(ctx, "optimized")
        requests = [
            {"request_id": "e0", "arrival_ms": 0.0, "prompt_ids": [1, 2], "output_tokens": 3},
            {"request_id": "e1", "arrival_ms": 0.0, "prompt_ids": [3, 4], "output_tokens": 3},
        ]

        def tracked_emit(req_id: str, tok: int) -> None:
            events.append(f"emit:{req_id}")

        with patch.object(sched_mod, "unpack_batched_decode_caches", side_effect=wrapped_unpack):
            engine.step(requests, tracked_emit)  # prefills e0 -> emit:e0
            engine.step([], tracked_emit)        # prefills e1 (only 1 decoding? wait: e0 decodes solo? e0 unbatched -> e1 prefills)
            events.clear()
            engine.step([], tracked_emit)        # both e0 and e1 batched decode!

        self.assertIn("unpack", events)
        unpack_idx = events.index("unpack")
        self.assertGreaterEqual(len([e for e in events[:unpack_idx] if e.startswith("emit:")]), 2)


if __name__ == "__main__":
    unittest.main()
