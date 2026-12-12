"""Continuous batched decode + adaptive chunked prefill inference engine."""

from __future__ import annotations

from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable

import torch

from .cache import (
    build_batched_decode_inputs,
    can_batch_caches,
    unpack_batched_decode_caches,
)
from .types import Context, Request, RequestState, greedy_next_token


@dataclass(frozen=True)
class SchedulerConfig:
    """Knobs for prefill chunk sizing and batched decode."""

    decode_prefill_chunk: int = 32
    idle_prefill_chunk: int = 512
    batched_decode: bool = True
    heavy_decode_prefill_chunk: int | None = None
    heavy_decode_threshold: int = 3
    near_tie_margin: float = 0.0
    fp32_matmul_accum: bool = False
    sdpa_math_decode: bool = False
    skip_prefill_on_fallback: bool = False

    def select_prefill_chunk(self, num_decoding: int) -> int:
        if num_decoding <= 0:
            return self.idle_prefill_chunk
        if (
            self.heavy_decode_prefill_chunk is not None
            and num_decoding >= self.heavy_decode_threshold
        ):
            return self.heavy_decode_prefill_chunk
        return self.decode_prefill_chunk


OPTIMIZED_CONFIG = SchedulerConfig(
    decode_prefill_chunk=128,
    idle_prefill_chunk=128,
    batched_decode=True,
    near_tie_margin=0.0,
    sdpa_math_decode=True,
)

# Isolates chunked prefill without continuous batched decode.
ABLATION_CONFIG = SchedulerConfig(
    decode_prefill_chunk=128,
    idle_prefill_chunk=128,
    batched_decode=False,
)

LOAD_AWARE_CONFIG = SchedulerConfig(
    decode_prefill_chunk=128,
    idle_prefill_chunk=256,
    batched_decode=True,
    heavy_decode_prefill_chunk=64,
    heavy_decode_threshold=3,
)


class ChunkedBatchEngine:
    """Continuous-batching engine with adaptive chunked prefill."""

    def __init__(self, context: Context, config: SchedulerConfig) -> None:
        self._target = context.target
        self._device = context.device
        self._max_active = int(context.max_active)
        self._config = config
        self._pending: deque[RequestState] = deque()
        self._active: list[RequestState] = []
        self.batched_decode_tokens = 0
        self.fallback_count = 0
        self.skipped_prefills = 0
        self._just_skipped_prefill = False

    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None:
        for req in arrivals:
            self._pending.append(
                RequestState(
                    request_id=req["request_id"],
                    arrival_ms=float(req["arrival_ms"]),
                    prompt_ids=list(req["prompt_ids"]),
                    output_tokens=int(req["output_tokens"]),
                )
            )

        while self._pending and len(self._active) < self._max_active:
            self._active.append(self._pending.popleft())

        decoding = [req for req in self._active if req.is_decoding]
        prefill_target = next((req for req in self._active if req.is_prefill), None)

        prev_reduced_fp16 = None
        if self._config.fp32_matmul_accum and torch.cuda.is_available():
            prev_reduced_fp16 = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

        try:
            with torch.inference_mode():
                step_fallbacks = 0
                if decoding:
                    step_fallbacks = self._run_decode_round(decoding, emit)
                if prefill_target is not None:
                    if (
                        self._config.skip_prefill_on_fallback
                        and step_fallbacks > 0
                        and not self._just_skipped_prefill
                    ):
                        self.skipped_prefills += 1
                        self._just_skipped_prefill = True
                    else:
                        self._just_skipped_prefill = False
                        chunk_budget = self._config.select_prefill_chunk(len(decoding))
                        self._run_prefill_chunk(prefill_target, chunk_budget, emit)
                else:
                    self._just_skipped_prefill = False
        finally:
            if prev_reduced_fp16 is not None:
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = prev_reduced_fp16

        remaining: list[RequestState] = []
        for req in self._active:
            if req.is_finished:
                req.cache = None
            else:
                remaining.append(req)
        self._active = remaining

    def _run_decode_round(
        self,
        decoding: list[RequestState],
        emit: Callable[[str, int], None],
    ) -> int:
        if self._config.batched_decode and can_batch_caches([r.cache for r in decoding]):
            input_ids, attention_mask, position_ids, batched_cache, seq_lens = (
                build_batched_decode_inputs(
                    [r.cache for r in decoding],
                    [int(r.last_token) for r in decoding],
                    self._device,
                )
            )
            sdpa_ctx = nullcontext()
            if self._config.sdpa_math_decode and torch.cuda.is_available():
                from torch.nn.attention import SDPBackend, sdpa_kernel

                sdpa_ctx = sdpa_kernel(SDPBackend.MATH)
            with sdpa_ctx:
                out = self._target(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=batched_cache,
                    use_cache=True,
                )
            logits_last = out.logits[:, -1, :]
            next_tokens = [int(t) for t in torch.argmax(logits_last, dim=-1).tolist()]
            margins: list[float] | None = None
            if self._config.near_tie_margin > 0.0 and logits_last.shape[-1] >= 2:
                top2_vals, _ = torch.topk(logits_last, k=2, dim=-1)
                margins = [float(x) for x in (top2_vals[:, 0] - top2_vals[:, 1]).tolist()]

            fallback_flags = [
                margins is not None and margins[idx] < self._config.near_tie_margin
                for idx in range(len(decoding))
            ]
            # Emit ready batched tokens before unpacking KV caches so timestamps precede cache bookkeeping.
            for idx, req in enumerate(decoding):
                if not fallback_flags[idx]:
                    self._commit_token(req, next_tokens[idx], emit)

            updated_caches = unpack_batched_decode_caches(out.past_key_values, seq_lens)
            self.batched_decode_tokens += len(decoding)
            step_fallbacks = 0
            for idx, req in enumerate(decoding):
                if fallback_flags[idx]:
                    self.fallback_count += 1
                    step_fallbacks += 1
                    self._run_single_decode(req, emit)
                else:
                    req.cache = updated_caches[idx]
            return step_fallbacks

        for req in decoding:
            self._run_single_decode(req, emit)
        return 0

    def _run_single_decode(
        self,
        req: RequestState,
        emit: Callable[[str, int], None],
    ) -> None:
        input_ids = torch.tensor(
            [[req.last_token]], dtype=torch.long, device=self._device
        )
        kwargs = {"use_cache": True}
        if req.cache is not None:
            kwargs["past_key_values"] = req.cache
        out = self._target(input_ids=input_ids, **kwargs)
        req.cache = out.past_key_values
        next_token = greedy_next_token(out.logits[0, -1])
        self._commit_token(req, next_token, emit)

    def _run_prefill_chunk(
        self,
        req: RequestState,
        chunk_budget: int,
        emit: Callable[[str, int], None],
    ) -> None:
        start = req.prefill_pos
        end = min(start + chunk_budget, len(req.prompt_ids))
        chunk = req.prompt_ids[start:end]
        input_ids = torch.tensor([chunk], dtype=torch.long, device=self._device)
        kwargs = {"use_cache": True}
        if req.cache is not None:
            kwargs["past_key_values"] = req.cache
        out = self._target(input_ids=input_ids, **kwargs)
        req.cache = out.past_key_values
        req.prefill_pos = end
        if not req.is_prefill:
            first_token = greedy_next_token(out.logits[0, -1])
            self._commit_token(req, first_token, emit)

    @staticmethod
    def _commit_token(
        req: RequestState,
        token: int,
        emit: Callable[[str, int], None],
    ) -> None:
        if req.generated >= req.output_tokens:
            return
        token_int = int(token)
        req.last_token = token_int
        req.generated += 1
        emit(req.request_id, token_int)
