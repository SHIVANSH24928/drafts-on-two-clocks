"""Shared contracts, request state, and token selection helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Protocol, TypedDict

import torch

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM


class Request(TypedDict):
    """Incoming request record delivered by the benchmark driver."""

    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


class Engine(Protocol):
    """Streaming inference engine interface called by the driver."""

    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...


class Context(Protocol):
    """Model and runtime environment provided by the judge or practice driver."""

    target: Qwen2ForCausalLM
    device: str
    eos_id: int
    max_active: int


@dataclass
class RequestState:
    """Per-request execution state owned by the engine for one replay."""

    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int
    prefill_pos: int = 0
    generated: int = 0
    last_token: int | None = None
    cache: Any = None

    @property
    def is_prefill(self) -> bool:
        return self.prefill_pos < len(self.prompt_ids)

    @property
    def is_decoding(self) -> bool:
        return (
            self.prefill_pos >= len(self.prompt_ids)
            and self.generated < self.output_tokens
        )

    @property
    def is_finished(self) -> bool:
        return self.generated >= self.output_tokens

    @property
    def remaining_prefill(self) -> int:
        return len(self.prompt_ids) - self.prefill_pos


def greedy_next_token(logits_row: torch.Tensor) -> int:
    """Return the greedy argmax token ID, breaking ties in favor of the lowest ID."""
    # torch.argmax returns the first (lowest) index when maximum values tie.
    return int(torch.argmax(logits_row, dim=-1).item())
