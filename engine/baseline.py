"""Target-only FIFO reference baseline engine."""

from __future__ import annotations

from .scheduler import ChunkedBatchEngine, SchedulerConfig
from .types import Context

BASELINE_CONFIG = SchedulerConfig(
    decode_prefill_chunk=128,
    idle_prefill_chunk=128,
    batched_decode=False,
)


class ReferenceBaselineEngine(ChunkedBatchEngine):
    """Single-request-per-forward FIFO engine matching the brief's reference baseline."""

    def __init__(self, context: Context) -> None:
        super().__init__(context, BASELINE_CONFIG)
