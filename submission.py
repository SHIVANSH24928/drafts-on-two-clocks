"""Judge adapter entry point for Drafts on Two Clocks."""

from __future__ import annotations

from typing import Literal

from engine.baseline import ReferenceBaselineEngine
from engine.scheduler import ABLATION_CONFIG, OPTIMIZED_CONFIG, ChunkedBatchEngine
from engine.types import Context, Engine, Request

__all__ = ["Context", "Engine", "Request", "make_engine"]


def make_engine(
    context: Context,
    variant: Literal["optimized", "ablation", "baseline"] = "optimized",
) -> Engine:
    """Create a fresh inference engine instance for the requested variant."""
    if variant == "optimized":
        return ChunkedBatchEngine(context, OPTIMIZED_CONFIG)
    if variant == "ablation":
        return ChunkedBatchEngine(context, ABLATION_CONFIG)
    if variant == "baseline":
        return ReferenceBaselineEngine(context)
    raise ValueError(f"Unsupported engine variant: {variant!r}")
