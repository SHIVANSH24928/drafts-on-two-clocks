"""Synthetic canary check against adapter-canary.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from submission import make_engine


class CanaryTarget:
    """Deterministic target stub returning logits from adapter-canary.json."""

    def __init__(self, rows: list[list[float]], expected_prompt: list[int]) -> None:
        self._rows = rows
        self._expected_prompt = expected_prompt
        self._step_idx = 0

    def __call__(self, input_ids: torch.Tensor, **kwargs) -> SimpleNamespace:
        if self._step_idx == 0:
            assert input_ids.tolist() == [self._expected_prompt], input_ids.tolist()
        logits = torch.tensor([[self._rows[self._step_idx]]], dtype=torch.float32)
        self._step_idx += 1
        return SimpleNamespace(logits=logits, past_key_values=self._step_idx)


def run_canary(variant: str = "optimized") -> list[int]:
    fixture = json.loads((ROOT / "adapter-canary.json").read_text(encoding="utf-8"))
    req = fixture["request"]
    target = CanaryTarget(fixture["next_token_logits"], req["prompt_ids"])
    context = SimpleNamespace(
        target=target,
        device="cpu",
        eos_id=int(fixture["eos_id"]),
        max_active=8,
    )
    engine = make_engine(context, variant)  # type: ignore[arg-type]

    emitted: list[int] = []

    def emit(req_id: str, token_id: int) -> None:
        assert req_id == req["request_id"], f"Unexpected request_id: {req_id}"
        assert type(token_id) is int, f"Expected Python int, got {type(token_id)}"
        emitted.append(token_id)

    engine.step([dict(req)], emit)
    for _ in range(req["output_tokens"] - 1):
        engine.step([], emit)

    expected = fixture["expected_token_ids"]
    assert emitted == expected, f"{variant}: expected {expected}, got {emitted}"
    return emitted


def main() -> None:
    for variant in ("baseline", "ablation", "optimized"):
        tokens = run_canary(variant)
        print(f"{variant}: {tokens}")


if __name__ == "__main__":
    main()
