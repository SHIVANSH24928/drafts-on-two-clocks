"""KV cache inspection and batched packing helpers for Transformers Qwen2 caches."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def _get_cache_layers(cache: Any) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
    """Extract per-layer (key, value) tensors from a DynamicCache or tuple cache."""
    if cache is None:
        return None
    layers = getattr(cache, "layers", None)
    if layers is not None:
        pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in layers:
            keys = getattr(layer, "keys", None)
            values = getattr(layer, "values", None)
            if keys is None or values is None:
                return None
            pairs.append((keys, values))
        return pairs if pairs else None
    key_cache = getattr(cache, "key_cache", None)
    value_cache = getattr(cache, "value_cache", None)
    if key_cache is not None and value_cache is not None and len(key_cache) > 0:
        return list(zip(key_cache, value_cache))
    if isinstance(cache, (tuple, list)) and len(cache) > 0:
        first = cache[0]
        if isinstance(first, (tuple, list)) and len(first) == 2 and torch.is_tensor(first[0]):
            return [(k, v) for k, v in cache]
    return None


def can_batch_caches(caches: list[Any]) -> bool:
    """Return True if all caches are non-empty tensor KV caches with matching layer counts."""
    if len(caches) <= 1:
        return False
    extracted = [_get_cache_layers(c) for c in caches]
    if any(x is None for x in extracted):
        return False
    num_layers = len(extracted[0])  # type: ignore[arg-type]
    return all(len(x) == num_layers for x in extracted)  # type: ignore[arg-type]


def build_batched_decode_inputs(
    caches: list[Any],
    last_tokens: list[int],
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Any, list[int]]:
    """Pack per-request KV caches with left padding for a 1-token batched decode step."""
    from transformers import DynamicCache

    per_req_layers = [_get_cache_layers(c) for c in caches]
    assert all(x is not None for x in per_req_layers)
    typed_layers: list[list[tuple[torch.Tensor, torch.Tensor]]] = per_req_layers  # type: ignore[assignment]

    seq_lens = [layers[0][0].shape[-2] for layers in typed_layers]
    max_len = max(seq_lens)
    num_layers = len(typed_layers[0])

    batched_cache = DynamicCache()
    for layer_idx in range(num_layers):
        padded_keys: list[torch.Tensor] = []
        padded_values: list[torch.Tensor] = []
        for req_idx, seq_len in enumerate(seq_lens):
            k, v = typed_layers[req_idx][layer_idx]
            pad = max_len - seq_len
            if pad > 0:
                k = F.pad(k, (0, 0, pad, 0))
                v = F.pad(v, (0, 0, pad, 0))
            padded_keys.append(k)
            padded_values.append(v)
        batched_cache.update(
            torch.cat(padded_keys, dim=0),
            torch.cat(padded_values, dim=0),
            layer_idx,
        )

    batch_size = len(last_tokens)
    attention_mask = torch.ones((batch_size, max_len + 1), dtype=torch.long, device=device)
    for req_idx, seq_len in enumerate(seq_lens):
        pad = max_len - seq_len
        if pad > 0:
            attention_mask[req_idx, :pad] = 0

    input_ids = torch.tensor([[tok] for tok in last_tokens], dtype=torch.long, device=device)
    position_ids = torch.tensor([[seq_len] for seq_len in seq_lens], dtype=torch.long, device=device)
    return input_ids, attention_mask, position_ids, batched_cache, seq_lens


def unpack_batched_decode_caches(
    batched_cache: Any,
    seq_lens: list[int],
) -> list[Any]:
    """Slice updated per-request DynamicCache objects out of a batched decode cache."""
    from transformers import DynamicCache

    layers = _get_cache_layers(batched_cache)
    assert layers is not None
    max_len = max(seq_lens)
    total_len = max_len + 1
    out_caches = [DynamicCache() for _ in seq_lens]

    for layer_idx, (k_batch, v_batch) in enumerate(layers):
        for req_idx, seq_len in enumerate(seq_lens):
            start = max_len - seq_len
            k_slice = k_batch[req_idx : req_idx + 1, :, start:total_len, :].contiguous()
            v_slice = v_batch[req_idx : req_idx + 1, :, start:total_len, :].contiguous()
            out_caches[req_idx].update(k_slice, v_slice, layer_idx)
    return out_caches
