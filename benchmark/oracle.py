"""Independent single-request target oracle with the reference prefill shape."""

import torch


@torch.inference_mode()
def oracle_tokens(target, request, device="cpu"):
    prompt = request["prompt_ids"]
    cache = None

    def forward(ids):
        nonlocal cache
        inputs = torch.tensor([ids], dtype=torch.long, device=device)
        result = target(input_ids=inputs, use_cache=True, past_key_values=cache)
        cache = result.past_key_values
        return result.logits[0, -1]

    for start in range(0, len(prompt), 128):
        logits = forward(prompt[start:start + 128])
    tokens = [int(logits.argmax().item())]
    while len(tokens) < request["output_tokens"]:
        tokens.append(int(forward([tokens[-1]]).argmax().item()))
    return tokens
