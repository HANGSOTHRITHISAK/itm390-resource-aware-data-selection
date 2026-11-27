# Generate development predictions in batches and record token counts and timing.
"""Batched generation and comparison helpers for development evaluation."""

from time import perf_counter

from .random_pilot import numeric_answer
from .readiness import ROOT


PILOT = ROOT / "artifacts/random-peft-pilot-01"
ORIGINAL = PILOT / "attempt-01"
LIMIT_SECONDS = 2700




def trim_completion(ids, eos):
    """Retain the first EOS and discard the subsequent batch padding."""
    return ids[:ids.index(eos) + 1] if eos in ids else ids


# Generate a batch of completions and return per-question records and shared timing.
def generate_group(model, tokenizer, group, config, deadline):
    import torch

    prompts = [tokenizer.encode(config["prompt"].format(question=row["question"])) for row in group]
    width = max(map(len, prompts))
    padding = [width - len(prompt) for prompt in prompts]
    # Left padding aligns the last prompt token across rows before generation starts.
    ids = torch.tensor([[tokenizer.pad] * pad + prompt for pad, prompt in zip(padding, prompts)],
                       device="cuda")
    mask = torch.tensor([[0] * pad + [1] * len(prompt) for pad, prompt in zip(padding, prompts)],
                        device="cuda")
    torch.cuda.synchronize()
    started = perf_counter()
    remaining = deadline - started
    if remaining <= 0:
        raise TimeoutError("evaluation wall-clock limit reached")
    with torch.inference_mode():
        output = model.generate(
            ids, attention_mask=mask, use_cache=True, eos_token_id=tokenizer.eos,
            pad_token_id=tokenizer.pad, max_time=remaining, **config["generation"],
        )
    torch.cuda.synchronize()
    seconds = perf_counter() - started
    if perf_counter() >= deadline:
        raise TimeoutError("evaluation wall-clock limit reached during generation")
    result = []
    # Slice off the full padded prompt width before looking for the answer's end token.
    for probe, prompt, completion in zip(group, prompts, output[:, width:].tolist(), strict=True):
        tokens = trim_completion(completion, tokenizer.eos)
        eos = tokens[-1] == tokenizer.eos
        generated = tokenizer.backend.decode(tokens, skip_special_tokens=True)
        prediction = numeric_answer(generated)
        result.append({
            **probe, "generated": generated, "generated_token_ids": tokens, "prediction": prediction,
            "correct": prediction == probe["reference"], "prompt_tokens": len(prompt),
            "output_tokens": len(tokens), "eos": eos, "generation_cap": not eos and
            len(tokens) == config["generation"]["max_new_tokens"], "generation_seconds": seconds,
        })
    return result, {
        "generation_seconds": seconds, "input_tokens": sum(map(len, prompts)),
        "left_pad_tokens": sum(padding), "output_tokens": sum(row["output_tokens"] for row in result),
        "decode_steps": output.shape[1] - width,
        "family_ids": [row["family_id"] for row in result],
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
