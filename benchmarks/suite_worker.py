"""Hugging Face `generate()` for the full benchmark suite, in its own process (D-075)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from compare_worker import HuggingFace


def together(engine, batches: list[list[list[int]]], output_tokens: int) -> list[dict]:
    """The times of requests that all start together. `generate()` gives no single tokens, so
    the first token is timed by asking for one token only."""
    runs = []
    for prompts in batches:
        began = time.perf_counter()
        engine.generate(prompts, 1)
        first = time.perf_counter()
        outputs = engine.generate(prompts, output_tokens)
        ended = time.perf_counter()
        if [len(output) for output in outputs] != [output_tokens] * len(prompts):
            raise RuntimeError(f"expected {output_tokens} tokens for each prompt")
        runs.append(
            {
                "began": first,
                "ended": ended,
                "first_token_seconds": first - began,
                "reply_seconds": ended - first,
            }
        )
    return runs


def replies(engine, prompts: list[list[int]], work: dict) -> list[list[int]]:
    """Greedy replies up to a stop token, in batches of prompts with similar lengths."""
    torch, stop = engine.torch, work["stop_token_ids"]
    order = sorted(range(len(prompts)), key=lambda number: len(prompts[number]))
    results: list[list[int]] = [[] for _ in prompts]
    for start in range(0, len(order), work["batch"]):
        numbers = order[start : start + work["batch"]]
        width = max(len(prompts[number]) for number in numbers)
        padding = [width - len(prompts[number]) for number in numbers]
        input_ids = torch.tensor(
            [
                [stop[0]] * empty + prompts[number]
                for number, empty in zip(numbers, padding, strict=True)
            ],
            device=engine.model.device,
        )
        mask = torch.tensor(
            [[0] * empty + [1] * (width - empty) for empty in padding], device=engine.model.device
        )
        with torch.no_grad():
            output = engine.model.generate(
                input_ids,
                attention_mask=mask,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=1.0,
                max_new_tokens=work["output_tokens"],
                eos_token_id=stop,
                pad_token_id=stop[0],
            )
        for number, token_ids in zip(numbers, output[:, width:].tolist(), strict=True):
            end = next((i for i, token in enumerate(token_ids) if token in stop), len(token_ids))
            results[number] = token_ids[:end]
    return results


def run(engine, work: dict) -> dict:
    engine.generate([work["first_prompt"]], 1)
    result: dict = {"first_token_at": time.perf_counter()}
    if "batches" in work:
        result["runs"] = {
            size: together(engine, batches, work["output_tokens"])
            for size, batches in work["batches"].items()
        }
    if "prompts" in work:
        result["replies"] = replies(engine, work["prompts"], work)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(HuggingFace(args.model), json.loads(args.work.read_text()))
    args.output.write_text(json.dumps(result))


if __name__ == "__main__":
    main()
