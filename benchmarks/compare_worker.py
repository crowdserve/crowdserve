"""One engine's part of the in-process comparison (M11c, D-065).

Runs inside that engine's own virtual environment, so it imports nothing from this project
except `crowdserve` itself.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

MEMORY_FRACTION = 0.85
MAX_MODEL_LEN = 4096
NANO_VLLM_TEMPERATURES = (1.1e-10, 1e-8, 1e-6, 1e-4)


class CrowdServe:
    def __init__(self, model: str) -> None:
        from crowdserve.config import EngineConfig
        from crowdserve.engine import LLMEngine

        config = EngineConfig(
            model_path=model, max_model_len=MAX_MODEL_LEN, gpu_memory_fraction=MEMORY_FRACTION
        )
        self.engine = LLMEngine(config)

    def generate(self, prompts: list[list[int]], output_tokens: int) -> list[list[int]]:
        from crowdserve.sampling import SamplingParams

        params = SamplingParams(temperature=0, max_tokens=output_tokens, ignore_eos=True)
        results = {self.engine.add_request(prompt, params): [] for prompt in prompts}
        while self.engine.has_unfinished_requests():
            for output in self.engine.step():
                results[output.request_id] += output.new_token_ids
        return list(results.values())


class NanoVLLM:
    def __init__(self, model: str) -> None:
        from nanovllm import LLM

        self.llm = LLM(model, max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=MEMORY_FRACTION)
        self.temperature = NANO_VLLM_TEMPERATURES[0]

    def generate(self, prompts: list[list[int]], output_tokens: int) -> list[list[int]]:
        from nanovllm import SamplingParams

        params = SamplingParams(
            temperature=self.temperature, max_tokens=output_tokens, ignore_eos=True
        )
        outputs = self.llm.generate(prompts, params, use_tqdm=False)
        return [output["token_ids"] for output in outputs]

    def choose_temperature(self, prompt: list[int], greedy: list[int]) -> None:
        for temperature in NANO_VLLM_TEMPERATURES:
            self.temperature = temperature
            if self.generate([prompt], len(greedy)) == [greedy]:
                return
        self.temperature = NANO_VLLM_TEMPERATURES[0]


class HuggingFace:
    def __init__(self, model: str) -> None:
        import torch
        from transformers import AutoModelForCausalLM

        self.torch = torch
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16)
        self.model.to("cuda").eval()

    def generate(self, prompts: list[list[int]], output_tokens: int) -> list[list[int]]:
        input_ids = self.torch.tensor(prompts, device="cuda")
        with self.torch.no_grad():
            output = self.model.generate(
                input_ids,
                attention_mask=self.torch.ones_like(input_ids),
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=1.0,
                min_new_tokens=output_tokens,
                max_new_tokens=output_tokens,
                pad_token_id=0,
            )
        return output[:, input_ids.shape[1] :].tolist()


ENGINES = {"crowdserve": CrowdServe, "nano-vllm": NanoVLLM, "hugging-face": HuggingFace}


def run(engine, work: dict) -> dict:
    prompt, output_tokens = work["test_prompt"], work["output_tokens"]
    if work["greedy"] is not None and hasattr(engine, "choose_temperature"):
        engine.choose_temperature(prompt, work["greedy"])
    result = {
        "temperature": getattr(engine, "temperature", 0),
        "test_output": engine.generate([prompt], work["test_output_tokens"])[0],
        "seconds": {},
    }
    for batch, runs in work["batches"].items():
        seconds = []
        for prompts in runs:
            began = time.perf_counter()
            outputs = engine.generate(prompts, output_tokens)
            seconds.append(time.perf_counter() - began)
            if [len(output) for output in outputs] != [output_tokens] * len(prompts):
                raise RuntimeError(f"expected {output_tokens} tokens for each of {batch} prompts")
        result["seconds"][batch] = seconds
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=list(ENGINES), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    engine = ENGINES[args.engine](args.model)
    args.output.write_text(json.dumps(run(engine, json.loads(args.work.read_text()))))


if __name__ == "__main__":
    main()
