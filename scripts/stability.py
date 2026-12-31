"""Measure repeatability on the same predicate alone and alongside other requests."""

import argparse
import asyncio
import json
from statistics import median
from time import perf_counter

import httpx2 as httpx
from demo import EXAMPLE

from decide import DecisionRequest, Engine, prompts
from decide.scoring import answer


async def run(url: str, repetitions: int):
    request = DecisionRequest.model_validate(EXAMPLE)
    question = request.questions[1]
    async with httpx.AsyncClient(base_url=url, timeout=120) as client:
        engine = Engine(client, request.model)
        ids = await engine.inference.labels(question)
        prompt = prompts.prefix(request) + prompts.suffix(question, 2, list(ids))

        async def single():
            return await engine.inference.read(prompt, ids)

        async def mixed():
            traces = []
            await engine.decide(request, diagnostics=traces)
            return traces[1]

        reference = await mixed()
        for scenario in ("single", "three_identical", "three_different"):
            rows = []
            durations = []
            for _ in range(repetitions):
                start = perf_counter()
                if scenario == "three_identical":
                    rows.extend(await asyncio.gather(single(), single(), single()))
                elif scenario == "three_different":
                    rows.append(await mixed())
                else:
                    rows.append(await single())
                durations.append((perf_counter() - start) * 1000)

            if any(row.prompt_tokens != reference.prompt_tokens for row in rows):
                raise ValueError(f"{scenario}: predicate prompt length changed")
            if any(not row.label_mass for row in rows):
                raise ValueError(f"{scenario}: missing probabilities or refusal")
            probabilities = [
                answer(question, r.raw_logprobs, r.label_mass, engine.temperature)[
                    "probability"
                ]
                for r in rows
            ]
            print(
                json.dumps(
                    {
                        "scenario": scenario,
                        "reads": len(rows),
                        "prompt_tokens": reference.prompt_tokens,
                        "distinct_logprobs": len(
                            {tuple(r.raw_logprobs.items()) for r in rows}
                        ),
                        "probability_min": min(probabilities),
                        "probability_max": max(probabilities),
                        "min_label_mass": min(r.label_mass for r in rows),
                        "cached_tokens": sum(r.cached_tokens for r in rows),
                        "predicate_p50_ms": median(r.latency_ms for r in rows),
                        "round_p50_ms": median(durations),
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--runs", type=int, default=20)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    asyncio.run(run(args.url, args.runs))
