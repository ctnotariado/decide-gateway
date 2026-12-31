"""Orchestrate independent one-token reads, keeping the caller's question order."""

import asyncio
import math
from collections.abc import Iterable

import httpx2 as httpx

from . import prompts
from .inference import Inference, PostFn, Readout
from .schemas import Decision, DecisionRequest
from .scoring import answer


class UnknownModel(ValueError):
    pass


class Engine:
    def __init__(
        self,
        client: httpx.AsyncClient | PostFn,
        model: str = "qwen4",
        *,
        temperature: float = 2.18,
        prewarm: bool = False,
        max_concurrency: int = 4,
        served_models: Iterable[str] | None = None,
        aliases: Iterable[str] = ("gpt-6-luna",),
    ):
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Calibration temperature must be positive and finite")
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")
        self.inference = Inference(client, model)
        self.model = model
        self.temperature = temperature
        self.prewarm = prewarm
        self._served_models = {model, *(served_models or ())}
        self._aliases = {alias for alias in aliases if alias}
        self._slots = asyncio.Semaphore(max_concurrency)

    def resolve_model(self, model: str) -> str:
        if model in self._served_models:
            return model
        if model in self._aliases:
            return self.model
        raise UnknownModel("Unknown model. Use the local model or the Decisions alias.")

    def check_model(self, model: str):
        self.resolve_model(model)

    async def decide(
        self, request: DecisionRequest, *, diagnostics: list[Readout] | None = None
    ) -> Decision:
        resolved_model = self.resolve_model(request.model)
        common = prompts.prefix(request)

        async def evaluate(index: int) -> Readout:
            question = request.questions[index]
            async with self._slots:
                ids = await self.inference.labels(question)
                text = common + prompts.suffix(question, index + 1, list(ids))
                return await self.inference.read(text, ids)

        reads = []
        if self.prewarm and len(request.questions) > 1:
            reads.append(await evaluate(0))

        # Cancel outstanding reads on failure. Task order, not completion order,
        # determines which question receives each result.
        try:
            async with asyncio.TaskGroup() as group:
                tasks = [
                    group.create_task(evaluate(i))
                    for i in range(len(reads), len(request.questions))
                ]
        except ExceptionGroup as errors:
            raise errors.exceptions[0] from errors
        reads.extend(task.result() for task in tasks)

        answers = [
            answer(q, read.raw_logprobs, read.label_mass, self.temperature)
            for q, read in zip(request.questions, reads, strict=True)
        ]
        if diagnostics is not None:
            diagnostics.extend(reads)
        inputs = sum(r.prompt_tokens for r in reads)
        outputs = sum(r.completion_tokens for r in reads)
        return Decision.model_validate(
            {
                "model": resolved_model,
                "answers": answers,
                "usage": {
                    "input_tokens": inputs,
                    "input_tokens_details": {
                        "cached_tokens": sum(r.cached_tokens for r in reads),
                        "cache_write_tokens": 0,
                    },
                    "output_tokens": outputs,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": inputs + outputs,
                },
            },
            strict=True,
        )
