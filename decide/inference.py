"""vLLM transport. All token IDs are local to one server/model pair."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from itertools import islice, product
from string import ascii_uppercase, digits
from time import perf_counter
from typing import Any

import httpx2 as httpx

from .prompts import SYSTEM
from .schemas import Choice, Question, Score
from .scoring import extract

type PostFn = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]


class BackendError(RuntimeError):
    """The upstream cannot produce a valid one-token readout."""


class UpstreamStatusError(BackendError):
    """An upstream vLLM handler returned an explicit HTTP status error."""

    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


@dataclass
class Readout:
    raw_logprobs: dict[str, float]
    label_mass: float
    generated_token: str | None
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    latency_ms: float


class Inference:
    def __init__(self, client: httpx.AsyncClient | PostFn, model: str):
        self.client = client
        self.model = model
        self._lock = asyncio.Lock()
        self._tokens: dict[str, int | None] = {}

    async def _post(self, path: str, **body) -> dict:
        payload = {"model": self.model, **body}
        if callable(self.client):
            data = await self.client(path, payload)
        else:
            response = await self.client.post(path, json=payload)
            response.raise_for_status()
            try:
                data = response.json()
            except ValueError as exc:
                raise BackendError("vLLM returned invalid JSON") from exc
        if not isinstance(data, dict):
            raise BackendError("Expected a JSON object from vLLM")
        return data

    async def _resolve(self, label: str):
        data = await self._post("/tokenize", prompt=label, add_special_tokens=False)
        tokens = data.get("tokens")
        if (
            not isinstance(tokens, list)
            or not tokens
            or any(type(t) is not int or t < 0 for t in tokens)
        ):
            raise BackendError(f"Invalid tokenizer response for {label}")
        self._tokens[label] = tokens[0] if len(tokens) == 1 else None

    async def labels(self, question: Question) -> dict[str, int]:
        if isinstance(question, Score):
            candidates, count = digits, len(question.levels)
        else:
            count = len(question.choices) if isinstance(question, Choice) else 2
            # Qwen splits multi-digit numbers. For large choices use only pairs
            # like AA, AB that the running tokenizer confirms are single tokens.
            candidates = (
                ascii_uppercase
                if count <= 26
                else (a + b for a, b in product(ascii_uppercase, repeat=2))
            )
        async with self._lock:
            ids = {}
            candidates = iter(candidates)
            while pending := list(islice(candidates, min(8, count - len(ids)))):
                missing = [k for k in pending if k not in self._tokens]
                if missing:
                    await asyncio.gather(*(self._resolve(k) for k in missing))
                for key in pending:
                    token = self._tokens[key]
                    if token is not None and token not in ids.values():
                        ids[key] = token
                    elif count <= 26:
                        raise BackendError(
                            f"Expected a distinct single token for {key}"
                        )
                if len(ids) == count:
                    return ids
        raise BackendError(f"Tokenizer lacks {count} distinct one-token labels")

    async def read(self, prompt: str, ids: dict[str, int]) -> Readout:
        start = perf_counter()
        data = await self._post(
            "/v1/chat/completions",
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            max_tokens=1,
            logprobs=True,
            logprob_token_ids=list(ids.values()),
            return_tokens_as_token_ids=True,
            chat_template_kwargs={"enable_thinking": False},
        )
        latency = (perf_counter() - start) * 1000
        try:
            choice = data["choices"][0]
            usage = data["usage"]
            prompt_tokens = usage["prompt_tokens"]
            cached = (usage.get("prompt_tokens_details") or {}).get(
                "cached_tokens"
            ) or 0
            output = usage["completion_tokens"]
            if not (
                type(prompt_tokens) is type(cached) is type(output) is int
                and 0 <= cached <= prompt_tokens
                and output in (0, 1)
            ):
                raise ValueError("Invalid token usage")
            if choice.get("finish_reason") == "content_filter" or choice.get(
                "message", {}
            ).get("refusal"):
                return Readout({}, 0, None, prompt_tokens, cached, output, latency)
            scores, mass, sampled = extract(data, ids)
            return Readout(
                scores, mass, sampled, prompt_tokens, cached, output, latency
            )
        except (
            KeyError,
            IndexError,
            AttributeError,
            TypeError,
            ValueError,
            OverflowError,
        ) as exc:
            raise BackendError(f"Invalid vLLM one-token response: {exc}") from exc
