import asyncio
import math
import os
import unittest
from argparse import Namespace
from dataclasses import dataclass
from unittest.mock import patch

import httpx2 as httpx
import openai
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from decide.inference import UpstreamStatusError
from decide.plugin import DecideEndpointPlugin, _current_request, _sub_request
from scripts.demo import EXAMPLE


class _ModelCard(BaseModel):
    id: str
    object: str = "model"
    created: int = 123
    owned_by: str = "vllm"


class _ModelList(BaseModel):
    object: str = "list"
    data: list[_ModelCard]


@dataclass
class _BaseModelPath:
    name: str


class _FakeServingModels:
    def __init__(self, names: list[str]):
        self.base_model_paths = [_BaseModelPath(name) for name in names]

    def model_name(self) -> str:
        return self.base_model_paths[0].name

    async def show_available_models(self) -> _ModelList:
        return _ModelList(data=[_ModelCard(id=p.name) for p in self.base_model_paths])


class PluginTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.seen_request_ids: list[str | None] = []
        self.seen_models: list[str] = []
        self.fail_status: int | None = None

        app = FastAPI()

        @app.get("/v1/models")
        async def list_models():
            models = await app.state.openai_serving_models.show_available_models()
            return JSONResponse(content=models.model_dump())

        @app.post("/v1/chat/completions")
        async def native_chat():
            return {"id": "chatcmpl-native", "object": "chat.completion", "choices": []}

        self.plugin = DecideEndpointPlugin()
        self.plugin.attach_router(app)

        app.state.openai_serving_models = _FakeServingModels(
            ["qwen4", "/opt/models/Qwen4-35B-A3B-FP8"]
        )
        app.state.openai_serving_chat = object()
        app.state.serving_tokenization = object()
        app.state.decide_post_override = self.inprocess_post

        await self.plugin.init_state(
            engine_client=object(),
            state=app.state,
            args=Namespace(max_num_seqs=16),
        )
        self.app = app
        self.http = httpx.AsyncClient(
            base_url="http://local",
            transport=httpx.ASGITransport(app=app),
        )
        self.addAsyncCleanup(self.http.aclose)
        self.client = openai.AsyncOpenAI(
            base_url="http://local/v1",
            api_key="local",
            max_retries=0,
            _strict_response_validation=True,
            http_client=httpx.AsyncClient(transport=httpx.ASGITransport(app=app)),
        )
        self.addAsyncCleanup(self.client.close)

    async def inprocess_post(self, path: str, body: dict) -> dict:
        self.seen_models.append(body["model"])
        sub_req = _sub_request(_current_request.get())
        if path == "/tokenize":
            label = body["prompt"]
            return {"tokens": [int.from_bytes(label.encode())]}
        if path == "/v1/chat/completions":
            self.seen_request_ids.append(
                sub_req.headers.get("x-request-id") if sub_req is not None else None
            )
            if self.fail_status is not None:
                raise UpstreamStatusError(self.fail_status, "upstream failure")
            await asyncio.sleep(0)
            ids = body["logprob_token_ids"]
            probs = [0.2 / (len(ids) - 1)] * (len(ids) - 1) + [0.6]
            entries = [
                {"token": f"token_id:{token}", "logprob": math.log(p)}
                for token, p in zip(ids, probs, strict=True)
            ][::-1]
            return {
                "choices": [
                    {
                        "logprobs": {
                            "content": [
                                {"token": entries[0]["token"], "top_logprobs": entries}
                            ]
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": 1,
                    "prompt_tokens_details": {"cached_tokens": 10},
                },
            }
        raise AssertionError(f"Unexpected path {path}")

    async def test_chat_models_and_decisions_coexist(self):
        native = await self.http.post("/v1/chat/completions", json={})
        self.assertEqual(native.status_code, 200)
        self.assertEqual(native.json()["id"], "chatcmpl-native")

        listed = await self.http.get("/v1/models")
        self.assertEqual(listed.status_code, 200)
        self.assertEqual(
            [m["id"] for m in listed.json()["data"]],
            ["qwen4", "/opt/models/Qwen4-35B-A3B-FP8"],
        )

        card = await self.client.models.retrieve("qwen4")
        self.assertEqual(card.id, "qwen4")
        self.assertEqual(card.owned_by, "vllm")

        alias = await self.client.models.retrieve("gpt-6-luna")
        self.assertEqual(alias.id, "gpt-6-luna")

        slashed = await self.http.get("/v1/models//opt/models/Qwen4-35B-A3B-FP8")
        self.assertEqual(slashed.status_code, 200)
        self.assertEqual(slashed.json()["id"], "/opt/models/Qwen4-35B-A3B-FP8")

        result = await self.client.decisions.create(
            **{**EXAMPLE, "model": "gpt-6-luna"},
            extra_headers={"X-Request-Id": "req-abc"},
        )
        self.assertEqual(result.model, "qwen4")
        self.assertEqual(
            [a.name for a in result.answers], ["intencion", "enfadado", "urgencia"]
        )
        self.assertEqual(len(self.seen_request_ids), 3)
        self.assertEqual(len(set(self.seen_request_ids)), 3)
        for req_id in self.seen_request_ids:
            assert req_id is not None
            self.assertTrue(req_id.startswith("req-abc-"))

        direct = await self.client.decisions.create(
            **{**EXAMPLE, "model": "/opt/models/Qwen4-35B-A3B-FP8"}
        )
        self.assertEqual(direct.model, "/opt/models/Qwen4-35B-A3B-FP8")

    async def test_errors_and_status_mapping(self):
        with self.assertRaises(openai.BadRequestError) as invalid:
            await self.client.decisions.create(
                model="qwen4", input="Hola", questions=[]
            )
        self.assertEqual(invalid.exception.param, "questions")

        with self.assertRaises(openai.NotFoundError) as missing:
            await self.client.decisions.create(
                model="nope", input="Hola", questions=EXAMPLE["questions"]
            )
        self.assertEqual(missing.exception.code, "model_not_found")

        with self.assertRaises(openai.NotFoundError) as missing_model:
            await self.client.models.retrieve("nope")
        self.assertEqual(missing_model.exception.code, "model_not_found")

        self.fail_status = 400
        with self.assertRaises(openai.BadRequestError):
            await self.client.decisions.create(**EXAMPLE)

        self.fail_status = 503
        with self.assertRaises(openai.InternalServerError) as busy:
            await self.client.decisions.create(**EXAMPLE)
        self.assertEqual(busy.exception.status_code, 503)

    async def test_concurrency_follows_vllm_args_and_env(self):
        self.assertEqual(self.app.state.decide_engine._slots._value, 16)

        with patch.dict(os.environ, {"DECIDE_MAX_CONCURRENCY": "32"}):
            await self.plugin.init_state(
                engine_client=object(),
                state=self.app.state,
                args=Namespace(max_num_seqs=16),
            )
        self.assertEqual(self.app.state.decide_engine._slots._value, 32)

    async def test_uninitialized_engine_returns_501(self):
        await self.plugin.init_state(
            engine_client=None,
            state=self.app.state,
            args=Namespace(max_num_seqs=4),
        )
        res = await self.http.post("/v1/decisions", json=EXAMPLE)
        self.assertEqual(res.status_code, 501)
