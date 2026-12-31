"""Native vLLM endpoint plugin exposing OpenAI Decisions on the same server."""

from __future__ import annotations

import itertools
import logging
import os
from contextvars import ContextVar
from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from .api import error
from .engine import Engine, UnknownModel
from .inference import BackendError, UpstreamStatusError
from .schemas import Decision, DecisionRequest

logger = logging.getLogger(__name__)

_current_request: ContextVar[Request | None] = ContextVar(
    "decide_current_request", default=None
)
_sub_request_counter = itertools.count(1)


def _sub_request(raw_request: Request | None) -> Request | None:
    if raw_request is None:
        return None
    scope = dict(raw_request.scope)
    if isinstance(scope.get("state"), dict):
        scope["state"] = dict(scope["state"])
    suffix = f"-{next(_sub_request_counter)}".encode()
    scope["headers"] = [
        (k, v + suffix if k.lower() == b"x-request-id" else v)
        for k, v in raw_request.scope.get("headers", ())
    ]
    return Request(scope)


def _parse_aliases(raw: str | None) -> tuple[str, ...]:
    if raw is None:
        return ("gpt-6-luna",)
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def _resolve_max_concurrency(args: Any) -> int:
    override = os.getenv("DECIDE_MAX_CONCURRENCY")
    if override is not None and override.strip():
        return int(override)
    max_num_seqs = getattr(args, "max_num_seqs", None)
    if isinstance(max_num_seqs, int) and max_num_seqs >= 1:
        return max_num_seqs
    return 4


def _is_vllm_error(result: Any) -> bool:
    err = getattr(result, "error", None)
    return (
        err is not None
        and isinstance(getattr(err, "code", None), int)
        and isinstance(getattr(err, "message", None), str)
    )


def _vllm_route_helpers():
    try:
        from vllm.entrypoints.serve.utils.api_utils import (
            load_aware_call,
            validate_json_request,
            with_cancellation,
        )

        return validate_json_request, with_cancellation, load_aware_call
    except ImportError:

        async def _noop_validate(_: Request) -> None:
            return None

        def _identity(fn):
            return fn

        return _noop_validate, _identity, _identity


def _make_inprocess_post(state: Any):
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.serve.tokenize.protocol import TokenizeCompletionRequest

    async def post(path: str, body: dict[str, Any]) -> dict[str, Any]:
        sub_req = _sub_request(_current_request.get())
        if path == "/tokenize":
            req = TokenizeCompletionRequest.model_validate(body)
            result = await state.serving_tokenization.create_tokenize(req, sub_req)
        elif path == "/v1/chat/completions":
            req = ChatCompletionRequest.model_validate(body)
            result = await state.openai_serving_chat.create_chat_completion(
                req, sub_req
            )
        else:
            raise BackendError(f"Unsupported internal vLLM path: {path}")

        if _is_vllm_error(result):
            raise UpstreamStatusError(result.error.code, result.error.message)
        if hasattr(result, "model_dump"):
            return result.model_dump()
        raise BackendError("Unexpected response type from vLLM handler")

    return post


class DecideEndpointPlugin:
    """Register POST /v1/decisions and GET /v1/models/{model} on vLLM's server."""

    name = "decide_gateway"
    required_tasks = ("generate",)

    def attach_router(self, app: FastAPI) -> None:
        validate_json_request, with_cancellation, load_aware_call = (
            _vllm_route_helpers()
        )
        router = APIRouter()

        @router.get("/v1/models/{model:path}")
        async def retrieve_model(model: str, raw_request: Request):
            engine: Engine | None = getattr(
                raw_request.app.state, "decide_engine", None
            )
            if engine is None:
                return error(
                    501,
                    "Decisions plugin is not initialized on this server",
                    code="not_implemented",
                )
            try:
                resolved = engine.resolve_model(model)
            except UnknownModel as exc:
                return error(404, str(exc), "model", "model_not_found")

            models_handler = getattr(
                raw_request.app.state, "openai_serving_models", None
            )
            if models_handler is not None:
                available = await models_handler.show_available_models()
                cards = getattr(available, "data", ())
                for card in cards:
                    if getattr(card, "id", None) == model:
                        return JSONResponse(content=card.model_dump())
                for card in cards:
                    if getattr(card, "id", None) == resolved:
                        return JSONResponse(
                            content={
                                "id": model,
                                "object": "model",
                                "created": getattr(card, "created", 0),
                                "owned_by": getattr(card, "owned_by", "vllm"),
                            }
                        )
            return JSONResponse(
                content={
                    "id": model,
                    "object": "model",
                    "created": 0,
                    "owned_by": "vllm",
                }
            )

        @router.post(
            "/v1/decisions",
            dependencies=[Depends(validate_json_request)],
            response_model=Decision,
        )
        @with_cancellation
        @load_aware_call
        async def create_decision(
            payload: Annotated[Any, Body()],
            raw_request: Request,
        ):
            engine: Engine | None = getattr(
                raw_request.app.state, "decide_engine", None
            )
            if engine is None:
                return error(
                    501,
                    "Decisions plugin is not initialized on this server",
                    code="not_implemented",
                )

            try:
                decision_request = DecisionRequest.model_validate(payload)
            except ValidationError as exc:
                issue = exc.errors()[0]
                field = ".".join(str(key) for key in issue["loc"])
                return error(
                    400,
                    f"Invalid {field or 'request'}: {issue['msg']}",
                    field or None,
                )

            token = _current_request.set(raw_request)
            try:
                result = await engine.decide(decision_request)
            except UnknownModel as exc:
                return error(404, str(exc), "model", "model_not_found")
            except UpstreamStatusError as exc:
                if exc.status_code == 400:
                    return error(
                        400,
                        "vLLM rejected the prompt. Check the context length and model settings.",
                    )
                if exc.status_code in (429, 503):
                    return error(exc.status_code, "vLLM is busy")
                return error(502, exc.message)
            except BackendError as exc:
                return error(502, str(exc))
            finally:
                _current_request.reset(token)

            return JSONResponse(content=result.model_dump())

        app.include_router(router)

    async def init_state(self, engine_client: Any, state: Any, args: Any) -> None:
        if engine_client is None:
            state.decide_engine = None
            return
        serving_chat = getattr(state, "openai_serving_chat", None)
        serving_tokenization = getattr(state, "serving_tokenization", None)
        serving_models = getattr(state, "openai_serving_models", None)
        if (
            serving_chat is None
            or serving_tokenization is None
            or serving_models is None
        ):
            logger.warning(
                "decide_gateway plugin disabled: missing chat, tokenization, or model handlers"
            )
            state.decide_engine = None
            return

        served_models = [
            base.name for base in getattr(serving_models, "base_model_paths", ())
        ]
        env_model = os.getenv("VLLM_MODEL")
        if env_model and env_model in served_models:
            primary_model = env_model
        else:
            primary_model = serving_models.model_name()
            if primary_model not in served_models:
                served_models.insert(0, primary_model)

        temperature = float(os.getenv("DECIDE_TEMPERATURE", "2.18"))
        prewarm = os.getenv("DECIDE_PREWARM") == "1"
        max_concurrency = _resolve_max_concurrency(args)
        aliases = _parse_aliases(os.getenv("DECIDE_MODEL_ALIASES"))

        post = getattr(state, "decide_post_override", None) or _make_inprocess_post(
            state
        )
        state.decide_engine = Engine(
            post,
            model=primary_model,
            temperature=temperature,
            prewarm=prewarm,
            max_concurrency=max_concurrency,
            served_models=served_models,
            aliases=aliases,
        )
        logger.info(
            "decide_gateway plugin ready (model=%s, served=%s, aliases=%s, T=%.2f, max_concurrency=%d)",
            primary_model,
            served_models,
            list(aliases),
            temperature,
            max_concurrency,
        )
