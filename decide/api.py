"""Local HTTP adapter for OpenAI Decisions and Pipecat clients."""

import os
from contextlib import asynccontextmanager

import httpx2 as httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .engine import Engine, UnknownModel
from .inference import BackendError, UpstreamStatusError
from .schemas import Decision, DecisionRequest


def error(status: int, message: str, param: str | None = None, code: str | None = None):
    return JSONResponse(
        status_code=status,
        content={
            "error": {
                "message": message,
                "type": "invalid_request_error" if status < 500 else "server_error",
                "param": param,
                "code": code,
            }
        },
    )


def create_app(engine: Engine | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        if engine is not None:
            yield
            return
        async with httpx.AsyncClient(
            base_url=os.getenv("VLLM_URL", "http://127.0.0.1:8000"), timeout=120
        ) as client:
            app.state.engine = Engine(
                client,
                model=os.getenv("VLLM_MODEL", "qwen4"),
                temperature=float(os.getenv("DECIDE_TEMPERATURE", "2.18")),
                prewarm=os.getenv("DECIDE_PREWARM") == "1",
                max_concurrency=int(os.getenv("DECIDE_MAX_CONCURRENCY", "4")),
            )
            yield

    app = FastAPI(lifespan=lifespan)
    app.state.engine = engine

    @app.exception_handler(RequestValidationError)
    async def invalid_body(_: Request, exc: RequestValidationError):
        issue = exc.errors()[0]
        field = ".".join(str(key) for key in issue["loc"][1:])
        return error(
            400, f"Invalid {field or 'request'}: {issue['msg']}", field or None
        )

    @app.exception_handler(UnknownModel)
    async def missing_model(_: Request, exc: UnknownModel):
        return error(404, str(exc), "model", "model_not_found")

    @app.exception_handler(UpstreamStatusError)
    async def upstream_status(_: Request, exc: UpstreamStatusError):
        if exc.status_code == 400:
            return error(
                400,
                "vLLM rejected the prompt. Check the context length and model settings.",
            )
        if exc.status_code in (429, 503):
            return error(exc.status_code, "vLLM is busy")
        return error(502, exc.message)

    @app.exception_handler(BackendError)
    async def invalid_result(_: Request, exc: BackendError):
        return error(502, str(exc))

    @app.exception_handler(httpx.HTTPError)
    async def upstream_error(_: Request, exc: httpx.HTTPError):
        if isinstance(exc, httpx.TimeoutException):
            return error(504, "vLLM timed out")
        if isinstance(exc, httpx.HTTPStatusError):
            if exc.response.status_code == 400:
                return error(
                    400,
                    "vLLM rejected the prompt. Check the context length and model settings.",
                )
            if exc.response.status_code in (429, 503):
                return error(exc.response.status_code, "vLLM is busy")
        return error(502, "Cannot obtain a response from vLLM")

    @app.get("/v1/models/{model}")
    async def retrieve_model(model: str):
        app.state.engine.check_model(model)
        return {"id": model, "object": "model", "created": 0, "owned_by": "local"}

    @app.post("/v1/decisions")
    async def decisions(body: DecisionRequest) -> Decision:
        return await app.state.engine.decide(body)

    return app
