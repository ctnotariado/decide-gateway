"""Run a Noty example directly on vLLM, or exercise the HTTP adapter via the SDK."""

import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from time import perf_counter

import httpx2 as httpx
from openai import AsyncOpenAI
from openai.types.decision_create_params import DecisionCreateParams

from decide import DecisionRequest, Engine

EXAMPLE: DecisionCreateParams = {
    "model": "qwen4",
    "input": "Es la tercera vez que llamo y nadie me soluciona nada. Pásame con un responsable.",
    "questions": [
        {
            "type": "choice",
            "name": "intencion",
            "instructions": "¿Cuál es la intención principal del llamante?",
            "choices": [
                {"value": "informacion", "description": "Solicitar información"},
                {"value": "transferencia", "description": "Hablar con una persona"},
                {"value": "recado", "description": "Dejar un mensaje"},
                {"value": "despedida", "description": "Finalizar la llamada"},
                {"value": "otro"},
            ],
        },
        {
            "type": "predicate",
            "name": "enfadado",
            "instructions": "¿El llamante muestra enfado o frustración?",
        },
        {
            "type": "score",
            "name": "urgencia",
            "instructions": "¿Qué nivel de urgencia expresa el llamante?",
            "levels": [
                {"label": label}
                for label in ["Ninguna", "Baja", "Media", "Alta", "Crítica"]
            ],
        },
    ],
}


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url", default="http://127.0.0.1:8000", help="URL de vLLM sin /v1"
    )
    parser.add_argument("--model", default="qwen4")
    parser.add_argument("--input", default=EXAMPLE["input"])
    parser.add_argument("--temperature", type=float, default=2.18)
    parser.add_argument("--prewarm", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--sdk", metavar="BASE_URL", help="URL del gateway con /v1")
    args = parser.parse_args()
    payload: DecisionCreateParams = {
        **EXAMPLE,
        "input": args.input,
        "model": args.model,
    }
    diagnostics = []
    if args.sdk:
        if args.prewarm or args.debug or args.temperature != 2.18:
            parser.error(
                "Las opciones de diagnóstico y calibración requieren el modo directo"
            )
        async with AsyncOpenAI(
            base_url=args.sdk,
            api_key="local",
            max_retries=0,
            _strict_response_validation=True,
        ) as client:
            start = perf_counter()
            result = await client.decisions.create(**payload)
    else:
        async with httpx.AsyncClient(base_url=args.url, timeout=120) as client:
            engine = Engine(
                client, args.model, temperature=args.temperature, prewarm=args.prewarm
            )
            start = perf_counter()
            result = await engine.decide(
                DecisionRequest.model_validate(payload), diagnostics=diagnostics
            )
    elapsed = (perf_counter() - start) * 1000
    print(result.model_dump_json(indent=2))
    if args.debug:
        details = {
            "temperature": args.temperature,
            "elapsed_ms": elapsed,
            "reads": [
                {"name": a.name, **asdict(r)}
                for a, r in zip(result.answers, diagnostics, strict=True)
            ],
        }
        print(json.dumps(details, indent=2), file=sys.stderr)
    else:
        print(f"Tiempo total: {elapsed:.1f} ms", file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(main())
