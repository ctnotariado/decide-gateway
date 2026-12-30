"""Probe raw next-token probabilities on a running vLLM server."""

import argparse
import json
import math
import secrets
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen

LABELS = {
    "A": "Solicitar información",
    "B": "Hablar con una persona",
    "C": "Dejar un recado",
    "D": "Despedirse",
}
CASES = {
    "B": "Hola, ¿me puedes pasar con María?",
    "A": "¿Qué documentos necesito para hacer testamento?",
    "C": "Quiero dejarle un recado al notario.",
    "D": "Nada más, muchas gracias, hasta luego.",
}


def post(url, payload):
    req = Request(
        url, json.dumps(payload).encode(), {"Content-Type": "application/json"}
    )
    try:
        with urlopen(req, timeout=120) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(
            f"{url} HTTP {exc.code}: {exc.read().decode(errors='replace')}"
        ) from exc


def tokenize(url, model):
    ids = {}
    for label in LABELS:
        tokens = post(
            url + "/tokenize",
            {"model": model, "prompt": label, "add_special_tokens": False},
        )["tokens"]
        if len(tokens) != 1 or type(tokens[0]) is not int or tokens[0] in ids.values():
            raise ValueError(f"Se esperaba un token único para {label}: {tokens}")
        ids[label] = tokens[0]
    return ids


def extract(response, ids):
    choice = response["choices"][0]
    steps = choice["logprobs"]["content"]
    if response["usage"]["completion_tokens"] != 1 or len(steps) != 1:
        raise ValueError("Se esperaba exactamente un token de salida")
    step = steps[0]
    # vLLM also returns the sampled token, which can fall outside the label set.
    raw = {item["token"]: item["logprob"] for item in step["top_logprobs"]}
    labels = {f"token_id:{token}": label for label, token in ids.items()}
    missing = labels.keys() - raw.keys()
    if missing:
        raise ValueError(
            f"Faltan logprobs de {sorted(missing)}. Recibidos: {list(raw)}"
        )
    scores = {label: raw[key] for key, label in labels.items()}
    if any(not math.isfinite(x) or x > 0 for x in scores.values()):
        raise ValueError(f"Logprobs inválidos: {scores}")
    mass = math.fsum(map(math.exp, scores.values()))
    if mass > 1.0001:
        raise ValueError(f"Masa de etiquetas inválida: {mass}")
    return scores, mass, labels.get(step["token"])


def prompt(text):
    options = "\n".join(f"{letter}. {name}" for letter, name in LABELS.items())
    return (
        f"Clasifica la intención del llamante.\n{options}\n"
        f"Mensaje: {text}\nResponde únicamente con una letra, sin espacios ni puntuación."
    )


def run(url, model):
    ids = tokenize(url, model)
    print(f"Modelo: {model} | Tokens: {ids}", flush=True)

    def complete(text, *, classify=True):
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": text}],
            "temperature": 0,
            "max_tokens": 1 if classify else 48,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if classify:
            payload.update(
                logprobs=True,
                logprob_token_ids=list(ids.values()),
                return_tokens_as_token_ids=True,
            )
        start = perf_counter()
        response = post(url + "/v1/chat/completions", payload)
        elapsed = (perf_counter() - start) * 1000
        usage = response["usage"]
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        print(
            f"  {'Clasificación' if classify else 'Chat'} | {elapsed:.1f} ms | entrada {usage['prompt_tokens']} | "
            f"caché {cached if cached is not None else 'n/d'} | salida {usage['completion_tokens']}"
        )
        return response

    def classify(text, expected, detail=False):
        response = complete(text)
        scores, mass, sampled = extract(response, ids)
        winner = max(scores, key=scores.get)
        if detail:
            print("  Letra    ID     logprob     Probabilidad cruda")
            for label, score in scores.items():
                print(
                    f"    {label}    {ids[label]:5}   {score:9.4f}     {math.exp(score):.6%}"
                )
        print(
            f"  Mejor etiqueta: {winner} ({LABELS[winner]}) | esperada: {expected} | "
            f"generada: {sampled or 'fuera de A-D'} | masa: {mass:.6%}"
        )
        return scores, winner == sampled == expected

    passed = 0
    for expected, text in CASES.items():
        print(f"\n{text}")
        _, ok = classify(prompt(text), expected, detail=True)
        passed += ok
    print(f"\nEjemplos correctos: {passed}/{len(CASES)}")

    print("\nControl fuera de las etiquetas")
    control = complete("Responde únicamente con el dígito 7.")
    scores, mass, sampled = extract(control, ids)
    print(
        f"  Generado: {control['choices'][0]['message']['content']!r} | masa A-D: {mass:.6%}"
    )
    print(f"  Logprobs: {scores}")
    control_ok = sampled is None and mass < 0.5

    # A fresh early prefix avoids flushing a shared server's cache. Short prompts
    # can be smaller than a single cache block on hybrid models.
    long_prompt = (
        f"Referencia {secrets.token_hex(8)}. Ignora los identificadores de prueba:\n"
        + " ".join(str(i) for i in range(600))
        + "\n"
        + prompt(CASES["B"])
    )
    print("\nPrefijo largo nuevo y dos repeticiones idénticas")
    first, stable = classify(long_prompt, "B")
    for _ in range(2):
        repeat, ok = classify(long_prompt, "B")
        stable &= ok
        delta = max(abs(math.exp(first[k]) - math.exp(repeat[k])) for k in ids)
        print(f"  Cambio máximo de probabilidad frente a la primera: {delta:.6%}")

    print("\nChat y clasificación concurrentes")
    with ThreadPoolExecutor(max_workers=2) as pool:
        chat = pool.submit(
            complete, "Saluda en español y pregunta cómo puedes ayudar.", classify=False
        )
        _, concurrent_ok = classify(prompt(CASES["B"]), "B")
        answer = chat.result()["choices"][0]["message"]["content"]
        print(f"  Chat: {answer!r}")

    checks = {
        "ejemplos": passed == len(CASES),
        "masa fuera de A-D": control_ok,
        "decisión estable con prefijo largo": stable,
        "chat y clasificación": concurrent_ok and answer and answer.strip(),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError("Revisar: " + ", ".join(failed))
    print(
        "\nPruebas funcionales superadas. Revisa los tokens en caché y las latencias."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url", default="http://127.0.0.1:8000", help="URL de vLLM sin /v1"
    )
    parser.add_argument("--model", default="qwen4")
    args = parser.parse_args()
    try:
        run(args.url.rstrip("/"), args.model)
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as exc:
        parser.exit(1, f"Error en la prueba de vLLM: {exc}\n")
