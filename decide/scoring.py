"""One-token readout and temperature scaling, independent of transport."""

import math

from .schemas import Choice, Predicate, Question, Score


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
        raise ValueError(f"Faltan logprobs de {sorted(missing)}")
    scores = {label: raw[key] for key, label in labels.items()}
    if any(
        type(x) not in (int, float) or not math.isfinite(x) or x > 0
        for x in scores.values()
    ):
        raise ValueError("Logprobs inválidos")
    mass = math.fsum(map(math.exp, scores.values()))
    if mass > 1.0001:
        raise ValueError(f"Masa de etiquetas inválida: {mass}")
    return scores, min(mass, 1.0), labels.get(step["token"])


def answer(
    question: Question, logprobs: dict[str, float], mass: float, temperature: float
) -> dict:
    if mass == 0:
        return {"type": "refusal", "name": question.name}

    peak = max(logprobs.values())
    weights = [math.exp((x - peak) / temperature) for x in logprobs.values()]
    total = math.fsum(weights)
    probabilities = [w / total for w in weights]
    result = {"name": question.name, "type": question.type}
    if isinstance(question, Predicate):
        return {**result, "probability": probabilities[0]}

    confidence = max(probabilities) * mass
    if isinstance(question, Choice):
        winner = probabilities.index(max(probabilities))
        return {
            **result,
            "choice": question.choices[winner].value,
            "confidence": confidence,
            "probabilities": [
                {"value": option.value, "probability": p}
                for option, p in zip(question.choices, probabilities, strict=True)
            ],
        }
    if isinstance(question, Score):
        return {
            **result,
            "score": math.fsum(i * p for i, p in enumerate(probabilities)),
            "confidence": confidence,
            "probabilities": [
                {"value": i, "label": level.label, "probability": p}
                for i, (level, p) in enumerate(
                    zip(question.levels, probabilities, strict=True)
                )
            ],
        }
    raise TypeError("Unknown question type")
