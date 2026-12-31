"""Run Decision Bench v4 (949 text-only rows) against vLLM via decide.Engine."""

import argparse
import asyncio
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import httpx2 as httpx

from decide import DecisionRequest, Engine
from decide.inference import Readout

CORPUS_URL = (
    "https://huggingface.co/datasets/atlanai/decision-bench/resolve/main/test.jsonl"
)
CORPUS_SHA256 = "7ad4fdd7c6b04a0b17ad6630407e28ed60a1c7e1ac74aa7862d8f601883df05a"
REF_BASE_URL = (
    "https://raw.githubusercontent.com/atlanai/decision-bench/main/results/bench-v4"
)
DEFAULT_REFS = (
    "mobius-1",
    "microsoft-decision-1.1",
    "gemini-decision-2",
    "pplx-decider-v1.1-27b",
    "gpt-6-luna",
    "cloudflare-clef-2",
    "claude-haiku-4.5",
    "gpt-6-luna-decisions",
    "bielik-one-4b-r1",
    "qwen3-32b",
)


def _maybe_json(value):
    return json.loads(value) if isinstance(value, str) else value


def parse_row(raw: dict) -> dict:
    row = dict(raw)
    row["assets"] = _maybe_json(row.get("assets") or [])
    row["questions"] = _maybe_json(row["questions"])
    row["state"] = _maybe_json(row["state"])
    return row


def load_text_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        row = parse_row(json.loads(line))
        if not row["assets"]:
            rows.append(row)
    return rows


def download_file(url: str, dest: Path, expected_sha256: str | None = None) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with (
        httpx.Client(follow_redirects=True, timeout=120.0) as client,
        client.stream("GET", url) as resp,
    ):
        resp.raise_for_status()
        digest = hashlib.sha256()
        with tmp.open("wb") as fout:
            for chunk in resp.iter_bytes():
                fout.write(chunk)
                digest.update(chunk)
    if expected_sha256 and digest.hexdigest() != expected_sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA-256 mismatch for {url}: got {digest.hexdigest()}, expected {expected_sha256}"
        )
    tmp.replace(dest)
    return dest


def ensure_corpus(cache_dir: Path, rows_arg: str | None) -> Path:
    if rows_arg:
        return Path(rows_arg)
    dest = cache_dir / "test.jsonl"
    if not dest.exists():
        print(f"Downloading Decision Bench v4 corpus to {dest}...", flush=True)
        download_file(CORPUS_URL, dest, expected_sha256=CORPUS_SHA256)
    return dest


def ensure_refs(cache_dir: Path, models: tuple[str, ...]) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    ref_dir = cache_dir / "refs"
    for model in models:
        dest = ref_dir / f"{model}.jsonl"
        if not dest.exists():
            url = f"{REF_BASE_URL}/{model}/predictions.jsonl"
            try:
                download_file(url, dest)
            except (httpx.HTTPError, OSError, RuntimeError) as exc:
                print(f"Warning: could not fetch reference {model}: {exc}", flush=True)
                continue
        paths[model] = dest
    return paths


def build_request(row: dict, model: str) -> DecisionRequest:
    q = row["questions"][0]
    return DecisionRequest.model_validate(
        {
            "model": model,
            "input": [
                {
                    "role": "user",
                    "content": [{"type": "input_json", "data": row["state"]}],
                }
            ],
            "questions": [
                {
                    "type": "choice",
                    "name": q["id"],
                    "instructions": q["instructions"] + "\n" + q["ask"],
                    "choices": [
                        {"value": k, "description": q["options"][k]}
                        for k in q["option_order"]
                    ],
                }
            ],
        }
    )


async def evaluate_one(
    engine: Engine, row: dict, model: str, temperature: float
) -> dict:
    q = row["questions"][0]
    gold = q["gold"]
    option_order = q["option_order"]
    req = build_request(row, model)
    reads: list[Readout] = []
    t0 = time.perf_counter()
    try:
        decision = await engine.decide(req, diagnostics=reads)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        ans = decision.answers[0]
        read = reads[0]
        if ans.type == "refusal":
            pred = None
            conf = 0.0
            probs = {}
        elif ans.type == "choice":
            pred = ans.choice
            conf = ans.confidence
            probs = {p.value: p.probability for p in ans.probabilities}
        else:
            raise ValueError(f"Expected a choice, received {ans.type}")
        return {
            "row_id": row["id"],
            "category": row["category"],
            "category_name": row.get("category_name"),
            "task": row.get("task"),
            "task_name": row.get("task_name"),
            "gold": gold,
            "option_order": option_order,
            "answer": pred,
            "correct": pred == gold,
            "confidence": conf,
            "probabilities": probs,
            "raw_logprobs": read.raw_logprobs,
            "label_mass": read.label_mass,
            "generated_token": read.generated_token,
            "prompt_tokens": read.prompt_tokens,
            "cached_tokens": read.cached_tokens,
            "completion_tokens": read.completion_tokens,
            "vllm_latency_ms": read.latency_ms,
            "latency_ms": wall_ms,
            "temperature": temperature,
            "error": None,
        }
    except (httpx.HTTPError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "row_id": row["id"],
            "category": row["category"],
            "category_name": row.get("category_name"),
            "task": row.get("task"),
            "task_name": row.get("task_name"),
            "gold": gold,
            "option_order": option_order,
            "answer": None,
            "correct": False,
            "confidence": 0.0,
            "probabilities": {},
            "raw_logprobs": {},
            "label_mass": 0.0,
            "generated_token": None,
            "prompt_tokens": None,
            "cached_tokens": None,
            "completion_tokens": None,
            "vllm_latency_ms": None,
            "latency_ms": wall_ms,
            "temperature": temperature,
            "error": f"{type(exc).__name__}: {exc}",
        }


async def run_inference(
    text_rows: list[dict],
    *,
    url: str,
    model: str,
    temperature: float,
    concurrency: int,
    out_path: Path,
    overwrite: bool,
) -> list[dict]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_by_id: dict[str, dict] = {}
    if out_path.exists() and not overwrite:
        for line in out_path.open(encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                done_by_id[rec["row_id"]] = rec

    remaining = [r for r in text_rows if r["id"] not in done_by_id]
    print(
        f"Decision Bench v4 text rows: {len(text_rows)} | "
        f"Cached: {len(done_by_id)} | Remaining: {len(remaining)} | "
        f"Concurrency: {concurrency}",
        flush=True,
    )
    if not remaining:
        return [done_by_id[r["id"]] for r in text_rows if r["id"] in done_by_id]

    mode = "w" if overwrite else "a"
    async with httpx.AsyncClient(base_url=url, timeout=120.0) as client:
        engine = Engine(client, model, temperature=temperature, prewarm=False)
        await engine.decide(build_request(remaining[0], model))
        print("Warmup complete.", flush=True)

        sem = asyncio.Semaphore(concurrency)
        write_lock = asyncio.Lock()
        completed = 0
        correct = 0
        errors = 0
        t0 = time.perf_counter()

        with out_path.open(mode, encoding="utf-8") as fout:

            async def worker(row: dict) -> None:
                nonlocal completed, correct, errors
                async with sem:
                    rec = await evaluate_one(engine, row, model, temperature)
                async with write_lock:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done_by_id[rec["row_id"]] = rec
                    completed += 1
                    if rec["correct"]:
                        correct += 1
                    if rec["error"]:
                        errors += 1
                    if completed % 50 == 0 or completed == len(remaining):
                        elapsed = time.perf_counter() - t0
                        rate = completed / elapsed if elapsed > 0 else 0.0
                        eta = (len(remaining) - completed) / rate if rate > 0 else 0.0
                        print(
                            f"[{completed:3d}/{len(remaining)}] "
                            f"acc={correct / completed * 100:5.2f}% errs={errors} "
                            f"rate={rate:.2f} rows/s elapsed={elapsed:.1f}s eta={eta:.0f}s",
                            flush=True,
                        )

            async with asyncio.TaskGroup() as group:
                for row in remaining:
                    group.create_task(worker(row))

    return [done_by_id[r["id"]] for r in text_rows if r["id"] in done_by_id]


def percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = (len(s) - 1) * p / 100.0
    lo = math.floor(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def wilson95(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def softmax_from_logprobs(
    raw_logprobs: dict[str, float], option_order: list[str], temp: float
) -> dict[str, float]:
    labels = [chr(65 + i) for i in range(len(option_order))]
    vals = [raw_logprobs[lbl] for lbl in labels]
    peak = max(vals)
    ws = [math.exp((v - peak) / temp) for v in vals]
    tot = math.fsum(ws)
    return {opt: w / tot for opt, w in zip(option_order, ws, strict=True)}


def compute_metrics(
    records: list[dict],
    rows_by_id: dict[str, dict],
    temp_override: float | None = None,
) -> dict:
    n = len(records)
    correct = 0
    errors = 0
    brier_sum = 0.0
    brier_n = 0
    logloss_sum = 0.0
    logloss_n = 0
    bins_conf = [0.0] * 10
    bins_acc = [0.0] * 10
    bins_cnt = [0] * 10

    latencies: list[float] = []
    vllm_latencies: list[float] = []
    masses: list[float] = []
    prompt_tokens: list[int] = []
    cached_tokens: list[int] = []

    by_cat: dict[str, list[bool]] = defaultdict(list)
    by_task: dict[str, list[dict]] = defaultdict(list)
    task_preds: dict[str, list[tuple[str, str]]] = defaultdict(list)

    eps = 1e-12
    for r in records:
        rid = r["row_id"]
        row = rows_by_id[rid]
        cat = row["category"]
        task = row.get("task") or "unknown"
        q = row["questions"][0]
        gold = q["gold"]
        options = q["option_order"]

        if r.get("error"):
            errors += 1
            by_cat[cat].append(False)
            by_task[task].append({"ok": False, "mass": 0.0})
            task_preds[task].append((gold, "__ERROR__"))
            continue

        if temp_override is not None and r.get("raw_logprobs"):
            probs = softmax_from_logprobs(r["raw_logprobs"], options, temp_override)
            pred = max(probs.items(), key=lambda kv: kv[1])[0]
            is_ok = pred == gold
        else:
            probs = r.get("probabilities") or {}
            pred = r.get("answer")
            is_ok = bool(r.get("correct"))

        if is_ok:
            correct += 1
        by_cat[cat].append(is_ok)
        by_task[task].append({"ok": is_ok, "mass": r.get("label_mass")})
        task_preds[task].append((gold, str(pred)))

        if r.get("latency_ms") is not None:
            latencies.append(float(r["latency_ms"]))
        if r.get("vllm_latency_ms") is not None:
            vllm_latencies.append(float(r["vllm_latency_ms"]))
        if r.get("label_mass") is not None:
            masses.append(float(r["label_mass"]))
        if r.get("prompt_tokens") is not None:
            prompt_tokens.append(int(r["prompt_tokens"]))
        if r.get("cached_tokens") is not None:
            cached_tokens.append(int(r["cached_tokens"]))

        if probs and all(opt in probs for opt in options):
            p_gold = max(min(float(probs[gold]), 1.0), eps)
            logloss_sum += -math.log(p_gold)
            logloss_n += 1

            brier = math.fsum(
                (float(probs[opt]) - (1.0 if opt == gold else 0.0)) ** 2
                for opt in options
            )
            brier_sum += brier
            brier_n += 1

            top_p = max(float(probs[opt]) for opt in options)
            b = min(int(top_p * 10), 9)
            bins_cnt[b] += 1
            bins_conf[b] += top_p
            bins_acc[b] += 1.0 if is_ok else 0.0

    ece = None
    if brier_n > 0:
        ece = (
            math.fsum(
                abs(bins_acc[i] - bins_conf[i]) for i in range(10) if bins_cnt[i] > 0
            )
            / brier_n
        )

    task_f1s = {}
    for task, pairs in task_preds.items():
        labels = sorted({g for g, _ in pairs})
        f1s = []
        for lbl in labels:
            tp = sum(1 for g, p in pairs if g == lbl and p == lbl)
            fp = sum(1 for g, p in pairs if g != lbl and p == lbl)
            fn = sum(1 for g, p in pairs if g == lbl and p != lbl)
            denom = 2 * tp + fp + fn
            f1s.append((2 * tp / denom) if denom > 0 else 0.0)
        task_f1s[task] = sum(f1s) / len(f1s) if f1s else 0.0

    lo, hi = wilson95(correct, n)
    mass_ge_95 = [r for r in records if (r.get("label_mass") or 0.0) >= 0.95]
    mass_lt_50 = [r for r in records if (r.get("label_mass") or 0.0) < 0.50]

    return {
        "rows": n,
        "correct": correct,
        "errors": errors,
        "accuracy": correct / n if n else 0.0,
        "wilson95": [lo, hi],
        "mean_task_macro_f1": (
            sum(task_f1s.values()) / len(task_f1s) if task_f1s else 0.0
        ),
        "brier": brier_sum / brier_n if brier_n else None,
        "log_loss": logloss_sum / logloss_n if logloss_n else None,
        "ece": ece,
        "prob_rows": brier_n,
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "latency_p99_ms": percentile(latencies, 99),
        "vllm_p50_ms": percentile(vllm_latencies, 50),
        "label_mass_mean": (sum(masses) / len(masses)) if masses else None,
        "label_mass_min": min(masses) if masses else None,
        "label_mass_lt_0_95": sum(1 for m in masses if m < 0.95) if masses else None,
        "label_mass_lt_0_50": sum(1 for m in masses if m < 0.50) if masses else None,
        "acc_mass_ge_0_95": (
            sum(1 for r in mass_ge_95 if r.get("correct")) / len(mass_ge_95)
            if mass_ge_95
            else None
        ),
        "acc_mass_lt_0_50": (
            sum(1 for r in mass_lt_50 if r.get("correct")) / len(mass_lt_50)
            if mass_lt_50
            else None
        ),
        "prompt_tokens_mean": (
            sum(prompt_tokens) / len(prompt_tokens) if prompt_tokens else None
        ),
        "prompt_tokens_max": max(prompt_tokens) if prompt_tokens else None,
        "cached_tokens_total": sum(cached_tokens) if cached_tokens else None,
        "by_category": {
            cat: {"correct": sum(v), "rows": len(v), "accuracy": sum(v) / len(v)}
            for cat, v in sorted(by_cat.items())
        },
        "by_task": {
            t: {
                "correct": sum(1 for x in v if x["ok"]),
                "rows": len(v),
                "accuracy": sum(1 for x in v if x["ok"]) / len(v),
                "macro_f1": task_f1s[t],
                "label_mass_mean": (
                    sum(x["mass"] for x in v if x["mass"] is not None)
                    / sum(1 for x in v if x["mass"] is not None)
                    if any(x["mass"] is not None for x in v)
                    else None
                ),
            }
            for t, v in sorted(by_task.items())
        },
    }


def calibrate_cv(records: list[dict], rows_by_id: dict[str, dict]) -> dict:
    valid = [r for r in records if not r.get("error") and r.get("raw_logprobs")]
    if len(valid) < 10:
        return {}
    temps = [round(0.4 + 0.1 * i, 2) for i in range(60)]
    fold_ts: list[float] = []
    cv_recs: list[dict] = []
    for fold in range(5):
        train = [r for i, r in enumerate(valid) if i % 5 != fold]
        val = [r for i, r in enumerate(valid) if i % 5 == fold]
        best_t, best_ll = 1.0, float("inf")
        for t in temps:
            ll = compute_metrics(train, rows_by_id, temp_override=t)["log_loss"]
            if ll is not None and ll < best_ll:
                best_ll = ll
                best_t = t
        fold_ts.append(best_t)
        for r in val:
            options = rows_by_id[r["row_id"]]["questions"][0]["option_order"]
            nr = dict(r)
            nr["probabilities"] = softmax_from_logprobs(
                r["raw_logprobs"], options, best_t
            )
            cv_recs.append(nr)
    err_recs = [r for r in records if r.get("error") or not r.get("raw_logprobs")]
    cv_m = compute_metrics(cv_recs + err_recs, rows_by_id)
    return {
        "fold_best_temperatures": fold_ts,
        "mean_best_temperature": sum(fold_ts) / len(fold_ts),
        "accuracy": cv_m["accuracy"],
        "ece": cv_m["ece"],
        "brier": cv_m["brier"],
        "log_loss": cv_m["log_loss"],
    }


def print_report(
    run_label: str,
    run_records: list[dict],
    rows_by_id: dict[str, dict],
    extra_runs: dict[str, Path],
    ref_paths: dict[str, Path],
    summary_json: Path | None,
) -> None:
    results: dict[str, dict] = {}
    results[run_label] = compute_metrics(run_records, rows_by_id)

    for label, path in extra_runs.items():
        recs = [
            json.loads(line) for line in path.open(encoding="utf-8") if line.strip()
        ]
        recs = [r for r in recs if r["row_id"] in rows_by_id]
        results[label] = compute_metrics(recs, rows_by_id)

    for name, path in ref_paths.items():
        recs = [
            json.loads(line) for line in path.open(encoding="utf-8") if line.strip()
        ]
        recs = [r for r in recs if r["row_id"] in rows_by_id]
        if recs:
            results[name] = compute_metrics(recs, rows_by_id)

    sweep = {}
    if any(r.get("raw_logprobs") for r in run_records):
        for t in (0.75, 1.0, 1.5, 2.0, 2.18, 2.5, 3.0, 3.5):
            m = compute_metrics(run_records, rows_by_id, temp_override=t)
            sweep[str(t)] = {
                "accuracy": m["accuracy"],
                "ece": m["ece"],
                "brier": m["brier"],
                "log_loss": m["log_loss"],
            }
    cv = calibrate_cv(run_records, rows_by_id)

    if summary_json:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(
            json.dumps(
                {"models": results, "temperature_sweep": sweep, "cv_5fold": cv},
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    n_rows = results[run_label]["rows"]
    print(f"\n=== DECISION BENCH v4 ({n_rows} text-only rows) ===")
    ordered = sorted(results.items(), key=lambda kv: kv[1]["accuracy"], reverse=True)
    print(
        f"{'Model':32s} {'Acc%':>7s} {'F1%':>7s} {'ECE':>7s} "
        f"{'Brier':>7s} {'LogLoss':>8s} {'p50ms':>7s} {'Err':>4s}"
    )
    for name, m in ordered:
        ece_s = f"{m['ece']:.4f}" if m["ece"] is not None else "   n/a"
        br_s = f"{m['brier']:.4f}" if m["brier"] is not None else "   n/a"
        ll_s = f"{m['log_loss']:.4f}" if m["log_loss"] is not None else "    n/a"
        p50_s = (
            f"{m['latency_p50_ms']:.0f}" if m["latency_p50_ms"] is not None else "n/a"
        )
        marker = " *" if name == run_label else ""
        print(
            f"{name + marker:32s} {m['accuracy'] * 100:6.2f}% "
            f"{m['mean_task_macro_f1'] * 100:6.2f}% {ece_s:>7s} "
            f"{br_s:>7s} {ll_s:>8s} {p50_s:>7s} {m['errors']:4d}"
        )

    rm = results[run_label]
    if sweep:
        print(f"\n=== TEMPERATURE SWEEP ({run_label}) ===")
        for t, vals in sweep.items():
            print(
                f"  T={float(t):4.2f}  ECE={vals['ece']:.4f}  "
                f"Brier={vals['brier']:.4f}  LogLoss={vals['log_loss']:.4f}"
            )
    if cv:
        print(
            f"  5-fold CV best T={cv['mean_best_temperature']:.2f} "
            f"({cv['fold_best_temperatures']}) -> "
            f"ECE={cv['ece']:.4f}, Brier={cv['brier']:.4f}, LogLoss={cv['log_loss']:.4f}"
        )

    print(f"\n=== BY CATEGORY ({run_label}) ===")
    for cat, stats in rm["by_category"].items():
        parts = [f"{run_label}={stats['accuracy'] * 100:5.1f}%"]
        for comp in [*extra_runs.keys(), "gpt-6-luna-decisions", "mobius-1"]:
            if comp in results and cat in results[comp]["by_category"]:
                val = results[comp]["by_category"][cat]["accuracy"] * 100
                parts.append(f"{comp}={val:5.1f}%")
        print(f"  {cat:12s} (n={stats['rows']:3d}): " + " | ".join(parts))

    print(f"\n=== DIAGNOSTICS ({run_label}) ===")
    if rm["latency_p50_ms"] is not None:
        print(
            f"  Latency: p50={rm['latency_p50_ms']:.1f}ms "
            f"(vLLM p50={rm['vllm_p50_ms']:.1f}ms), "
            f"p95={rm['latency_p95_ms']:.1f}ms, p99={rm['latency_p99_ms']:.1f}ms"
        )
    if rm["label_mass_mean"] is not None:
        acc95 = (
            f"{rm['acc_mass_ge_0_95'] * 100:.2f}%"
            if rm["acc_mass_ge_0_95"] is not None
            else "n/a"
        )
        acc50 = (
            f"{rm['acc_mass_lt_0_50'] * 100:.2f}%"
            if rm["acc_mass_lt_0_50"] is not None
            else "n/a"
        )
        print(
            f"  label_mass: mean={rm['label_mass_mean']:.5f}, "
            f"min={rm['label_mass_min']:.5f}, "
            f"<0.95: {rm['label_mass_lt_0_95']} (acc>=0.95: {acc95}), "
            f"<0.50: {rm['label_mass_lt_0_50']} (acc<0.50: {acc50})"
        )
    if rm["prompt_tokens_mean"] is not None:
        print(
            f"  prompt_tokens: mean={rm['prompt_tokens_mean']:.1f}, "
            f"max={rm['prompt_tokens_max']}, cached_total={rm['cached_tokens_total']}"
        )


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url", default="http://127.0.0.1:8000", help="vLLM URL without /v1"
    )
    parser.add_argument("--model", default="qwen4")
    parser.add_argument("--label", help="Display label for this run")
    parser.add_argument("--temperature", type=float, default=2.18)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0, help="Run only first N rows")
    parser.add_argument(
        "--cache-dir",
        default=str(Path.home() / ".cache" / "decide-gateway" / "decision-bench-v4"),
        help="Cache directory for corpus and reference predictions",
    )
    parser.add_argument("--rows", help="Local path to Decision Bench v4 JSONL")
    parser.add_argument(
        "--out",
        help="Output JSONL path (default: <cache-dir>/runs/<model>.jsonl)",
    )
    parser.add_argument("--summary-json", help="Optional JSON summary output path")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--analyze-only",
        metavar="JSONL",
        help="Skip inference and analyze an existing run JSONL",
    )
    parser.add_argument(
        "--compare-with",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="Compare against another local JSONL run",
    )
    parser.add_argument(
        "--no-compare",
        action="store_true",
        help="Do not download or compare against published reference models",
    )
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    corpus_path = ensure_corpus(cache_dir, args.rows)
    text_rows = load_text_rows(corpus_path)
    if args.limit:
        text_rows = text_rows[: args.limit]
    rows_by_id = {r["id"]: r for r in text_rows}

    run_label = args.label or f"{args.model} (T={args.temperature:g})"
    if args.analyze_only:
        out_path = Path(args.analyze_only)
        run_records = [
            json.loads(line)
            for line in out_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        run_records = [r for r in run_records if r["row_id"] in rows_by_id]
    else:
        out_path = (
            Path(args.out) if args.out else cache_dir / "runs" / f"{args.model}.jsonl"
        )
        run_records = await run_inference(
            text_rows,
            url=args.url,
            model=args.model,
            temperature=args.temperature,
            concurrency=max(1, args.concurrency),
            out_path=out_path,
            overwrite=args.overwrite,
        )

    extra_runs: dict[str, Path] = {}
    for item in args.compare_with:
        if "=" not in item:
            parser.error(f"--compare-with expects LABEL=PATH, got {item!r}")
        lbl, p = item.split("=", 1)
        extra_runs[lbl] = Path(p)

    ref_paths = {} if args.no_compare else ensure_refs(cache_dir, DEFAULT_REFS)
    print_report(
        run_label,
        run_records,
        rows_by_id,
        extra_runs,
        ref_paths,
        Path(args.summary_json) if args.summary_json else None,
    )


if __name__ == "__main__":
    asyncio.run(main())
