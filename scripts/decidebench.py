"""Run DecideBench v2 (450 items / 225 contrastive pairs) against vLLM via decide.Engine."""

import argparse
import asyncio
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import httpx2 as httpx

from decide import DecisionRequest, Engine
from decide.inference import Readout

RAW_BASE = "https://raw.githubusercontent.com/choyiny/decidebench/main"
CATEGORIES = (
    "action_review",
    "agent_routing",
    "claim_support",
    "content_moderation",
    "email_triage",
    "returns_policy",
    "rollout_gate",
    "support_intent",
    "ticket_triage",
)
DEFAULT_REFS = (
    "claude-opus-4-8",
    "gemini-decision-2",
    "jev-116",
    "pplx-decider-v1-3",
    "gemini-decision-1",
    "ms-decision-1-1",
    "yev3-35b-a3b",
    "nemotron-3-5-decision",
    "openai-decisions",
    "clef-2",
    "yev2-qwen36-35b-a3b-nvfp4",
    "pplx-decider-flash-v1-3",
)
FEWSHOT_HEADER = (
    "Solved examples of this decision (the inputs below are not the input to decide):"
)


def download_file(url: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with (
        httpx.Client(follow_redirects=True, timeout=120.0) as client,
        client.stream("GET", url) as resp,
    ):
        resp.raise_for_status()
        with tmp.open("wb") as fout:
            for chunk in resp.iter_bytes():
                fout.write(chunk)
    tmp.replace(dest)
    return dest


def ensure_dataset(cache_dir: Path) -> tuple[list[dict], dict[tuple, list[dict]]]:
    data_dir = cache_dir / "data"
    ex_dir = cache_dir / "examples"
    items: list[dict] = []
    examples: list[dict] = []
    for cat in CATEGORIES:
        dp = download_file(f"{RAW_BASE}/data/v2/{cat}.jsonl", data_dir / f"{cat}.jsonl")
        for line in dp.open(encoding="utf-8"):
            if line.strip():
                items.append(json.loads(line))
        ep = download_file(
            f"{RAW_BASE}/data/v2/examples/{cat}.jsonl", ex_dir / f"{cat}.jsonl"
        )
        for line in ep.open(encoding="utf-8"):
            if line.strip():
                examples.append(json.loads(line))

    def tkey(it: dict) -> tuple:
        return (
            it["category"],
            it["question"],
            tuple((o["key"], o["description"]) for o in it["options"]),
        )

    pool: dict[tuple, list[dict]] = defaultdict(list)
    for ex in examples:
        pool[tkey(ex)].append(ex)
    return items, pool


def ensure_refs(cache_dir: Path, models: tuple[str, ...]) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    ref_dir = cache_dir / "refs"
    for model in models:
        dest = ref_dir / f"{model}.jsonl"
        if not dest.exists():
            try:
                download_file(f"{RAW_BASE}/results/v2/{model}.jsonl", dest)
            except (httpx.HTTPError, OSError, RuntimeError) as exc:
                print(f"Warning: could not fetch reference {model}: {exc}", flush=True)
                continue
        paths[model] = dest
    return paths


def template_key(item: dict) -> tuple:
    return (
        item["category"],
        item["question"],
        tuple((o["key"], o["description"]) for o in item["options"]),
    )


def format_fewshot(examples: list[dict]) -> str:
    blocks = [
        f"Example {i}.\nInput: {e['state']}\nAnswer: {e['gold']}"
        for i, e in enumerate(examples, 1)
    ]
    return FEWSHOT_HEADER + "\n\n" + "\n\n".join(blocks)


def build_request(
    item: dict, model: str, pool: dict[tuple, list[dict]], *, zero_shot: bool
) -> tuple[DecisionRequest, int]:
    instructions = item["question"]
    shots: list[dict] = []
    if not zero_shot:
        shots = list(pool.get(template_key(item), ()))
        random.Random(item["id"]).shuffle(shots)
        if shots:
            instructions = f"{instructions}\n\n{format_fewshot(shots)}"
    req = DecisionRequest.model_validate(
        {
            "model": model,
            "input": item["state"],
            "questions": [
                {
                    "type": "choice",
                    "name": "decision",
                    "instructions": instructions,
                    "choices": [
                        {"value": o["key"], "description": o["description"]}
                        for o in item["options"]
                    ],
                }
            ],
        }
    )
    return req, len(shots)


async def evaluate_one(
    engine: Engine,
    item: dict,
    model: str,
    temperature: float,
    pool: dict[tuple, list[dict]],
    *,
    zero_shot: bool,
) -> dict:
    req, n_shots = build_request(item, model, pool, zero_shot=zero_shot)
    reads: list[Readout] = []
    t0 = time.perf_counter()
    try:
        decision = await engine.decide(req, diagnostics=reads)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        ans = decision.answers[0]
        read = reads[0]
        if ans.type == "refusal":
            key = None
            conf = 0.0
            probs = {}
        elif ans.type == "choice":
            key = ans.choice
            conf = ans.confidence
            probs = {p.value: p.probability for p in ans.probabilities}
        else:
            raise ValueError(f"Expected a choice, received {ans.type}")
        return {
            "item_id": item["id"],
            "pair_id": item["pair_id"],
            "category": item["category"],
            "difficulty": item.get("difficulty"),
            "gold": item["gold"],
            "key": key,
            "correct": key == item["gold"],
            "confidence": conf,
            "probs": probs,
            "raw_logprobs": read.raw_logprobs,
            "label_mass": read.label_mass,
            "generated_token": read.generated_token,
            "input_tokens": read.prompt_tokens,
            "cached_tokens": read.cached_tokens,
            "output_tokens": read.completion_tokens,
            "vllm_latency_ms": read.latency_ms,
            "latency_ms": wall_ms,
            "examples_shown": n_shots,
            "temperature": temperature,
            "error": None,
        }
    except (httpx.HTTPError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "item_id": item["id"],
            "pair_id": item["pair_id"],
            "category": item["category"],
            "difficulty": item.get("difficulty"),
            "gold": item["gold"],
            "key": None,
            "correct": False,
            "confidence": 0.0,
            "probs": {},
            "raw_logprobs": {},
            "label_mass": 0.0,
            "generated_token": None,
            "input_tokens": None,
            "cached_tokens": None,
            "output_tokens": None,
            "vllm_latency_ms": None,
            "latency_ms": wall_ms,
            "examples_shown": n_shots,
            "temperature": temperature,
            "error": f"{type(exc).__name__}: {exc}",
        }


async def run_inference(
    items: list[dict],
    pool: dict[tuple, list[dict]],
    *,
    url: str,
    model: str,
    temperature: float,
    concurrency: int,
    zero_shot: bool,
    out_path: Path,
    overwrite: bool,
) -> list[dict]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_by_id: dict[str, dict] = {}
    if out_path.exists() and not overwrite:
        for line in out_path.open(encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                done_by_id[rec["item_id"]] = rec

    remaining = [it for it in items if it["id"] not in done_by_id]
    mode_lbl = "zero-shot" if zero_shot else "few-shot"
    print(
        f"DecideBench v2 ({mode_lbl}): {len(items)} items | "
        f"Cached: {len(done_by_id)} | Remaining: {len(remaining)} | "
        f"Concurrency: {concurrency}",
        flush=True,
    )
    if not remaining:
        return [done_by_id[it["id"]] for it in items if it["id"] in done_by_id]

    mode = "w" if overwrite else "a"
    async with httpx.AsyncClient(base_url=url, timeout=120.0) as client:
        engine = Engine(client, model, temperature=temperature, prewarm=False)
        warm_req, _ = build_request(remaining[0], model, pool, zero_shot=zero_shot)
        await engine.decide(warm_req)
        print("Warmup complete.", flush=True)

        sem = asyncio.Semaphore(concurrency)
        write_lock = asyncio.Lock()
        completed = 0
        correct = 0
        errors = 0
        t0 = time.perf_counter()

        with out_path.open(mode, encoding="utf-8") as fout:

            async def worker(it: dict) -> None:
                nonlocal completed, correct, errors
                async with sem:
                    rec = await evaluate_one(
                        engine, it, model, temperature, pool, zero_shot=zero_shot
                    )
                async with write_lock:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done_by_id[rec["item_id"]] = rec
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
                for it in remaining:
                    group.create_task(worker(it))

    return [done_by_id[it["id"]] for it in items if it["id"] in done_by_id]


def percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = (len(s) - 1) * p / 100.0
    lo = math.floor(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def softmax_from_logprobs(
    raw_logprobs: dict[str, float], option_keys: list[str], temp: float
) -> dict[str, float]:
    labels = [chr(65 + i) for i in range(len(option_keys))]
    vals = [raw_logprobs[lbl] for lbl in labels]
    peak = max(vals)
    ws = [math.exp((v - peak) / temp) for v in vals]
    tot = math.fsum(ws)
    return {opt: w / tot for opt, w in zip(option_keys, ws, strict=True)}


def compute_metrics(
    records: list[dict],
    items_by_id: dict[str, dict],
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
    input_tokens: list[int] = []
    cached_tokens: list[int] = []

    pair_ok: dict[str, list[bool]] = defaultdict(list)
    by_cat: dict[str, list[bool]] = defaultdict(list)
    by_cat_pairs: dict[str, dict[str, list[bool]]] = defaultdict(
        lambda: defaultdict(list)
    )

    eps = 1e-12
    for r in records:
        iid = r["item_id"]
        if iid not in items_by_id:
            continue
        item = items_by_id[iid]
        gold = item["gold"]
        keys = [o["key"] for o in item["options"]]
        cat = item["category"]
        pid = item["pair_id"]

        if r.get("error"):
            errors += 1
            pair_ok[pid].append(False)
            by_cat[cat].append(False)
            by_cat_pairs[cat][pid].append(False)
            continue

        if temp_override is not None and r.get("raw_logprobs"):
            probs = softmax_from_logprobs(r["raw_logprobs"], keys, temp_override)
            pred = max(probs.items(), key=lambda kv: kv[1])[0]
        else:
            probs = r.get("probs") or {}
            pred = r.get("key")

        is_ok = pred == gold
        if is_ok:
            correct += 1
        pair_ok[pid].append(is_ok)
        by_cat[cat].append(is_ok)
        by_cat_pairs[cat][pid].append(is_ok)

        if r.get("latency_ms") is not None:
            latencies.append(float(r["latency_ms"]))
        if r.get("vllm_latency_ms") is not None:
            vllm_latencies.append(float(r["vllm_latency_ms"]))
        if r.get("label_mass") is not None:
            masses.append(float(r["label_mass"]))
        if r.get("input_tokens") is not None:
            input_tokens.append(int(r["input_tokens"]))
        if r.get("cached_tokens") is not None:
            cached_tokens.append(int(r["cached_tokens"]))

        if probs and all(k in probs for k in keys):
            p_gold = max(min(float(probs[gold]), 1.0), eps)
            logloss_sum += -math.log(p_gold)
            logloss_n += 1

            brier = math.fsum(
                (float(probs[k]) - (1.0 if k == gold else 0.0)) ** 2 for k in keys
            )
            brier_sum += brier
            brier_n += 1

            top_p = max(float(probs[k]) for k in keys)
            b = min(int(top_p * 10), 9)
            bins_cnt[b] += 1
            bins_conf[b] += top_p
            bins_acc[b] += 1.0 if is_ok else 0.0

    complete_pairs = [v for v in pair_ok.values() if len(v) == 2]
    pair_correct = sum(1 for v in complete_pairs if all(v))
    ece = (
        math.fsum(abs(bins_acc[i] - bins_conf[i]) for i in range(10) if bins_cnt[i] > 0)
        / brier_n
        if brier_n > 0
        else None
    )

    cat_summary = {}
    for cat, oks in sorted(by_cat.items()):
        cp = [v for v in by_cat_pairs[cat].values() if len(v) == 2]
        cat_summary[cat] = {
            "rows": len(oks),
            "correct": sum(oks),
            "accuracy": sum(oks) / len(oks),
            "pairs": len(cp),
            "pair_accuracy": (sum(1 for v in cp if all(v)) / len(cp) if cp else 0.0),
        }

    return {
        "rows": n,
        "correct": correct,
        "errors": errors,
        "accuracy": correct / n if n else 0.0,
        "pairs": len(complete_pairs),
        "pair_correct": pair_correct,
        "pair_accuracy": (
            pair_correct / len(complete_pairs) if complete_pairs else 0.0
        ),
        "ece": ece,
        "brier": brier_sum / brier_n if brier_n else None,
        "log_loss": logloss_sum / logloss_n if logloss_n else None,
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "latency_p99_ms": percentile(latencies, 99),
        "vllm_p50_ms": percentile(vllm_latencies, 50),
        "label_mass_mean": (sum(masses) / len(masses)) if masses else None,
        "label_mass_min": min(masses) if masses else None,
        "label_mass_lt_0_95": sum(1 for m in masses if m < 0.95) if masses else None,
        "label_mass_lt_0_50": sum(1 for m in masses if m < 0.50) if masses else None,
        "input_tokens_mean": (
            sum(input_tokens) / len(input_tokens) if input_tokens else None
        ),
        "input_tokens_max": max(input_tokens) if input_tokens else None,
        "cached_tokens_total": sum(cached_tokens) if cached_tokens else None,
        "by_category": cat_summary,
    }


def calibrate_cv(records: list[dict], items_by_id: dict[str, dict]) -> dict:
    valid = [r for r in records if not r.get("error") and r.get("raw_logprobs")]
    # Keep both members of a contrastive pair together, even after a resumed run.
    pairs = sorted({items_by_id[r["item_id"]]["pair_id"] for r in valid})
    if len(valid) < 10 or len(pairs) < 5:
        return {}
    fold_by_pair = {pair: i % 5 for i, pair in enumerate(pairs)}
    folds = [fold_by_pair[items_by_id[r["item_id"]]["pair_id"]] for r in valid]
    temps = [round(0.4 + 0.1 * i, 2) for i in range(60)]
    fold_ts: list[float] = []
    cv_recs: list[dict] = []
    for fold in range(5):
        train = [r for r, f in zip(valid, folds, strict=True) if f != fold]
        val = [r for r, f in zip(valid, folds, strict=True) if f == fold]
        best_t, best_ll = 1.0, float("inf")
        for t in temps:
            ll = compute_metrics(train, items_by_id, temp_override=t)["log_loss"]
            if ll is not None and ll < best_ll:
                best_ll = ll
                best_t = t
        fold_ts.append(best_t)
        for r in val:
            keys = [o["key"] for o in items_by_id[r["item_id"]]["options"]]
            nr = dict(r)
            nr["probs"] = softmax_from_logprobs(r["raw_logprobs"], keys, best_t)
            cv_recs.append(nr)
    err_recs = [r for r in records if r.get("error") or not r.get("raw_logprobs")]
    cv_m = compute_metrics(cv_recs + err_recs, items_by_id)
    return {
        "fold_best_temperatures": fold_ts,
        "mean_best_temperature": sum(fold_ts) / len(fold_ts),
        "accuracy": cv_m["accuracy"],
        "pair_accuracy": cv_m["pair_accuracy"],
        "ece": cv_m["ece"],
        "brier": cv_m["brier"],
        "log_loss": cv_m["log_loss"],
    }


def print_report(
    run_label: str,
    run_records: list[dict],
    items_by_id: dict[str, dict],
    extra_runs: dict[str, Path],
    ref_paths: dict[str, Path],
    summary_json: Path | None,
) -> None:
    results: dict[str, dict] = {}
    results[run_label] = compute_metrics(run_records, items_by_id)

    for label, path in extra_runs.items():
        recs = [
            json.loads(line) for line in path.open(encoding="utf-8") if line.strip()
        ]
        recs = [r for r in recs if r["item_id"] in items_by_id]
        results[label] = compute_metrics(recs, items_by_id)

    for name, path in ref_paths.items():
        recs = [
            json.loads(line) for line in path.open(encoding="utf-8") if line.strip()
        ]
        recs = [r for r in recs if r["item_id"] in items_by_id]
        if recs:
            results[name] = compute_metrics(recs, items_by_id)

    cv = calibrate_cv(run_records, items_by_id)
    if summary_json:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(
            json.dumps(
                {"models": results, "cv_5fold": cv}, indent=2, ensure_ascii=False
            ),
            encoding="utf-8",
        )

    rm = results[run_label]
    print(f"\n=== DECIDEBENCH v2 ({rm['rows']} items / {rm['pairs']} pairs) ===")
    ordered = sorted(
        results.items(),
        key=lambda kv: (kv[1]["accuracy"], kv[1]["pair_accuracy"]),
        reverse=True,
    )
    print(
        f"{'Model':30s} {'Acc%':>7s} {'Pair%':>7s} {'ECE':>7s} "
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
            f"{name + marker:30s} {m['accuracy'] * 100:6.2f}% "
            f"{m['pair_accuracy'] * 100:6.2f}% {ece_s:>7s} "
            f"{br_s:>7s} {ll_s:>8s} {p50_s:>7s} {m['errors']:4d}"
        )

    if cv:
        print(
            f"\n  5-fold CV best T={cv['mean_best_temperature']:.2f} "
            f"({cv['fold_best_temperatures']}) -> "
            f"ECE={cv['ece']:.4f}, Brier={cv['brier']:.4f}, LogLoss={cv['log_loss']:.4f}"
        )

    print(f"\n=== BY CATEGORY ({run_label}) ===")
    for cat, stats in rm["by_category"].items():
        parts = [
            f"{run_label}={stats['accuracy'] * 100:5.1f}% (pair {stats['pair_accuracy'] * 100:5.1f}%)"
        ]
        for comp in ("nemotron-3-5-decision", "openai-decisions", "gemini-decision-2"):
            if comp in results and cat in results[comp]["by_category"]:
                cs = results[comp]["by_category"][cat]
                parts.append(f"{comp}={cs['accuracy'] * 100:5.1f}%")
        print(f"  {cat:20s}: " + " | ".join(parts))

    print(f"\n=== DIAGNOSTICS ({run_label}) ===")
    if rm["latency_p50_ms"] is not None:
        print(
            f"  Latency: p50={rm['latency_p50_ms']:.1f}ms "
            f"(vLLM p50={rm['vllm_p50_ms']:.1f}ms), "
            f"p95={rm['latency_p95_ms']:.1f}ms, p99={rm['latency_p99_ms']:.1f}ms"
        )
    if rm["label_mass_mean"] is not None:
        print(
            f"  label_mass: mean={rm['label_mass_mean']:.5f}, "
            f"min={rm['label_mass_min']:.5f}, "
            f"<0.95: {rm['label_mass_lt_0_95']}, <0.50: {rm['label_mass_lt_0_50']}"
        )
    if rm["input_tokens_mean"] is not None:
        print(
            f"  input_tokens: mean={rm['input_tokens_mean']:.1f}, "
            f"max={rm['input_tokens_max']}, cached_total={rm['cached_tokens_total']}"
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
    parser.add_argument("--zero-shot", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--cache-dir",
        default=str(Path.home() / ".cache" / "decide-gateway" / "decidebench-v2"),
    )
    parser.add_argument("--out", help="Output JSONL path")
    parser.add_argument("--summary-json", help="Optional JSON summary output path")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--analyze-only", metavar="JSONL")
    parser.add_argument(
        "--compare-with", action="append", default=[], metavar="LABEL=PATH"
    )
    parser.add_argument("--no-compare", action="store_true")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    items, pool = ensure_dataset(cache_dir)
    if args.limit:
        items = items[: args.limit]
    items_by_id = {it["id"]: it for it in items}

    mode_tag = "zero-shot" if args.zero_shot else "few-shot"
    run_label = args.label or f"{args.model} ({mode_tag})"
    if args.analyze_only:
        run_records = [
            json.loads(line)
            for line in Path(args.analyze_only).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        run_records = [r for r in run_records if r["item_id"] in items_by_id]
    else:
        out_path = (
            Path(args.out)
            if args.out
            else cache_dir / "runs" / f"{args.model}-{mode_tag}.jsonl"
        )
        run_records = await run_inference(
            items,
            pool,
            url=args.url,
            model=args.model,
            temperature=args.temperature,
            concurrency=max(1, args.concurrency),
            zero_shot=args.zero_shot,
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
        items_by_id,
        extra_runs,
        ref_paths,
        Path(args.summary_json) if args.summary_json else None,
    )


if __name__ == "__main__":
    asyncio.run(main())
