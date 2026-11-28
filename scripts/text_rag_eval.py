import argparse
import asyncio
import csv
import json
import math
import os
import sys
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from statistics import fmean

from filelock import FileLock, Timeout as FileLockTimeout
from openai import AsyncOpenAI, DefaultAsyncHttpxClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llms.evaluator import DEFAULT_SYSTEM_TEMPLATE, _parse_judge_response
from llms.llm import CompletionResponseError, completion_answer, completion_sampling_parameters, resolve_request_profile, stage_decoding_configuration
from scripts.text_rag_cli import prediction_manifest_path
from utils.run_metadata import canonical_hash, loopback_http_host, safe_endpoint_url, safe_request_error, sha256_file, sha256_text, write_json_artifact
from utils.answer_metrics import compute_f1
from utils.evidence_ids import text_query_uid

DEFAULT_JUDGE_BASE_URL = os.getenv("ARCHIRAG_JUDGE_BASE_URL")
DEFAULT_JUDGE_API_KEY = os.getenv("ARCHIRAG_JUDGE_API_KEY")
DEFAULT_JUDGE_MODEL = os.getenv("ARCHIRAG_JUDGE_MODEL", "gpt-5.4")
DEFAULT_CONCURRENCY = 10


def read_csv(path, required_columns):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        if len(set(columns)) != len(columns):
            raise ValueError(f"{path}: CSV column names must be unique")
        missing = sorted(set(required_columns) - set(columns))
        if missing:
            raise ValueError(f"{path}: missing CSV columns: {', '.join(missing)}")
        rows = []
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path}: CSV row ending on line {reader.line_num} has the wrong number of fields")
            rows.append(row)
        return columns, rows


def build_examples(pred_csv, gold_csv, pred_question_col, pred_answer_col, gold_question_col, gold_answer_col, *, pred_time_col=None):
    required_prediction = {pred_question_col, pred_answer_col}
    if pred_time_col is not None:
        required_prediction.add(pred_time_col)
    pred_columns, predictions = read_csv(pred_csv, required_prediction)
    gold_columns, gold_rows = read_csv(gold_csv, {gold_question_col, gold_answer_col})
    use_uid = "uid" in gold_columns and "uid" in pred_columns
    time_column = pred_time_col or next(
        (name for name in ("response_time_seconds", "time_seconds") if name in pred_columns), None
    )
    gold_map = {}
    for row in gold_rows:
        question = (row.get(gold_question_col) or "").strip()
        answer = (row.get(gold_answer_col) or "").strip()
        key = (row.get("uid") or "").strip() if use_uid else question
        if not question or not answer or not key or key in gold_map:
            raise ValueError("Gold CSV requires questions, answers, and unique keys. Include uid in both CSV files when questions repeat.")
        gold_map[key] = (question, answer, row)
    examples = []
    seen = set()
    for row in predictions:
        if (row.get("error") or "").strip():
            raise ValueError("The prediction CSV contains failed queries; rerun them before scoring")
        question = (row.get(pred_question_col) or "").strip()
        if not question:
            raise ValueError("Prediction CSV contains an empty question")
        key = (row.get("uid") or "").strip() if use_uid else question
        if key not in gold_map or key in seen or question != gold_map[key][0]:
            raise ValueError("Each prediction must match one gold record by key and question")
        seen.add(key)
        _, answer, gold_row = gold_map[key]
        meta = {key: value for key, value in row.items() if key not in {pred_question_col, pred_answer_col}}
        for field in ("file_name", "source_document_id", "source_cluster_id", "category_code"):
            if gold_row.get(field):
                meta[field] = gold_row[field]
        example = {
            "uid": key if use_uid else text_query_uid(question),
            "query": question,
            "reference_answer": answer,
            "predict": (row.get(pred_answer_col) or "").strip(),
            "meta_info": meta,
        }
        if time_column is not None:
            try:
                seconds = float(row[time_column])
            except ValueError:
                seconds = math.nan
            if not math.isfinite(seconds) or seconds < 0:
                raise ValueError(f"Prediction {key!r} has an invalid duration in {time_column}; expected non-negative seconds")
            example["response_time_seconds"] = seconds
        examples.append(example)
    if seen != set(gold_map):
        raise ValueError("Prediction CSV does not cover every gold question")
    return examples


def _judge_request(model, profile, prompt, decoding):
    profile = resolve_request_profile(profile, model)
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        **completion_sampling_parameters(decoding, profile),
    }


def _read_prediction_config(prediction, manifest):
    if not manifest.exists():
        return None
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    config = payload.get("run_config") if isinstance(payload, dict) else None
    if not isinstance(config, dict) or config.get("experiment_type") != "archirag_text":
        raise ValueError("The prediction manifest does not contain a text-run configuration")
    if payload.get("prediction_sha256") != sha256_file(prediction):
        raise ValueError("The prediction CSV does not match its run manifest")
    if config.get("configuration_sha256") != canonical_hash({key: value for key, value in config.items() if key != "configuration_sha256"}):
        raise ValueError("The prediction manifest configuration hash does not match its contents")
    return config


async def judge_one(client, *, example, sem, index, total, model, profile, decoding, max_retries):
    prompt = DEFAULT_SYSTEM_TEMPLATE.format(
        query=example["query"],
        reference_answer=example["reference_answer"],
        generated_answer=example["predict"],
    )
    async with sem:
        last_error = None
        last_content = ""
        for attempt in range(max_retries + 1):
            try:
                response = await client.chat.completions.create(**_judge_request(model, profile, prompt, decoding))
                last_content, _ = completion_answer(response, "evaluator")
                score, rationale = _parse_judge_response(last_content)
                if score is None:
                    raise ValueError("The judge must return an integer from 1 to 10 followed by a justification")
                if (index + 1) % 25 == 0 or index + 1 == total:
                    print(f"[judge {index + 1}/{total}] score={score}")
                return {"score": score, "passing": int(score >= 8), "reason": rationale, "raw": last_content}
            except Exception as error:
                if isinstance(error, CompletionResponseError):
                    last_content = error.raw
                last_error = error
                if attempt < max_retries:
                    await asyncio.sleep(2 ** attempt)
        return {"score": None, "passing": None, "reason": "", "raw": last_content, "error": safe_request_error(last_error)}


async def run_eval(args):
    prediction, gold = (Path(path).resolve() for path in (args.pred_csv, args.gold_csv))
    manifest = prediction_manifest_path(prediction)
    inputs = {prediction, gold, manifest.resolve()}
    output_path, summary_path = (Path(path).resolve() for path in (args.out_json, args.summary_json))
    outputs = {output_path, summary_path}
    lock_paths = {Path(str(path) + ".lock").resolve() for path in outputs}
    if len(outputs) != 2 or len(lock_paths) != 2 or inputs.intersection(outputs | lock_paths) or outputs.intersection(lock_paths):
        raise ValueError("Use distinct output paths outside the input files and their lock files")
    try:
        with ExitStack() as locks:
            for path in sorted(lock_paths):
                path.parent.mkdir(parents=True, exist_ok=True)
                locks.enter_context(FileLock(str(path), timeout=0))
            return await _score_predictions(args, prediction, gold, manifest, output_path, summary_path)
    except FileLockTimeout:
        raise RuntimeError("Another evaluation is writing the score or summary output. Choose different output paths.") from None


async def _score_predictions(args, prediction, gold, manifest, output_path, summary_path):
    if not args.overwrite and (output_path.exists() or summary_path.exists()):
        raise FileExistsError("An output file already exists; use --overwrite to replace it")
    prediction_sha256, gold_sha256 = sha256_file(prediction), sha256_file(gold)
    config = _read_prediction_config(prediction, manifest)
    examples = build_examples(
        prediction,
        gold,
        args.pred_question_col,
        args.pred_answer_col,
        args.gold_question_col,
        args.gold_answer_col,
        pred_time_col=getattr(args, "pred_time_col", None),
    )
    if sha256_file(prediction) != prediction_sha256 or sha256_file(gold) != gold_sha256:
        raise ValueError("A prediction or gold CSV changed while it was being read")
    if not examples:
        raise SystemExit("No examples to evaluate.")
    for example in examples:
        example["f1"] = compute_f1(example["predict"], example["reference_answer"])
    total = len(examples)
    f1_average = sum(example["f1"] for example in examples) / total
    print(f"Loaded {total} examples; character-aware F1={f1_average:.4f}")

    if not args.judge_base_url or not args.judge_api_key:
        raise ValueError("A dedicated judge endpoint and key are required; use EMPTY for an unauthenticated endpoint")
    semaphore = asyncio.Semaphore(args.concurrency)
    profile = resolve_request_profile(args.request_profile, args.judge_model)
    decoding = stage_decoding_configuration("evaluator", profile, model_name=args.judge_model)
    judge = {
        "model": args.judge_model,
        "base_url": safe_endpoint_url(args.judge_base_url),
        "request_profile": profile,
        "max_retries": args.max_retries,
        "decoding": decoding,
        "prompt_sha256": sha256_text(DEFAULT_SYSTEM_TEMPLATE),
    }
    options = {"http_client": DefaultAsyncHttpxClient(trust_env=False)} if loopback_http_host(args.judge_base_url) else {}
    async with AsyncOpenAI(api_key=args.judge_api_key, base_url=args.judge_base_url, max_retries=0, timeout=300.0, **options) as client:
        judgments = await asyncio.gather(*[
            judge_one(
                client,
                example=example,
                sem=semaphore,
                index=index,
                total=total,
                model=args.judge_model,
                profile=profile,
                decoding=decoding,
                max_retries=args.max_retries,
            )
            for index, example in enumerate(examples)
        ])

    valid = []
    buckets = Counter()
    for example, judgment in zip(examples, judgments):
        example["judge_score"] = judgment["score"]
        example["judge_passing"] = judgment["passing"]
        example["judge_reason"] = judgment["reason"]
        example["judge_raw"] = judgment["raw"]
        if "error" in judgment:
            example["judge_error"] = judgment["error"]
        if judgment["score"] is not None:
            valid.append(judgment)
            buckets[judgment["score"]] += 1
    judge_average = sum(item["score"] for item in valid) / len(valid) if valid else None
    passing_rate = sum(item["passing"] for item in valid) / len(valid) if valid else None
    response_times = [example["response_time_seconds"] for example in examples if "response_time_seconds" in example]

    groups = defaultdict(list)
    for example in examples:
        groups[str(example["meta_info"].get("hops", "unknown"))].append(example)
    by_hops = {}
    for key, items in groups.items():
        valid_scores = [item["judge_score"] for item in items if item["judge_score"] is not None]
        by_hops[key] = {
            "count": len(items),
            "F1": sum(item["f1"] for item in items) / len(items),
            "judge_average": sum(valid_scores) / len(valid_scores) if valid_scores else None,
        }
    summary = {
        "total": total,
        "scored": len(valid),
        "judge_failed": total - len(valid),
        "character_aware_F1": f1_average,
        "judge_average": judge_average,
        "judge_passing_rate_at_8": passing_rate,
        "response_time_seconds": fmean(response_times) if response_times else None,
        "response_time_seconds_count": len(response_times),
        "judge_score_counts": {str(key): value for key, value in sorted(buckets.items())},
        "judge_model": args.judge_model,
        "judge_workers": args.concurrency,
        "judge_request_profile": args.request_profile,
        "judge_effective_profile": profile,
        "judge_max_retries": args.max_retries,
        "judge_decoding": decoding,
        "by_hops": by_hops,
    }
    result = {"summary": summary, "examples": examples}
    if config is not None:
        config = {key: value for key, value in config.items() if key != "configuration_sha256"}
        config["judge"] = judge
        config["gold_file_sha256"] = gold_sha256
        config["configuration_sha256"] = canonical_hash(config)
        result["run_config"] = config
    write_json_artifact(output_path, result)
    write_json_artifact(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate text-RAG CSV predictions with the shared ArchiRAG metrics and judge")
    parser.add_argument("--pred_csv", required=True)
    parser.add_argument("--gold_csv", required=True)
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--summary_json", required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--pred_question_col", default="question")
    parser.add_argument("--pred_answer_col", default="answer")
    parser.add_argument("--pred_time_col", help="Response time in seconds; defaults to response_time_seconds or time_seconds when present")
    parser.add_argument("--gold_question_col", default="question")
    parser.add_argument("--gold_answer_col", default="answer")
    parser.add_argument("--judge_base_url", default=DEFAULT_JUDGE_BASE_URL)
    parser.add_argument("--judge_api_key", default=DEFAULT_JUDGE_API_KEY)
    parser.add_argument("--judge_model", default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--request_profile", choices=["auto", "qwen", "openai"], default="auto")
    parser.add_argument("--max_retries", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    args = parser.parse_args()
    if args.max_retries < 0 or args.concurrency < 1:
        parser.error("--max_retries must be non-negative and --concurrency must be positive")
    return args


if __name__ == "__main__":
    try:
        summary = asyncio.run(run_eval(parse_args()))
        if summary["judge_failed"]:
            raise SystemExit(f"Judge scores are available for {summary['scored']}/{summary['total']} queries. Check the judge errors and rerun scoring with --overwrite.")
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
