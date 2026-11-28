import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from filelock import FileLock, Timeout as FileLockTimeout
from openai import DefaultHttpxClient, OpenAI
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llms.evaluator import DEFAULT_SYSTEM_TEMPLATE, _parse_judge_response
from llms.llm import CompletionResponseError, completion_answer, completion_sampling_parameters, resolve_request_profile, stage_decoding_configuration
from utils.run_metadata import decode_jsonl, loopback_http_host, read_resumable_jsonl, safe_endpoint_url, safe_request_error, write_json_artifact


DEFAULT_BASE_URL = os.getenv("ARCHIRAG_JUDGE_BASE_URL")
DEFAULT_API_KEY = os.getenv("ARCHIRAG_JUDGE_API_KEY")
DEFAULT_MODEL = os.getenv("ARCHIRAG_JUDGE_MODEL", "gpt-5.4")


def _load_jsonl(file_path):
    return decode_jsonl(Path(file_path).read_text(encoding="utf-8-sig"), file_path)


def _stable_hash(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _record_input_hash(record):
    return _stable_hash({key: record.get(key) for key in ("uid", "query", "reference_answer", "response")})


def _validate_records(items):
    if not items:
        raise ValueError("No records loaded")
    seen = set()
    for index, record in enumerate(items):
        uid = record.get("uid")
        if not isinstance(uid, str) or not uid.strip() or uid in seen:
            raise ValueError(f"Input records require unique non-empty string uid values: record {index}")
        seen.add(uid)
        for key in ("query", "reference_answer"):
            value = record.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Record {uid} requires a non-empty string {key}")
        if not isinstance(record.get("response"), str):
            raise ValueError(f"Record {uid} requires a string response")


def _aggregate_judgments(rows):
    if not rows:
        return {"count": 0, "score": None, "passing": None}
    return {
        "count": len(rows),
        "score": sum(row["judge_score"] for row in rows) / len(rows),
        "passing": sum(row["judge_score"] >= 8 for row in rows) / len(rows),
    }


def _request_kwargs(model, profile, prompt):
    profile = resolve_request_profile(profile, model)
    decoding = stage_decoding_configuration("evaluator", profile, model_name=model)
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        **completion_sampling_parameters(decoding, profile),
    }


def _judge_one(client, model, profile="auto", record=None, max_retries=4, config_hash=""):
    if record is None and isinstance(profile, dict):
        record = profile
        profile = "auto"
    if not isinstance(record, dict):
        raise TypeError("record must be a mapping")
    query = record["query"]
    gold = record["reference_answer"]
    prediction = record["response"]
    prompt = DEFAULT_SYSTEM_TEMPLATE.format(query=query, reference_answer=gold, generated_answer=prediction)
    last_error = None
    last_raw = ""
    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(**_request_kwargs(model, profile, prompt))
            last_raw, _ = completion_answer(response, "evaluator")
            score, rationale = _parse_judge_response(last_raw)
            if score is None:
                raise ValueError("The judge must return an integer from 1 to 10 followed by a justification")
            return {
                "uid": record["uid"],
                "query": query,
                "reference_answer": gold,
                "response": prediction,
                "input_sha256": _record_input_hash(record),
                "judge_config_sha256": config_hash,
                "judge_score": score,
                "judge_passing": int(score >= 8),
                "judge_rationale": rationale,
                "judge_raw": last_raw,
                "meta_info": record.get("meta_info", {}),
            }
        except Exception as error:
            if isinstance(error, CompletionResponseError):
                last_raw = error.raw
            last_error = safe_request_error(error)
        if attempt < max_retries:
            time.sleep(2 ** attempt)
    return {
        "uid": record["uid"],
        "query": query,
        "reference_answer": gold,
        "response": prediction,
        "input_sha256": _record_input_hash(record),
        "judge_config_sha256": config_hash,
        "judge_score": None,
        "judge_passing": None,
        "judge_rationale": "",
        "judge_raw": last_raw,
        "judge_error": last_error,
        "meta_info": record.get("meta_info", {}),
    }


def _resolve_output_paths(input_path, output, summary):
    source = Path(input_path).resolve()
    output_path = Path(output).resolve() if output else source.with_name(f"{source.stem}_llm_judge.jsonl")
    if summary:
        summary_path = Path(summary).resolve()
    elif output:
        summary_path = output_path.with_name(output_path.name + ".summary.json")
    else:
        summary_path = source.with_name(f"{source.stem}_llm_judge.json")
    manifest_path = output_path.with_name(output_path.name + ".manifest.json")
    paths = {"input": source, "output": output_path, "summary": summary_path, "manifest": manifest_path}
    if len({str(value).casefold() for value in paths.values()}) != len(paths):
        raise ValueError("Input, output, summary, and manifest paths must be different")
    return paths


def _load_query_file(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    examples = payload.get("examples") if isinstance(payload, dict) else payload
    if not isinstance(examples, list) or not examples:
        raise ValueError("query_file must contain a non-empty examples list")
    references = {}
    for index, item in enumerate(examples):
        if not isinstance(item, dict):
            raise ValueError(f"query_file record {index} must be an object")
        uid = item.get("uid")
        if not isinstance(uid, str) or not uid.strip() or uid in references:
            raise ValueError(f"query_file requires unique non-empty string uid values: record {index}")
        gold = item.get("reference_answer")
        if not isinstance(gold, str) or not gold.strip():
            raise ValueError(f"query_file record {uid} requires a non-empty string reference_answer")
        question = item.get("query")
        if "query" in item and (not isinstance(question, str) or not question.strip()):
            raise ValueError(f"query_file record {uid} requires a non-empty string query")
        references[uid] = (question, gold)
    return references


def _write_jsonl(path, records):
    descriptor, staging = tempfile.mkstemp(prefix=".judge-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            for row in records:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staging, path)
    finally:
        Path(staging).unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--query_file", default=None, help="Optional annotation JSON for checking saved questions and supplying missing reference answers by uid")
    parser.add_argument("--output", default=None)
    parser.add_argument("--summary", default=None)
    parser.add_argument("--base_url", default=DEFAULT_BASE_URL)
    parser.add_argument("--api_key", default=DEFAULT_API_KEY)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--request_profile", choices=["auto", "qwen", "openai"], default="auto")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--max_retries", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)
    if args.max_retries < 0 or args.workers < 1 or args.limit < 0:
        parser.error("--max_retries must be non-negative, --workers must be positive, and --limit must be non-negative")
    if not args.base_url:
        parser.error("Set ARCHIRAG_JUDGE_BASE_URL or pass --base_url")
    if not isinstance(args.api_key, str) or not args.api_key:
        parser.error("Set ARCHIRAG_JUDGE_API_KEY or pass --api_key; use EMPTY for an unauthenticated judge")

    paths = _resolve_output_paths(args.results, args.output, args.summary)
    lock_path = Path(str(paths["output"]) + ".lock").resolve()
    if lock_path in paths.values():
        parser.error("Judge inputs and outputs must be distinct from the output lock file")
    if args.query_file:
        query_path = Path(args.query_file).resolve()
        if str(query_path).casefold() in {str(path).casefold() for path in (*paths.values(), lock_path)}:
            parser.error("Judge outputs must not overwrite --query_file")
    paths["output"].parent.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(lock_path), timeout=0):
            summary = _judge_results(args, paths)
    except FileLockTimeout:
        raise RuntimeError(f"Another judge invocation is writing {paths['output'].name}. Wait for it to exit or choose a different output.") from None
    if summary["errored"] or (not args.limit and summary["missing_from_output"]):
        raise RuntimeError(
            f"Judge scores are available for {summary['judged']}/{summary['total_records']} records. "
            "Inspect the saved errors and repeat the same command to retry missing scores."
        )


def _judge_results(args, paths):
    items = _load_jsonl(paths["input"])
    if args.query_file:
        gold_lookup = _load_query_file(args.query_file)
        for item in items:
            uid = item.get("uid")
            if not isinstance(uid, str) or uid not in gold_lookup:
                raise ValueError(f"No annotation for result uid {uid!r} in --query_file")
            question, gold = gold_lookup[uid]
            if question is not None and question != item.get("query"):
                raise ValueError(f"Question for uid {uid!r} differs from --query_file")
            saved_gold = item.get("reference_answer")
            if saved_gold is None or isinstance(saved_gold, str) and not saved_gold.strip():
                item["reference_answer"] = gold
            elif saved_gold != gold:
                raise ValueError(f"Reference answer for uid {uid!r} differs from --query_file")
    _validate_records(items)
    input_hashes = {item["uid"]: _record_input_hash(item) for item in items}
    effective_profile = resolve_request_profile(args.request_profile, args.model)
    decoding = stage_decoding_configuration("evaluator", effective_profile, model_name=args.model)
    public_endpoint = safe_endpoint_url(args.base_url)
    config = {
        "model": args.model,
        "base_url": public_endpoint,
        "request_profile": args.request_profile,
        "effective_profile": effective_profile,
        "decoding": decoding,
        "max_retries": args.max_retries,
        "prompt_sha256": hashlib.sha256(DEFAULT_SYSTEM_TEMPLATE.encode("utf-8")).hexdigest(),
        "input_sha256": _stable_hash(input_hashes),
    }
    config_hash = _stable_hash(config)
    manifest = {"format": "archirag-llm-judge-v2", "config": config, "config_sha256": config_hash, "input_records": input_hashes}
    if paths["manifest"].exists():
        existing_manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
        if existing_manifest != manifest:
            raise ValueError("Existing judge manifest does not match the current input or judge configuration")
    elif paths["output"].exists():
        raise ValueError("Existing judge output has no matching manifest; choose a new output path")
    else:
        write_json_artifact(paths["manifest"], manifest)

    done = {}
    compact = False
    if paths["output"].exists():
        saved, incomplete_tail = read_resumable_jsonl(paths["output"])
        for row in saved:
            uid = row.get("uid")
            if (
                not isinstance(uid, str)
                or uid not in input_hashes
                or row.get("input_sha256") != input_hashes[uid]
                or row.get("judge_config_sha256") != config_hash
            ):
                raise ValueError("Existing judge output contains stale or foreign records")
            score = row.get("judge_score")
            if score is not None:
                if type(score) is not int or not 1 <= score <= 10:
                    raise ValueError(f"Saved judge score for {uid!r} must be an integer from 1 to 10")
                passing = row.get("judge_passing")
                if passing is not None and passing != int(score >= 8):
                    raise ValueError(f"Saved passing label for {uid!r} disagrees with the judge threshold of 8")
            if uid in done:
                if done[uid].get("judge_score") is not None:
                    raise ValueError("Existing judge output contains more than one result after a successful judgment")
                compact = True
            done[uid] = row
        if incomplete_tail is not None:
            with paths["output"].open("r+b") as stream:
                stream.truncate(incomplete_tail)
        print(f"[resume] {sum(row.get('judge_score') is not None for row in done.values())} scored records already present")
    pending = [item for item in items if item["uid"] not in done or done[item["uid"]].get("judge_score") is None]
    if args.limit > 0:
        pending = pending[:args.limit]
    print(f"[plan] total={len(items)} pending={len(pending)} workers={args.workers} model={args.model}")

    if pending:
        options = {"http_client": DefaultHttpxClient(trust_env=False)} if loopback_http_host(args.base_url) else {}
        with OpenAI(base_url=args.base_url, api_key=args.api_key, max_retries=0, timeout=300.0, **options) as client:
            with ThreadPoolExecutor(max_workers=args.workers) as pool, paths["output"].open("a+b") as stream:
                if stream.tell():
                    stream.seek(-1, os.SEEK_END)
                    if stream.read(1) != b"\n":
                        stream.write(b"\n")
                try:
                    futures = [pool.submit(_judge_one, client, args.model, args.request_profile, item, args.max_retries, config_hash) for item in pending]
                    for future in tqdm(as_completed(futures), total=len(futures), desc="judging"):
                        row = future.result()
                        uid = row["uid"]
                        compact = compact or uid in done
                        stream.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
                        stream.flush()
                        done[uid] = row
                except BaseException:
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise

    current = [done[item["uid"]] for item in items if item["uid"] in done]
    if compact:
        _write_jsonl(paths["output"], current)
    scored = [row for row in current if type(row.get("judge_score")) is int and 1 <= row["judge_score"] <= 10]
    errored = [row for row in current if row.get("judge_score") is None]
    by_source = defaultdict(list)
    for row in scored:
        meta = row.get("meta_info") or {}
        source_type = meta.get("source_type")
        if isinstance(source_type, str) and source_type.strip():
            by_source[source_type.strip()].append(row)
    summary = {
        "format": "archirag-llm-judge-v2",
        "model": args.model,
        "base_url": public_endpoint,
        "request_profile": args.request_profile,
        "decoding": decoding,
        "max_retries": args.max_retries,
        "max_attempts": args.max_retries + 1,
        "total_records": len(items),
        "judged": len(scored),
        "errored": len(errored),
        "missing_from_output": len(items) - len(current),
        "overall": _aggregate_judgments(scored),
        "score_histogram": dict(Counter(row["judge_score"] for row in scored).most_common()),
        "by_source_type": {key: _aggregate_judgments(value) for key, value in by_source.items()},
        "manifest_sha256": config_hash,
    }
    write_json_artifact(paths["summary"], summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Per-record judgments -> {paths['output']}")
    print(f"Summary -> {paths['summary']}")
    return summary


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
