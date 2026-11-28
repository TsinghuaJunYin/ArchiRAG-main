import argparse
import csv
import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path

from filelock import FileLock, Timeout as FileLockTimeout
from openai import APIError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.model_identity import is_jina_v3
from utils.parse_tool import insufficient_evidence_answer
from utils.run_metadata import (
    build_runtime_metadata, canonical_hash, safe_endpoint_url, safe_request_error,
    sha256_file, sha256_text, write_json_artifact,
)

logger = logging.getLogger(__name__)


def index_corpus(dataset_dir, embed_model_name, device, output_prefix, *, source_directory=None, force=False):
    from ingestion import Ingestion

    nodes_dir = dataset_dir / output_prefix
    logger.info("Building text index under %s ...", nodes_dir)
    ingestion = Ingestion(
        dataset_dir,
        input_prefix="txt",
        output_prefix=output_prefix,
        embed_model_name=embed_model_name,
        device=device,
        source_directory=source_directory,
        force=force,
    )
    ingestion.ingestion_multi_session()


def load_questions(csv_path: str, question_col: str):
    items = []
    seen = set()
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        if len(set(columns)) != len(columns):
            raise ValueError("Question CSV column names must be unique")
        if question_col not in columns:
            raise ValueError(f"Question column is missing: {question_col}")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Question CSV row ending on line {reader.line_num} has the wrong number of fields")
            question = row[question_col].strip()
            if not question:
                raise ValueError(f"Question CSV row ending on line {reader.line_num} has an empty question")
            item = {"question": question, "reference": (row.get("answer") or "").strip()}
            if "uid" in row:
                uid = row["uid"].strip()
                if not uid or uid in seen:
                    raise ValueError("The uid column must contain unique non-empty values")
                seen.add(uid)
                item["uid"] = uid
            else:
                if question in seen:
                    raise ValueError("Repeated questions require a unique uid in both the question and reference CSV files")
                seen.add(question)
            items.append(item)
    return items


def prediction_manifest_path(output):
    output = Path(output)
    return output.with_name(output.name + "_manifest.json")


def build_run_config(args, workflow, output, question_file_sha256):
    from agent.iterative_retrieval_text import TEXT_ANSWER_PROMPT

    model = workflow.llm.model
    runtime = build_runtime_metadata(PROJECT_ROOT)
    runtime.pop("inference_endpoint", None)
    runtime["inference_model"] = model.model_name
    config = {
        "experiment_type": "archirag_text",
        "run_id": output.stem,
        "question_file_sha256": question_file_sha256,
        "question_column": args.question_col,
        "generator": model.model_name,
        "generation_request_profile": model.effective_profile(),
        "generation_seed": model.seed,
        "generation_base_url": safe_endpoint_url(model.base_url),
        "text_retriever": args.embed_model_name,
        "index_provenance": workflow.search_engine.index_provenance,
        "retrieval": {
            "initial_candidates_per_round": workflow.search_engine.recall_num,
            "ranked_chunks_per_hop": workflow.ranked_chunks_per_hop,
            "max_hops": workflow.max_hops,
            "max_candidate_chunks": workflow.max_candidate_chunks,
            "trace_top_chunks": workflow.trace_top_chunks,
            "max_context_chars": workflow.reader.max_context_chars,
        },
        "planner_max_attempts": workflow.planner.max_retries + 1,
        "decoding": {stage: model.stage_decoding(stage) for stage in ("retrieval_planner", "text_reader")},
        "prompts_sha256": {
            "retrieval_planner": sha256_text(workflow.planner.prompt_template),
            "text_reader": sha256_text(TEXT_ANSWER_PROMPT),
        },
        "runtime": runtime,
    }
    config["configuration_sha256"] = canonical_hash(config)
    return config


def run_queries(workflow, questions, output_csv, *, save_trace=False, overwrite=False):
    out_dir = os.path.dirname(os.path.abspath(output_csv))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    fieldnames = [
        "index",
        "question",
        "answer",
        "time_seconds",
        "seed",
        "hops",
        "candidate_sources",
        "error",
    ]
    include_uid = bool(questions and "uid" in questions[0])
    if include_uid:
        fieldnames.append("uid")
    if save_trace:
        fieldnames.append("trajectory_json")

    times = []
    failures = 0
    with open(output_csv, "w" if overwrite else "x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for idx, item in enumerate(questions, start=1):
            question = item["question"]
            logger.info("[%d/%d] %s", idx, len(questions), question[:80])
            t0 = time.perf_counter()
            traj = None
            error = ""
            try:
                result = workflow.run(question)
                answer = result.get("answer") or insufficient_evidence_answer(question)
                hops = len(result.get("retrieval_trajectory", {}).get("steps", []))
                sources_seen = list(dict.fromkeys(result.get("candidate_sources", [])))
                sources = ";".join(sources_seen)
                if save_trace:
                    traj = result.get("retrieval_trajectory")
            except Exception as exc:
                logger.error("Query %d failed (%s)", idx, safe_request_error(exc))
                answer = ""
                error = type(exc).__name__
                failures += 1
                hops = 0
                sources = ""
            elapsed = time.perf_counter() - t0
            times.append(elapsed)

            row = {
                "index": idx,
                "question": question,
                "answer": answer,
                "time_seconds": round(elapsed, 3),
                "seed": workflow.llm.model.seed,
                "hops": hops,
                "candidate_sources": sources,
                "error": error,
            }
            if save_trace:
                row["trajectory_json"] = json.dumps(traj, ensure_ascii=False) if traj else ""
            if include_uid:
                row["uid"] = item["uid"]
            writer.writerow(row)
            f.flush()
            logger.info("  -> %.2fs | %d hops", elapsed, hops)

    if times:
        logger.info(
            "Summary: %d questions | avg %.2fs | min %.2fs | max %.2fs | total %.1fs",
            len(times), sum(times) / len(times), min(times), max(times), sum(times),
        )
    return failures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run iterative text retrieval and question answering over a .txt corpus.",
    )
    parser.add_argument("--txt_dir", required=True, help="Directory of source .txt files")
    parser.add_argument("--question_csv", required=True, help="CSV with a question column")
    parser.add_argument("--output_csv", required=True, help="Where to write the results CSV")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--question_col", default="question", help="Question column name in the input CSV")

    parser.add_argument("--dataset_name", default="text_corpus",
                        help="Name of the index directory under ./data.")

    parser.add_argument("--embed_model_name", default="BAAI/bge-m3",
                        help="HuggingFace embedding model name (loaded locally) "
                             "or the model id sent over an OpenAI-compatible /v1/embeddings.")
    parser.add_argument("--embed_base_url", default=os.getenv("ARCHIRAG_EMBED_OPENAI_BASE_URL"),
                        help="When set, route embeddings through this OpenAI-compatible "
                             "/v1 endpoint instead of loading the model locally. Reads ARCHIRAG_EMBED_OPENAI_BASE_URL by default.")
    parser.add_argument("--embed_api_key", default=os.getenv("ARCHIRAG_EMBED_OPENAI_API_KEY", "EMPTY"),
                        help="Bearer token for --embed_base_url. Reads ARCHIRAG_EMBED_OPENAI_API_KEY by default.")
    parser.add_argument("--generate_llm", default="Qwen3.5-9B", help="Served generation model identifier.")
    parser.add_argument("--request_profile", choices=["auto", "qwen", "openai"], default="qwen")
    parser.add_argument("--seed", type=int, default=os.getenv("ARCHIRAG_SEED", "0"))

    parser.add_argument("--max_hops", type=int, default=3,
                        help="Maximum retrieval rounds. Use 1 to fill the candidate pool in a single round.")
    parser.add_argument("--max_candidate_chunks", type=int, default=12,
                        help="Maximum distinct chunks across all rounds. Iterative runs consider up to 10 ranked chunks per round.")
    parser.add_argument("--trace_top_chunks", type=int, default=8,
                        help="Maximum chunks shown in each saved retrieval summary.")

    parser.add_argument("--device", default=os.getenv("ARCHIRAG_DEVICE", "auto"),
                        help="Embedding device for indexing and retrieval (auto/cpu/cuda/cuda:0...)")
    parser.add_argument("--reindex", action="store_true",
                        help="Rebuild nodes for all current text sources.")
    parser.add_argument("--save_trace", action="store_true",
                        help="Include the per-question retrieval trajectory as JSON in the output CSV.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if any(value < 1 for value in (args.max_hops, args.max_candidate_chunks, args.trace_top_chunks)):
        raise ValueError("Hop, candidate-chunk, and trace budgets must be positive integers")
    if Path(args.dataset_name).name != args.dataset_name or args.dataset_name in {"", ".", ".."}:
        raise ValueError("--dataset_name must be a single directory name")
    text_directory = Path(args.txt_dir).expanduser().resolve()
    if not text_directory.is_dir():
        raise FileNotFoundError(f"Text corpus directory does not exist: {text_directory}")
    question_path = Path(args.question_csv).resolve()
    output = Path(args.output_csv).resolve()
    manifest = prediction_manifest_path(output)
    if question_path in {output, manifest.resolve()} or output == manifest.resolve():
        raise ValueError("Use distinct paths for the question CSV, predictions, and run manifest")
    source_paths = {
        path.resolve() for path in text_directory.iterdir()
        if path.is_file() and path.suffix.lower() == ".txt"
    }
    if source_paths.intersection((output, manifest.resolve())):
        raise ValueError("The prediction CSV and its manifest cannot replace a corpus text file")
    if not args.overwrite and (output.exists() or manifest.exists()):
        raise FileExistsError("The output CSV or run manifest already exists; use --overwrite to replace it")
    question_file_sha256 = sha256_file(question_path)
    questions = load_questions(question_path, args.question_col)
    if not questions:
        raise ValueError("No questions found in the input CSV")
    if sha256_file(question_path) != question_file_sha256:
        raise ValueError("The input question CSV changed while it was being read")

    if args.embed_base_url:
        os.environ["ARCHIRAG_EMBED_OPENAI_BASE_URL"] = args.embed_base_url
        os.environ["ARCHIRAG_EMBED_OPENAI_API_KEY"] = args.embed_api_key
        logger.info(
            "Using OpenAI-compatible embedding endpoint %s (model=%s)",
            safe_endpoint_url(args.embed_base_url), args.embed_model_name,
        )
    else:
        os.environ.pop("ARCHIRAG_EMBED_OPENAI_BASE_URL", None)

    dataset_dir = Path.cwd() / "data" / args.dataset_name
    jina_model = "jina" in args.embed_model_name.lower() or is_jina_v3(args.embed_model_name)
    if args.embed_base_url:
        output_prefix = "openai_jina_ingestion" if jina_model else "openai_ingestion"
    elif jina_model:
        output_prefix = "jina_local_ingestion"
    else:
        output_prefix = "bge_text_ingestion"

    from agent.iterative_retrieval_text import FrugalTextRAGWorkflow
    from llms.llm import LLM
    from search_engine import SearchEngine

    llm = LLM(args.generate_llm, seed=args.seed, request_profile=args.request_profile)
    index_corpus(dataset_dir, args.embed_model_name, args.device, output_prefix,
                 source_directory=text_directory, force=args.reindex)
    search_engine = SearchEngine(
        args.dataset_name,
        node_dir_prefix=output_prefix,
        embed_model_name=args.embed_model_name,
        index_kind="text",
        source_directory=text_directory,
        device=args.device,
    )

    workflow = FrugalTextRAGWorkflow(
        search_engine=search_engine,
        llm=llm,
        max_hops=args.max_hops,
        max_candidate_chunks=args.max_candidate_chunks,
        trace_top_chunks=args.trace_top_chunks,
    )

    config = build_run_config(args, workflow, output, question_file_sha256)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(output) + ".lock", timeout=0):
            if not args.overwrite and (output.exists() or manifest.exists()):
                raise FileExistsError("The output CSV or run manifest already exists; use --overwrite to replace it")
            with tempfile.TemporaryDirectory(prefix=".predictions-", dir=output.parent) as staging:
                staged_output = Path(staging) / output.name
                staged_manifest = prediction_manifest_path(staged_output)
                failures = run_queries(workflow, questions, staged_output, save_trace=args.save_trace)
                write_json_artifact(staged_manifest, {
                    "run_config": config,
                    "prediction_sha256": sha256_file(staged_output),
                    "questions": len(questions),
                    "failed_queries": failures,
                })
                os.replace(staged_output, output)
                os.replace(staged_manifest, manifest)
    except FileLockTimeout:
        raise RuntimeError("Another process is writing predictions to the output CSV") from None
    if failures:
        raise SystemExit(f"{failures} queries failed. See the error column in {output}")
    logger.info("Results written to %s", output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s")
    logger.setLevel(logging.INFO)
    try:
        main()
    except APIError as error:
        raise SystemExit(f"Model endpoint request failed ({type(error).__name__}). Check the endpoint, served model, and credentials.") from None
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
