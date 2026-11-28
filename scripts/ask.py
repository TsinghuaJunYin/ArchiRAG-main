import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time

from filelock import FileLock, Timeout as FileLockTimeout
from openai import APIError

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.preflight import inspect_assets


def answer_question(dataset, question, model="Qwen3.5-9B", *, request_profile="qwen", seed=0,
                    embed_model_name_text="BAAI/bge-m3", embed_model_name_vl="vidore/colqwen2-v1.0",
                    llm_factory=None, search_factory=None):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("The question must be non-empty")
    readiness = inspect_assets("./data", dataset, verify_mapped_pdfs=True)
    if not readiness["passed"]:
        raise ValueError("Corpus preflight failed: " + "; ".join(readiness["errors"]))
    from agent.iterative_retrieval import ArchiRAGWorkflow
    from utils.run_metadata import build_runtime_metadata
    if llm_factory is None:
        from llms.llm import LLM
        llm_factory = LLM
    if search_factory is None:
        from search_engine import HybridSearchEngine
        search_factory = HybridSearchEngine
    llm = llm_factory(model_name=model, request_profile=request_profile, seed=seed)
    engine = search_factory(
        dataset,
        node_dir_prefix_vl="colqwen_ingestion",
        node_dir_prefix_text="bge_ingestion",
        embed_model_name_vl=embed_model_name_vl,
        embed_model_name_text=embed_model_name_text,
        topk=10,
        gmm=True,
        fusion_alpha=0.5,
    )
    workflow = ArchiRAGWorkflow(search_engine=engine, vlm=llm, img_dir=str(Path("data") / dataset / "img"), max_hops=3, max_candidate_pages=12, trace_top_pages=6)
    started = time.perf_counter()
    result = workflow.run(question)
    result.update({
        "question": question,
        "response_time_seconds": time.perf_counter() - started,
        "model": model,
        "request_profile": request_profile,
        "seed": seed,
        "index_provenance": getattr(engine, "index_provenance", None),
        "runtime": build_runtime_metadata(Path(__file__).resolve().parents[1]),
        "model_calls": llm.get_logs() if callable(getattr(llm, "get_logs", None)) else [],
    })
    return result


def _write_result(path, result, *, overwrite=False):
    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock_path = destination.parent.resolve() / (destination.name + ".lock")
    try:
        with FileLock(lock_path, timeout=0):
            if destination.exists() and not overwrite:
                raise FileExistsError(f"Output already exists: {destination}; use --overwrite to replace it")
            descriptor, temporary = tempfile.mkstemp(prefix=".answer-", suffix=".json", dir=destination.parent)
            try:
                with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                    json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
                    stream.write("\n")
                os.replace(temporary, destination)
            finally:
                Path(temporary).unlink(missing_ok=True)
    except FileLockTimeout:
        raise RuntimeError(f"Another process is writing {destination}. Wait for it to finish or choose a different output path.") from None


def main(argv=None):
    parser = argparse.ArgumentParser(description="Answer a question over indexed page evidence without a reference answer or automatic judge.")
    parser.add_argument("--dataset", required=True, help="Corpus directory name under data/")
    parser.add_argument("--question", required=True)
    parser.add_argument("--model", default="Qwen3.5-9B")
    parser.add_argument("--request-profile", "--request_profile", choices=["qwen", "openai", "auto"], default="qwen")
    parser.add_argument("--embed-model-name-text", default="BAAI/bge-m3")
    parser.add_argument("--embed-model-name-vl", default="vidore/colqwen2-v1.0")
    parser.add_argument("--seed", type=int, default=os.getenv("ARCHIRAG_SEED", "0"))
    parser.add_argument("--output")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.output and Path(args.output).expanduser().exists() and not args.overwrite:
        parser.error("Output already exists; use --overwrite to replace it")
    try:
        result = answer_question(
            args.dataset, args.question, args.model, request_profile=args.request_profile, seed=args.seed,
            embed_model_name_text=args.embed_model_name_text, embed_model_name_vl=args.embed_model_name_vl,
        )
        if args.output:
            _write_result(args.output, result, overwrite=args.overwrite)
    except APIError as error:
        parser.exit(2, f"Model endpoint request failed ({type(error).__name__}). Check the endpoint, served model, and credentials.\n")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
