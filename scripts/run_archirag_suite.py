
import argparse
import os
import re
import subprocess
import sys


DEFAULT_VARIANTS = [
    "full",
    "no_visual",
    "no_gmm",
    "no_multi_hop",
    "no_agent_roles",
    "no_retrieval",
]


def main():
    parser = argparse.ArgumentParser(description='Run ArchiRAG, four ablations, and the no-retrieval control sequentially.')
    parser.add_argument("--dataset", required=True, help="Dataset folder under data/")
    parser.add_argument("--query_file", default="rag_dataset.json")
    parser.add_argument("--run_ids", nargs="+", default=["run1", "run2", "run3"])
    parser.add_argument("--variants", nargs="+", choices=DEFAULT_VARIANTS, default=DEFAULT_VARIANTS)
    parser.add_argument("--workers_num", type=int, default=10)
    parser.add_argument("--generate_vlm", default="Qwen3.5-9B")
    parser.add_argument("--embed_model_name_text", help="Text encoder used to build the index, as a Hub ID or local path.")
    parser.add_argument("--embed_model_name_vl", help="Visual encoder used to build the index, as a Hub ID or local path.")
    parser.add_argument("--request_profile", choices=["qwen", "openai", "auto"], default="qwen")
    parser.add_argument("--seed", type=int, default=os.getenv("ARCHIRAG_SEED", "0"))
    parser.add_argument("--judge_model", default=os.getenv("ARCHIRAG_JUDGE_MODEL", "gpt-5.4"))
    parser.add_argument("--judge_base_url", default=os.getenv("ARCHIRAG_JUDGE_BASE_URL"))
    parser.add_argument("--judge_api_key", default=None)
    parser.add_argument("--judge_request_profile", choices=["auto", "qwen", "openai"], default=os.getenv("ARCHIRAG_JUDGE_REQUEST_PROFILE", "auto"))
    args = parser.parse_args()
    if args.workers_num < 1:
        parser.error("--workers_num must be at least 1")
    if not -(2**63) <= args.seed <= 2**63 - len(args.run_ids):
        parser.error("The base seed and every run seed must fit in a signed 64-bit integer")
    normalized_run_ids = [
        re.sub(r"[^A-Za-z0-9._-]+", "_", run_id).strip("._-")
        for run_id in args.run_ids
    ]
    if any(not run_id for run_id in normalized_run_ids):
        parser.error("--run_ids values must contain at least one letter or digit")
    if len({os.path.normcase(run_id) for run_id in normalized_run_ids}) != len(normalized_run_ids):
        parser.error("--run_ids values must be unique to avoid overwriting results")
    variants = list(dict.fromkeys(args.variants))
    child_environment = os.environ.copy()
    if args.judge_api_key is not None:
        child_environment["ARCHIRAG_JUDGE_API_KEY"] = args.judge_api_key

    preflight_command = [
        sys.executable,
        "-m", "scripts.preflight",
        "--dataset", args.dataset,
        "--query_file", args.query_file,
        "--variant", next(
            variant for variant in ("full", "no_gmm", "no_multi_hop", "no_agent_roles", "no_visual", "no_retrieval")
            if variant in variants
        ),
    ]
    subprocess.run(preflight_command, check=True)

    for run_index, run_id in enumerate(args.run_ids):
        for variant in variants:
            command = [
                sys.executable,
                "-m", "eval",
                "--dataset", args.dataset,
                "--query_file", args.query_file,
                "--experiment_type", "archirag",
                "--variant", variant,
                "--workers_num", str(args.workers_num),
                "--generate_vlm", args.generate_vlm,
                "--request_profile", args.request_profile,
                "--seed", str(args.seed + run_index),
                "--judge_model", args.judge_model,
                "--judge_request_profile", args.judge_request_profile,
                "--run_id", run_id,
            ]
            if args.judge_base_url:
                command.extend(["--judge_base_url", args.judge_base_url])
            if args.embed_model_name_text:
                command.extend(["--embed_model_name_text", args.embed_model_name_text])
            if args.embed_model_name_vl:
                command.extend(["--embed_model_name_vl", args.embed_model_name_vl])
            print(f"Running ArchiRAG {variant} ({run_id})", flush=True)
            subprocess.run(command, env=child_environment, check=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from None
