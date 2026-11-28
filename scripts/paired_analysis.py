import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.answer_metrics import compute_f1
from utils.evidence_ids import evidence_page_set, gold_page_ids, ranked_page_ids, text_query_uid
from utils.run_metadata import decode_jsonl, sha256_file, write_json_artifact

RATE_METRICS = {"judge_pass", "citation_recall", "recall_at_1", "recall_at_5", "recall_at_10", "final_pool_recall"}
RUN_SPECIFIC_FIELDS = {"run_id", "generation_seed", "seed", "runtime", "configuration_sha256"}
RUNTIME_FIELDS = {
    "python", "platform", "code_tree_sha256", "packages", "hardware",
    "declared_generation_model_revision", "vllm_server_requirement",
}


def record_identity(record):
    return (record.get("query"), record.get("reference_answer"), tuple(gold_page_ids(record)), source_cluster_id(record))


def load_jsonl(path):
    records = decode_jsonl(Path(path).read_text(encoding="utf-8-sig"), path)
    if len(records) == 1 and isinstance(records[0].get("summary"), dict) and "examples" in records[0]:
        examples = records[0]["examples"]
        if not isinstance(examples, list) or any(not isinstance(item, dict) for item in examples):
            raise ValueError(f"Text evaluation examples must be a list of objects in {path}")
        declared_count = records[0]["summary"].get("total")
        if declared_count is not None and (type(declared_count) is not int or declared_count != len(examples)):
            raise ValueError(f"Text evaluation contains {len(examples)} of {declared_count} declared results in {path}")
        return [_text_evaluation_record(example, records[0].get("run_config")) for example in examples]
    for record in records:
        configuration = record.get("run_config")
        if isinstance(configuration, dict) and "query_count" in configuration:
            declared_count = configuration["query_count"]
            if type(declared_count) is not int or declared_count != len(records):
                raise ValueError(f"Evaluation contains {len(records)} of {declared_count} declared results in {path}")
    return records


def _text_evaluation_record(example, run_config=None):
    record = dict(example)
    record.setdefault("response", example.get("predict"))
    if "uid" not in record and isinstance(record.get("query"), str) and record["query"].strip():
        record["uid"] = text_query_uid(record["query"])
    if run_config is not None:
        record.setdefault("run_config", run_config)
    meta = example.get("meta_info") or {}
    if "response_time_seconds" not in record:
        legacy_seconds = meta.get("response_time_seconds", meta.get("time_seconds"))
        try:
            if isinstance(legacy_seconds, str) and legacy_seconds.strip():
                legacy_seconds = float(legacy_seconds)
        except ValueError:
            pass
        if legacy_seconds is not None:
            record["response_time_seconds"] = legacy_seconds
    return record


def citation_scores(record):
    primary_pages = gold_page_ids(record)
    if len(primary_pages) != 1:
        raise ValueError("Citation attribution requires exactly one annotated primary page")
    cited = evidence_page_set(record.get("answer_citations"), label="Citation attribution", allow_single=True)
    overlap = int(primary_pages[0] in cited)
    precision = overlap / len(cited) if cited else 0.0
    return precision, float(overlap)


def value_for(record, metric):
    if metric.startswith("recall_at_") or metric == "final_pool_recall":
        primary_pages = gold_page_ids(record)
        if len(primary_pages) != 1:
            raise ValueError("Evidence recall requires exactly one annotated primary page")
        if metric == "final_pool_recall":
            retrieved = evidence_page_set(record.get("final_candidate_pages"), label="Final-pool recall", allow_single=True)
        else:
            retrieved = ranked_page_ids(record)[:int(metric.rsplit('_', 1)[1])]
        return float(primary_pages[0] in retrieved)
    if metric == "f1":
        if not isinstance(record.get("response"), str) or not isinstance(record.get("reference_answer"), str):
            raise ValueError("Lexical F1 requires response and reference_answer strings")
        return compute_f1(record["response"], record["reference_answer"])
    if metric in {"judge_score", "judge_pass"}:
        result = record.get("eval_result", {
            "score": record.get("judge_score"),
            "passing": record.get("judge_passing"),
        }) or {}
        value = result.get("score")
        if type(value) is not int or not 1 <= value <= 10:
            raise ValueError(f"Record {record.get('uid')} has no valid judge score")
        passing = int(value >= 8)
        if result.get("passing") is not None and result["passing"] != passing:
            raise ValueError("Stored passing label disagrees with the judge threshold of 8")
        return float(value if metric == "judge_score" else passing)
    if metric == "response_time_seconds":
        value = record.get(metric)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError("Response time must be a finite non-negative number")
        return float(value)
    if metric == "citation_precision":
        return citation_scores(record)[0]
    if metric == "citation_recall":
        return citation_scores(record)[1]
    raise ValueError(f"Unsupported metric: {metric}")


def source_cluster_id(record, fallback_uid=None):
    meta = record.get("meta_info", {}) or {}
    cluster = str(record.get("source_cluster_id") or meta.get("source_cluster_id") or "").strip()
    if cluster:
        return cluster
    source_document = meta.get("source_document_id")
    source = source_document.strip() if isinstance(source_document, str) else ""
    source = source or meta.get("file_name") or fallback_uid
    return str(source or "").strip().replace("\\", "/").rsplit("/", 1)[-1] or None


def _run_provenance(record, path):
    config = record.get("run_config")
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise ValueError(f"Run configuration must be a JSON object in {path}")
    record_id = record.get("run_id")
    config_id = config.get("run_id")
    if any(value is not None and (not isinstance(value, str) or not value.strip()) for value in (record_id, config_id)):
        raise ValueError(f"Run ID must be a non-empty string in {path}")
    if record_id is not None and config_id is not None and record_id != config_id:
        raise ValueError(f"Run ID disagrees with its configuration in {path}")
    stable_config = {key: value for key, value in config.items() if key not in RUN_SPECIFIC_FIELDS}
    runtime = config.get("runtime")
    if runtime is not None:
        if not isinstance(runtime, dict):
            raise ValueError(f"Runtime configuration must be a JSON object in {path}")
        recorded_runtime = {key: value for key, value in runtime.items() if key in RUNTIME_FIELDS}
        if recorded_runtime:
            stable_config["runtime"] = recorded_runtime
    return {
        "run_id": record_id or config_id,
        "seed": config.get("generation_seed", config.get("seed")),
        "configuration_sha256": config.get("configuration_sha256"),
        "configuration": stable_config or None,
    }


def load_run(path, metrics, *, include_provenance=False):
    records = load_jsonl(path)
    by_uid = {}
    provenance = None
    for record in records:
        uid = record.get("uid")
        if not isinstance(uid, str) or not uid.strip():
            raise ValueError(f"Record without uid in {path}")
        if uid in by_uid:
            raise ValueError(f"Duplicate uid {uid} in {path}")
        current = _run_provenance(record, path)
        if provenance is None:
            provenance = current
        elif current != provenance:
            raise ValueError(f"Run IDs or configurations differ within {path}")
        by_uid[uid] = {
            **{metric: value_for(record, metric) for metric in metrics},
            "__source_cluster": source_cluster_id(record),
            "__identity": record_identity(record),
        }
    if not by_uid:
        raise ValueError(f"No scored records in {path}")
    return (by_uid, provenance) if include_provenance else by_uid


def _source_cluster_interval(values, clusters, resamples, rng):
    known = sum(bool(cluster) for cluster in clusters)
    if known != len(values):
        return None, None, known
    cluster_names, cluster_indices = np.unique(np.asarray(clusters, dtype=str), return_inverse=True)
    count = len(cluster_names)
    if count < 2:
        return None, count, known
    cluster_sum = np.bincount(cluster_indices, weights=values, minlength=count)
    cluster_count = np.bincount(cluster_indices, minlength=count)
    cluster_means = np.empty(resamples, dtype=float)
    for index in range(resamples):
        sampled = rng.integers(0, count, size=count)
        multiplicity = np.bincount(sampled, minlength=count)
        denominator = float(np.dot(multiplicity, cluster_count))
        cluster_means[index] = float(np.dot(multiplicity, cluster_sum) / denominator)
    interval = np.quantile(cluster_means, [0.025, 0.975]).tolist()
    return interval, count, known


def mean_ci_and_paired_test(differences, clusters, resamples, seed, metric=None):
    values = np.asarray(differences, dtype=float)
    if not len(values) or len(values) != len(clusters) or not np.isfinite(values).all() or resamples < 1:
        raise ValueError("Paired analysis requires finite differences, matching clusters, and positive resamples")
    rng = np.random.default_rng(seed)
    bootstrap_means = np.empty(resamples, dtype=float)
    randomized_means = np.empty(resamples, dtype=float)
    chunk_size = max(1, min(512, resamples))
    for start in range(0, resamples, chunk_size):
        stop = min(start + chunk_size, resamples)
        count = stop - start
        indices = rng.integers(0, len(values), size=(count, len(values)))
        bootstrap_means[start:stop] = values[indices].mean(axis=1)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(count, len(values)))
        randomized_means[start:stop] = (values * signs).mean(axis=1)
    observed = float(values.mean())
    low, high = np.quantile(bootstrap_means, [0.025, 0.975])
    p_value = (np.count_nonzero(np.abs(randomized_means) >= abs(observed)) + 1) / (resamples + 1)
    sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    effect = observed / sd if sd > 0 else None
    cluster_interval, cluster_count, cluster_coverage = _source_cluster_interval(values, clusters, resamples, rng)
    return {
        "mean_difference_A_minus_B": observed,
        "bootstrap_95_ci": [float(low), float(high)],
        "source_cluster_bootstrap_95_ci": cluster_interval,
        "paired_randomization_p": float(p_value),
        "paired_effect_size_dz": None if metric in RATE_METRICS else effect,
        "paired_rate_difference_pp": 100.0 * observed if metric in RATE_METRICS else None,
        "n_source_clusters": cluster_count,
        "n_queries_with_source_cluster": cluster_coverage,
        "n_queries": int(len(values)),
        "bootstrap_resamples": int(resamples),
        "randomization_draws": int(resamples),
    }


def summarize_runs(runs, uids, metric):
    run_means = [float(np.mean([run[uid][metric] for uid in uids])) for run in runs]
    return {
        "n_runs": len(run_means),
        "run_means": run_means,
        "mean_across_runs": float(statistics.mean(run_means)),
        "sd_across_runs": float(statistics.stdev(run_means)) if len(run_means) > 1 else None,
    }


def _assert_distinct_run_paths(paths, label):
    resolved = [Path(path).resolve() for path in paths]
    for index, path in enumerate(resolved):
        for other in resolved[:index]:
            if path == other or (path.exists() and other.exists() and path.samefile(other)):
                raise ValueError(f"{label} must contain distinct run files")


def _load_repeated_runs(paths, metrics, label):
    loaded = [load_run(path, metrics, include_provenance=True) for path in paths]
    run_ids = [info["run_id"] for _, info in loaded if info["run_id"] is not None]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError(f"{label} contains duplicate recorded run IDs")
    unlabelled = [sha256_file(path) for path, (_, info) in zip(paths, loaded) if info["run_id"] is None]
    if len(unlabelled) != len(set(unlabelled)):
        raise ValueError(f"{label} contains identical run files without run IDs")
    configurations = [info["configuration"] for _, info in loaded if info["configuration"] is not None]
    if configurations and len(configurations) != len(loaded):
        raise ValueError(f"{label} mixes runs with and without recorded configurations")
    if configurations and any(config != configurations[0] for config in configurations[1:]):
        raise ValueError(f"{label} contains runs with different configurations")
    return [run for run, _ in loaded], len(configurations)


def _analysis_output_path(output, input_paths):
    destination = Path(output).resolve()
    for path in map(Path, input_paths):
        source = path.resolve()
        if destination == source or (destination.exists() and source.exists() and destination.samefile(source)):
            raise ValueError(f"The analysis output must not overwrite an input file: {path}")
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description="Summarize repeated ArchiRAG runs and optionally compare a second configuration.")
    parser.add_argument("--system_a", nargs="+", required=True)
    parser.add_argument("--system_b", nargs="+")
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["f1", "judge_score", "judge_pass", "response_time_seconds"],
        choices=["f1", "judge_score", "judge_pass", "response_time_seconds", "citation_precision", "citation_recall", "recall_at_1", "recall_at_5", "recall_at_10", "final_pool_recall"],
    )
    parser.add_argument("--bootstrap_resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--expected-runs", type=int, help="Required run count per system")
    parser.add_argument("--expected-queries", type=int, help="Required count of identical query IDs in each run")
    parser.add_argument("--expected-clusters", type=int, help="Required distinct source clusters with complete source coverage")
    parser.add_argument("--output", default="paired_analysis.json")
    args = parser.parse_args(argv)
    if args.system_b is not None and len(args.system_a) != len(args.system_b):
        raise SystemExit("Both systems must provide the same number of repeated-run files")
    if args.bootstrap_resamples < 1:
        raise SystemExit("bootstrap_resamples must be positive")
    for name in ("expected_runs", "expected_queries", "expected_clusters"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.expected_runs is not None and len(args.system_a) != args.expected_runs:
        raise ValueError(f"Expected {args.expected_runs} runs per system, found {len(args.system_a)}")
    paths = [*args.system_a, *(args.system_b or [])]
    _assert_distinct_run_paths(paths, "Analysis inputs")
    destination = _analysis_output_path(args.output, paths)

    runs_a, configured_a = _load_repeated_runs(args.system_a, args.metrics, "System A")
    runs_b, configured_b = ([], 0) if args.system_b is None else _load_repeated_runs(args.system_b, args.metrics, "System B")
    all_runs = runs_a + runs_b
    uid_sets = [set(run) for run in all_runs]
    if any(uids != uid_sets[0] for uids in uid_sets[1:]):
        raise SystemExit("Repeated-run files must contain exactly the same uid set")
    uids = sorted(uid_sets[0], key=str)
    if args.expected_queries is not None and len(uids) != args.expected_queries:
        raise ValueError(f"Expected {args.expected_queries} queries per run, found {len(uids)}")
    for uid in uids:
        if any(run[uid]["__identity"] != runs_a[0][uid]["__identity"] for run in all_runs[1:]):
            raise ValueError(f"Question, reference answer, gold page, or source cluster differs for uid {uid}")
    clusters = [runs_a[0][uid]["__source_cluster"] for uid in uids]
    cluster_coverage = sum(bool(cluster) for cluster in clusters)
    cluster_count = len(set(clusters)) if cluster_coverage == len(uids) else None
    if args.expected_clusters is not None and cluster_count != args.expected_clusters:
        observed = cluster_count if cluster_count is not None else f"unknown ({cluster_coverage}/{len(uids)} queries have source clusters)"
        raise ValueError(f"Expected {args.expected_clusters} source clusters, found {observed}")
    result = {
        "system_a": [str(Path(path)) for path in args.system_a],
        "query_count": len(uids),
        "n_runs_per_system": len(runs_a),
        "n_source_clusters": cluster_count,
        "n_queries_with_source_cluster": cluster_coverage,
        "runs_with_configuration": {"system_a": configured_a},
        "metrics": {},
    }
    if args.system_b is not None:
        result["system_b"] = [str(Path(path)) for path in args.system_b]
        result["runs_with_configuration"]["system_b"] = configured_b
    for metric_index, metric in enumerate(args.metrics):
        metric_result = {"system_a": summarize_runs(runs_a, uids, metric)}
        result["metrics"][metric] = metric_result
        if not runs_b:
            continue
        a_by_uid = {
            uid: float(np.mean([run[uid][metric] for run in runs_a]))
            for uid in uids
        }
        b_by_uid = {
            uid: float(np.mean([run[uid][metric] for run in runs_b]))
            for uid in uids
        }
        differences = [a_by_uid[uid] - b_by_uid[uid] for uid in uids]
        metric_result.update({
            "system_b": summarize_runs(runs_b, uids, metric),
            "paired_query_analysis": mean_ci_and_paired_test(
                differences,
                clusters,
                args.bootstrap_resamples,
                args.seed + metric_index,
                metric=metric,
            ),
        })
    report = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    write_json_artifact(destination, result)
    print(report)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
