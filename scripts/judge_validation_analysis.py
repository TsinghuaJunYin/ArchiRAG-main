import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.paired_analysis import _analysis_output_path, _assert_distinct_run_paths, _load_repeated_runs, load_jsonl
from utils.run_metadata import write_json_artifact


def _score(value, label):
    if type(value) is not int or not 1 <= value <= 10:
        raise ValueError(f"{label} must be an integer from 1 through 10")
    return value


def _rank(values):
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2
        start = end
    return ranks


def _correlation(left, right):
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    left_centered = left - left.mean()
    right_centered = right - right.mean()
    denominator = float(np.sqrt(np.dot(left_centered, left_centered) * np.dot(right_centered, right_centered)))
    if denominator == 0:
        return None
    return float(np.dot(left_centered, right_centered) / denominator)


def _icc_2k(matrix):
    matrix = np.asarray(matrix, dtype=float)
    object_count, rater_count = matrix.shape
    if object_count < 2 or rater_count < 2:
        raise ValueError("ICC(2,k) requires at least two records and two raters")
    grand_mean = float(matrix.mean())
    row_means = matrix.mean(axis=1)
    column_means = matrix.mean(axis=0)
    ms_rows = rater_count * float(np.square(row_means - grand_mean).sum()) / (object_count - 1)
    ms_columns = object_count * float(np.square(column_means - grand_mean).sum()) / (rater_count - 1)
    residual = matrix - row_means[:, None] - column_means[None, :] + grand_mean
    ms_error = float(np.square(residual).sum()) / ((object_count - 1) * (rater_count - 1))
    denominator = ms_rows + (ms_columns - ms_error) / object_count
    if math.isclose(denominator, 0.0):
        return None
    return float((ms_rows - ms_error) / denominator)


def _fleiss_kappa(labels):
    labels = np.asarray(labels, dtype=int)
    if labels.ndim != 2 or labels.shape[1] < 2:
        raise ValueError("Fleiss' kappa requires a two-dimensional matrix with at least two ratings per record")
    category_count = int(labels.max()) + 1
    counts = np.stack([(labels == category).sum(axis=1) for category in range(category_count)], axis=1)
    rater_count = labels.shape[1]
    agreement = np.sum(counts * (counts - 1), axis=1) / (rater_count * (rater_count - 1))
    observed = float(agreement.mean())
    proportions = counts.sum(axis=0) / (labels.shape[0] * rater_count)
    expected = float(np.square(proportions).sum())
    if math.isclose(1.0 - expected, 0.0):
        return None
    return float((observed - expected) / (1.0 - expected))


def _cohen_kappa(reference, prediction):
    reference = np.asarray(reference, dtype=int)
    prediction = np.asarray(prediction, dtype=int)
    observed = float(np.mean(reference == prediction))
    expected = float(np.mean(reference) * np.mean(prediction) + (1 - np.mean(reference)) * (1 - np.mean(prediction)))
    if math.isclose(1.0 - expected, 0.0):
        return None
    return float((observed - expected) / (1.0 - expected))


def _class_metrics(reference, prediction, label):
    true_positive = int(np.sum((reference == label) & (prediction == label)))
    false_positive = int(np.sum((reference != label) & (prediction == label)))
    false_negative = int(np.sum((reference == label) & (prediction != label)))
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def analyze_expert_validation(path, expected_count=360, threshold=8):
    if type(threshold) is not int or not 1 <= threshold <= 10:
        raise ValueError("The pass threshold must be an integer from 1 to 10")
    if type(expected_count) is not int or expected_count < 2:
        raise ValueError("Expert agreement requires at least two records")
    records = load_jsonl(path)
    if len(records) != expected_count:
        raise ValueError(f"Expected {expected_count} expert-validation records, found {len(records)}")
    seen = set()
    judge_scores = []
    expert_scores = []
    for index, record in enumerate(records):
        uid = record.get("uid")
        if not isinstance(uid, str) or not uid.strip() or uid in seen:
            raise ValueError(f"Record {index} has a missing or duplicate uid")
        seen.add(uid)
        judge_value = record.get("judge_score", (record.get("eval_result") or {}).get("score"))
        ratings = record.get("expert_scores")
        if not isinstance(ratings, list) or len(ratings) != 3:
            raise ValueError(f"Record {uid} must contain exactly three expert_scores")
        judge_scores.append(_score(judge_value, f"{uid}.judge_score"))
        expert_scores.append([_score(value, f"{uid}.expert_scores") for value in ratings])

    expert_matrix = np.asarray(expert_scores, dtype=float)
    expert_means = expert_matrix.mean(axis=1)
    expert_labels = (expert_matrix >= threshold).astype(int)
    majority_labels = (expert_labels.sum(axis=1) >= 2).astype(int)
    judge_values = np.asarray(judge_scores, dtype=int)
    judge_labels = (judge_values >= threshold).astype(int)
    confusion = {
        "expert_pass_judge_pass": int(np.sum((majority_labels == 1) & (judge_labels == 1))),
        "expert_pass_judge_fail": int(np.sum((majority_labels == 1) & (judge_labels == 0))),
        "expert_fail_judge_pass": int(np.sum((majority_labels == 0) & (judge_labels == 1))),
        "expert_fail_judge_fail": int(np.sum((majority_labels == 0) & (judge_labels == 0))),
    }
    per_class = {
        "pass": _class_metrics(majority_labels, judge_labels, 1),
        "fail": _class_metrics(majority_labels, judge_labels, 0),
    }
    per_class["macro_f1"] = (per_class["pass"]["f1"] + per_class["fail"]["f1"]) / 2
    return {
        "n_records": len(records),
        "n_experts": 3,
        "pass_threshold": threshold,
        "icc_2_k": _icc_2k(expert_matrix),
        "fleiss_kappa_pass_fail": _fleiss_kappa(expert_labels),
        "spearman_rho_judge_vs_mean_expert": _correlation(_rank(judge_values), _rank(expert_means)),
        "majority_reference_confusion": confusion,
        "majority_reference_accuracy": float(np.mean(majority_labels == judge_labels)),
        "cohen_kappa_judge_vs_majority": _cohen_kappa(majority_labels, judge_labels),
        "class_metrics": per_class,
    }


def analyze_paired_threshold_sensitivity(archirag_paths, baseline_paths):
    if len(archirag_paths) != 3 or len(baseline_paths) != 3:
        raise ValueError("Threshold sensitivity requires three runs for each system")
    paths = [*archirag_paths, *baseline_paths]
    _assert_distinct_run_paths(paths, "Both systems together")
    archirag_runs, _ = _load_repeated_runs(archirag_paths, ["judge_score"], "ArchiRAG")
    baseline_runs, _ = _load_repeated_runs(baseline_paths, ["judge_score"], "Baseline")
    all_runs = archirag_runs + baseline_runs
    uid_set = set(archirag_runs[0])
    if any(set(run) != uid_set for run in all_runs[1:]):
        raise ValueError("Threshold-sensitivity runs for both systems must contain identical uid sets")
    full_identity = True
    for uid in uid_set:
        identities = [run[uid]["__identity"] for run in all_runs]
        known = [identity for identity in identities if all(isinstance(field, str) for field in identity[:2])]
        if known and any(value != known[0] for value in known[1:]):
            raise ValueError(f"Query/reference identity differs across threshold runs for {uid}")
        full_identity = full_identity and len(known) == len(all_runs)
    systems = {"archirag": archirag_runs, "baseline": baseline_runs}
    output = {}
    for system_name, runs in systems.items():
        thresholds = {}
        for threshold in range(6, 11):
            rates = [float(np.mean([row["judge_score"] >= threshold for row in run.values()])) for run in runs]
            thresholds[str(threshold)] = {
                "run_rates_percent": [100.0 * rate for rate in rates],
                "mean_percent": 100.0 * float(np.mean(rates)),
                "sd_percent": 100.0 * float(np.std(rates, ddof=1)),
            }
        output[system_name] = {"n_runs": len(runs), "n_queries": len(uid_set), "thresholds": thresholds, "identity_validation": "query_reference_source_and_uid" if full_identity else "uid_only_or_partial_identity"}
    for threshold in range(6, 11):
        result = output["archirag"]["thresholds"][str(threshold)]
        result["difference_from_baseline_pp"] = result["mean_percent"] - output["baseline"]["thresholds"][str(threshold)]["mean_percent"]
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--expert_validation", default=None)
    parser.add_argument("--expected_expert_records", type=int, default=360)
    parser.add_argument("--threshold", type=int, default=8)
    parser.add_argument("--archirag_runs", nargs="+", default=None)
    parser.add_argument("--baseline_runs", nargs="+", default=None)
    parser.add_argument("--output", default="judge_validation_analysis.json")
    args = parser.parse_args()
    if not args.expert_validation and not args.archirag_runs and not args.baseline_runs:
        parser.error("Provide expert-validation data or at least one set of repeated system runs")
    if not 1 <= args.threshold <= 10 or args.expected_expert_records < 2:
        parser.error("The threshold must be 1–10 and expected record count must be at least two")
    if bool(args.archirag_runs) != bool(args.baseline_runs):
        parser.error("Provide both --archirag_runs and --baseline_runs for a paired threshold comparison")
    paths = (args.archirag_runs or []) + (args.baseline_runs or [])
    if args.expert_validation:
        paths.append(args.expert_validation)
    destination = _analysis_output_path(args.output, paths)
    report = {}
    if args.expert_validation:
        report["expert_meta_evaluation"] = analyze_expert_validation(
            args.expert_validation,
            expected_count=args.expected_expert_records,
            threshold=args.threshold,
        )
    if args.archirag_runs:
        if len(args.archirag_runs) != 3 or len(args.baseline_runs) != 3:
            parser.error("Threshold sensitivity requires three runs for each system")
        report["threshold_sensitivity"] = analyze_paired_threshold_sensitivity(
            args.archirag_runs,
            args.baseline_runs,
        )
    write_json_artifact(destination, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
