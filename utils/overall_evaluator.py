import math
import statistics

from utils.answer_metrics import compute_f1
from utils.evidence_ids import evidence_page_set, gold_page_ids, ranked_page_ids


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _percentile(sorted_values, probability):
    if not sorted_values:
        return None
    position = (len(sorted_values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1 - fraction) + sorted_values[upper] * fraction


def _distribution(values):
    numbers = sorted(number for value in values if (number := _finite_number(value)) is not None)
    if not numbers:
        return {"count": 0, "mean": None, "sd": None, "median": None, "iqr": [None, None], "min": None, "max": None}
    return {
        "count": len(numbers),
        "mean": statistics.fmean(numbers),
        "sd": statistics.stdev(numbers) if len(numbers) > 1 else 0.0,
        "median": statistics.median(numbers),
        "iqr": [_percentile(numbers, 0.25), _percentile(numbers, 0.75)],
        "min": numbers[0],
        "max": numbers[-1],
    }


def _mean(values):
    return statistics.fmean(values) if values else 0.0


def recall_at_k(relevant_docs, retrieved_docs, k):
    if len(relevant_docs) != len(retrieved_docs):
        raise ValueError("Relevant and retrieved page lists must have equal lengths")
    if not relevant_docs:
        return 0.0
    hits = []
    for expected, ranked in zip(relevant_docs, retrieved_docs):
        gold = set(expected)
        candidates = list(ranked)
        if k is not None:
            candidates = candidates[:max(0, int(k))]
        hits.append(float(bool(gold.intersection(candidates))))
    return _mean(hits)


def _metric_rows(records):
    rows = []
    for record in records:
        expected = set(gold_page_ids(record))
        ranked = ranked_page_ids(record) if record.get("recall_results") is not None else None
        pool = record.get("final_candidate_pages")
        if pool is not None:
            pool = evidence_page_set(pool, label="Final-pool recall", allow_single=True)
        citations = record.get("answer_citations")
        if citations is not None:
            citations = evidence_page_set(citations, label="Citation attribution", allow_single=True)
        matches = expected.intersection(citations) if len(expected) == 1 and citations is not None else None
        precision = (len(matches) / len(citations) if citations else 0.0) if matches is not None else None
        recall = len(matches) / len(expected) if matches is not None else None
        gold_answer = record.get("reference_answer")
        answer = record.get("response")
        answer_f1 = compute_f1(answer, gold_answer) if isinstance(answer, str) and isinstance(gold_answer, str) else None
        rows.append({
            "gold": expected,
            "ranked": ranked,
            "pool": pool,
            "citations": citations,
            "citation_precision": precision,
            "citation_recall": recall,
            "answer_f1": answer_f1,
        })
    return rows


def _usage_distribution(records, field):
    columns = {name: [] for name in ("calls", "prompt_tokens", "completion_tokens", "total_tokens")}
    for record in records:
        usage = record.get(field)
        if not isinstance(usage, dict):
            continue
        for name in columns:
            number = _finite_number(usage.get(name))
            if number is not None:
                columns[name].append(number)
    return {name: _distribution(values) for name, values in columns.items()}


def _usage_by_stage(records):
    totals = {}
    for record in records:
        logs = record.get("dialogue_logs") or []
        if not isinstance(logs, list):
            continue
        for entry in logs:
            if not isinstance(entry, dict):
                continue
            stage = entry.get("stage")
            metadata = entry.get("metadata") or {}
            usage = metadata.get("usage") or {}
            if not isinstance(stage, str) or not isinstance(usage, dict):
                continue
            stage_total = totals.setdefault(stage, {
                **{key: 0 for key in ("calls", "prompt_tokens", "completion_tokens", "total_tokens")},
                "calls_with_missing_usage": {key: 0 for key in ("prompt_tokens", "completion_tokens", "total_tokens")},
            })
            stage_total["calls"] += 1
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                number = usage.get(key)
                if type(number) is int and number >= 0:
                    if stage_total[key] is not None:
                        stage_total[key] += number
                else:
                    stage_total[key] = None
                    stage_total["calls_with_missing_usage"][key] += 1
    return totals


def _retrieval_distributions(records):
    fields = {
        "text_channel_gmm_output": ("gmm_retained_text", "text"),
        "visual_channel_gmm_output": ("gmm_retained_visual", "visual"),
        "after_fusion_dedup_before_topk": ("fused_candidates_before_topk", None),
    }
    collected = {name: [] for name in fields}
    for record in records:
        trajectory = record.get("retrieval_trajectory") or {}
        steps = trajectory.get("steps", []) if isinstance(trajectory, dict) else []
        if not isinstance(steps, list):
            continue
        for step in steps:
            metadata = step.get("retrieval_metadata") or {} if isinstance(step, dict) else {}
            gmm = metadata.get("gmm")
            gmm_disabled = gmm is False or (isinstance(gmm, dict) and gmm.get("enabled") is False)
            channels = metadata.get("active_channels")
            for output_name, (input_name, channel) in fields.items():
                if channel and (gmm_disabled or (isinstance(channels, list) and channel not in channels)):
                    continue
                value = _finite_number(metadata.get(input_name))
                if value is not None:
                    collected[output_name].append(value)
    return {name: _distribution(values) for name, values in collected.items()}


def _judge_summary(records):
    scores = []
    passing = []
    errors = 0
    for record in records:
        result = record.get("eval_result") or {}
        if not isinstance(result, dict):
            continue
        score = result.get("score")
        if score is not None:
            if type(score) is not int or not 1 <= score <= 10:
                raise ValueError("Judge scores must be integers from 1 to 10 or null")
            pass_value = int(score >= 8)
            if result.get("passing") is not None and result["passing"] != pass_value:
                raise ValueError("Stored passing label disagrees with the judge threshold of 8")
            scores.append(score)
            passing.append(pass_value)
        errors += int(bool(result.get("judge_error")))
    return {
        "score": _mean(scores) if scores else None,
        "passing": _mean(passing) if passing else None,
        "judge_scored": len(scores),
        "judge_errors": errors,
    }


def eval_search(examples):
    records = list(examples)
    rows = _metric_rows(records)
    result = {}
    total = len(rows)
    ranked_rows = [row for row in rows if len(row["gold"]) == 1 and row["ranked"] is not None]
    for cutoff in (1, 5, 10):
        result[f"Recall@{cutoff}"] = recall_at_k(
            [row["gold"] for row in ranked_rows],
            [row["ranked"] for row in ranked_rows],
            cutoff,
        ) if len(ranked_rows) == total and total else None
    pool_rows = [row for row in rows if len(row["gold"]) == 1 and row["pool"] is not None]
    result["Final-pool Recall"] = recall_at_k(
        [row["gold"] for row in pool_rows],
        [row["pool"] for row in pool_rows],
        None,
    ) if len(pool_rows) == total and total else None
    citation_rows = [row for row in rows if row["citation_recall"] is not None]
    all_citations_recorded = len(citation_rows) == total and total > 0
    result["Citation precision"] = _mean([row["citation_precision"] for row in citation_rows]) if all_citations_recorded else None
    result["Citation recall"] = _mean([row["citation_recall"] for row in citation_rows]) if all_citations_recorded else None
    result["evidence_scored"] = {"ranked": len(ranked_rows), "final_pool": len(pool_rows), "citations": len(citation_rows)}
    f1_scores = [row["answer_f1"] for row in rows if row["answer_f1"] is not None]
    result["F1"] = _mean(f1_scores) if f1_scores else None
    result["query_count"] = len(records)
    result["answer_scored"] = len(f1_scores)
    result["metric_aggregation"] = "macro mean across query-level values; citations are unique page IDs"
    result.update(_judge_summary(records))
    for field in ("response_time_seconds", "judge_time_seconds"):
        times = [number for record in records if (number := _finite_number(record.get(field))) is not None]
        if any(value < 0 for value in times):
            raise ValueError("Recorded durations cannot be negative")
        result[field] = _mean(times) if times else None
        result[field + "_count"] = len(times)
    result["generation_usage"] = _usage_distribution(records, "generation_usage")
    result["judge_generation_usage"] = _usage_distribution(records, "judge_generation_usage")
    result["generation_usage_by_stage"] = _usage_by_stage(records)
    result["retrieval_hops"] = _distribution([
        len((record.get("retrieval_trajectory") or {}).get("steps", []))
        for record in records
        if isinstance(record.get("retrieval_trajectory"), dict)
    ])
    result["final_candidate_pool_unique_pages"] = _distribution([len(row["pool"]) for row in rows if row["pool"] is not None])
    result["retrieval_candidate_distributions_per_hop"] = _retrieval_distributions(records)
    return result


def eval_search_type_wise(examples):
    groups = {}
    for record in examples:
        category = record.get("category_code")
        if category is None:
            category = (record.get("meta_info") or {}).get("category_code")
        if category is None:
            category = record.get("category_en") or "unknown"
        key = f"category:{category}"
        groups.setdefault(key, []).append(record)
    return {key: eval_search(records) for key, records in sorted(groups.items())}
