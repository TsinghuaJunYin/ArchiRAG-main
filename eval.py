import hashlib
import json
import os
import re
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

from filelock import FileLock, Timeout as FileLockTimeout
from openai import APIError
from tqdm import tqdm

from agent.agent_prompt import generic_evidence_prompt, inspector_prompt, no_retrieval_prompt, reviewer_prompt, retrieval_planner_prompt, surveyor_prompt
from agent.iterative_retrieval import PLANNER_MAX_RETRIES, ArchiRAGWorkflow
from archirag_agents import EvidenceResponseError
from llms.evaluator import DEFAULT_SYSTEM_TEMPLATE, Evaluator
from llms.llm import ARCHIRAG_STAGE_DECODING, CompletionResponseError, LLM, _resolve_generation_seed
from llms.vl_embedding import detect_vl_embedding_kind
from scripts.preflight import _inspect_local_render_sources, _query_path, build_report
from search_engine import HybridSearchEngine, SearchEngine
from utils.overall_evaluator import eval_search, eval_search_type_wise
from utils.page_paths import IMAGE_SUFFIXES, sanitize_result_paths
from utils.run_metadata import build_runtime_metadata, canonical_hash, decode_jsonl, read_resumable_jsonl, safe_endpoint_url, safe_request_error, sha256_file, sha256_text


ARCHIRAG_VARIANTS = {
    "full": {"use_visual": True, "use_text": True, "gmm": True, "planning_enabled": True, "agent_mode": "role_specific", "generic_agent_calls": 1, "target_total_tokens": None},
    "no_visual": {"use_visual": False, "use_text": True, "gmm": True, "planning_enabled": True, "agent_mode": "role_specific", "generic_agent_calls": 1, "target_total_tokens": None},
    "no_gmm": {"use_visual": True, "use_text": True, "gmm": False, "planning_enabled": True, "agent_mode": "role_specific", "generic_agent_calls": 1, "target_total_tokens": None},
    "no_multi_hop": {"use_visual": True, "use_text": True, "gmm": True, "planning_enabled": False, "agent_mode": "role_specific", "generic_agent_calls": 1, "target_total_tokens": None},
    "no_agent_roles": {"use_visual": True, "use_text": True, "gmm": True, "planning_enabled": True, "agent_mode": "generic", "generic_agent_calls": 1, "target_total_tokens": None},
    "no_retrieval": {"use_visual": False, "use_text": False, "gmm": False, "planning_enabled": False, "agent_mode": "generic", "generic_agent_calls": 1, "target_total_tokens": None},
}

def _query_failure(uid, error, generation_logs=()):
    result = {"uid": uid, "error_type": type(error).__name__}
    if isinstance(error, APIError):
        result["last_error"] = safe_request_error(error)
    if isinstance(error, CompletionResponseError):
        result.update(stage=error.metadata.get("stage"), finish_reason=error.finish_reason)
    if isinstance(error, EvidenceResponseError):
        result.update(stage=error.stage, attempts=error.attempts)
        if error.__cause__ is not None:
            result["last_error"] = safe_request_error(error.__cause__)
    if generation_logs:
        result["model_calls"] = _compact_logs(generation_logs)
        result["generation_usage"] = _usage_totals(generation_logs)
    return result


def _safe_filename_component(value):
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "-", str(value))
    return cleaned.strip(" .-") or "model"


def _bounded_result_name(stem):
    if len(stem.encode("utf-8")) > 160:
        digest = sha256_text(stem)[:16]
        prefix = stem.encode("utf-8")[:143].decode("utf-8", errors="ignore")
        stem = f"{prefix}_{digest}"
    return stem


def _load_jsonl(file_path):
    return decode_jsonl(Path(file_path).read_text(encoding="utf-8-sig"), file_path)


def _read_resume_results(file_path, manifest_path, expected_hash):
    output = Path(file_path)
    manifest_file = Path(manifest_path)
    has_manifest = manifest_file.exists()
    if has_manifest:
        try:
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ValueError("Cannot read the existing run manifest; choose a new run_id") from error
        if not isinstance(manifest, dict):
            raise ValueError("The existing run manifest must be a JSON object; choose a new run_id")
        if _run_config_hash(manifest) != expected_hash or manifest.get("configuration_sha256", expected_hash) != expected_hash:
            raise ValueError("Existing results use a different run configuration; choose a new run_id")
    if not output.exists():
        if not has_manifest and any(
            output.with_name(output.stem + suffix).exists()
            for suffix in ("_failures.json", "_eval.json", "_eval_type_wise.json")
        ):
            raise ValueError("Cannot identify the configuration of existing run artifacts; choose a new run_id")
        return [], None
    records, incomplete_tail = read_resumable_jsonl(output)
    if not has_manifest and (not records or incomplete_tail is not None):
        raise ValueError("Existing results are empty or incomplete and have no run manifest; choose a new run_id")
    return records, incomplete_tail


def _prompt_hashes():
    prompts = {
        "surveyor": surveyor_prompt,
        "inspector": inspector_prompt,
        "reviewer": reviewer_prompt,
        "generic_evidence": generic_evidence_prompt,
        "no_retrieval": no_retrieval_prompt,
        "retrieval_planner": retrieval_planner_prompt,
        "evaluator": DEFAULT_SYSTEM_TEMPLATE,
    }
    return {name: sha256_text(prompt) for name, prompt in prompts.items()}


def _usage_totals(logs):
    calls = list(logs or [])
    totals = {"calls": len(calls), "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    absent = {name: 0 for name in ("prompt_tokens", "completion_tokens", "total_tokens")}
    for record in calls:
        metadata = record.get("metadata") or {}
        usage = metadata.get("usage") or {}
        for name in absent:
            amount = usage.get(name)
            if type(amount) is int and amount >= 0:
                totals[name] += amount
            else:
                absent[name] += 1
    for name, count in absent.items():
        if count:
            totals[name] = None
    totals["calls_with_missing_usage"] = absent
    return totals


def _compact_logs(logs):
    fields = ("base_url", "api_model", "request_mode", "request_profile", "stage", "decoding", "seed", "image_count", "usage", "status", "error_type", "response_model", "request_id", "completion_id", "finish_reason", "prompt_sha256", "response_sha256", "images")
    compact = []
    for record in logs or []:
        metadata = record.get("metadata") or {}
        compact.append({
            "timestamp": record.get("timestamp"),
            "stage": record.get("stage"),
            "backend": record.get("backend"),
            "configured_model": record.get("configured_model"),
            "metadata": {key: metadata[key] for key in fields if key in metadata},
        })
    return compact


def _append_jsonl(path, records):
    with open(path, "a+b") as stream:
        if stream.tell():
            stream.seek(-1, os.SEEK_END)
            if stream.read(1) != b"\n":
                stream.write(b"\n")
        for record in records:
            stream.write((json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
        stream.flush()
        os.fsync(stream.fileno())


def _write_json_artifact(path, value):
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    descriptor, staging = tempfile.mkstemp(prefix=".artifact-", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staging, path)
    except BaseException:
        try:
            os.unlink(staging)
        except FileNotFoundError:
            pass
        raise


def _run_config_hash(config):
    normalized = dict(config or {})
    normalized.pop("configuration_sha256", None)
    return canonical_hash(normalized)


def _evidence_file_identity(directory, suffixes):
    folder = Path(directory)
    files = sorted(path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in suffixes) if folder.is_dir() else []
    return {"file_count": len(files), "sha256": canonical_hash({path.name: sha256_file(path) for path in files})}


class MMRAG:
    def __init__(
        self,
        dataset=None,
        query_file="rag_dataset.json",
        experiment_type="archirag",
        generate_vlm="Qwen3.5-9B",
        embed_model_name="BAAI/bge-m3",
        embed_model_name_vl=None,
        embed_model_name_text=None,
        workers_num=10,
        topk=10,
        max_hops=3,
        max_candidate_pages=12,
        trace_top_pages=6,
        run_id="run1",
        variant="full",
        judge_model=None,
        judge_base_url=None,
        judge_api_key=None,
        request_profile="qwen",
        seed=0,
        judge_request_profile="auto",
    ):
        supported = {"archirag", "retrieval_infer", "dynamic_hybird_retrieval_infer"}
        if experiment_type not in supported:
            raise ValueError(f"Unsupported experiment_type {experiment_type!r}; choose from {sorted(supported)}")
        self.experiment_type = experiment_type
        if request_profile not in {"qwen", "openai", "auto"}:
            raise ValueError("request_profile must be qwen, openai, or auto")
        self.request_profile = request_profile
        if judge_request_profile not in {"auto", "qwen", "openai"}:
            raise ValueError("judge_request_profile must be auto, qwen, or openai")
        self.judge_request_profile = judge_request_profile
        self.generation_seed = _resolve_generation_seed(seed) if experiment_type == "archirag" else None
        if experiment_type == "dynamic_hybird_retrieval_infer":
            if not isinstance(embed_model_name_vl, str) or not embed_model_name_vl.strip() or not isinstance(embed_model_name_text, str) or not embed_model_name_text.strip():
                raise ValueError("dynamic_hybird_retrieval_infer requires both --embed_model_name_vl and --embed_model_name_text")
        sizes = (workers_num, topk, max_hops, max_candidate_pages, trace_top_pages)
        if any(type(value) is not int or value < 1 for value in sizes):
            raise ValueError("workers, Top-K, hop count, candidate-page budget, and trace-page count must all be positive integers")
        self.workers_num = workers_num
        self.top_k = topk
        self.variant = variant
        if experiment_type == "archirag":
            if variant not in ARCHIRAG_VARIANTS:
                raise ValueError(f"Unknown ArchiRAG variant {variant!r}; choose from {sorted(ARCHIRAG_VARIANTS)}")
            self.variant_config = dict(ARCHIRAG_VARIANTS[variant])
        else:
            if variant != "full":
                raise ValueError("--variant is only supported for --experiment_type archirag")
            self.variant_config = dict(ARCHIRAG_VARIANTS["full"])
        self.max_hops = 1 if variant in {"no_multi_hop", "no_retrieval"} else max_hops
        self.max_candidate_pages = max_candidate_pages
        self.trace_top_pages = trace_top_pages
        self.run_id = re.sub(r"[^A-Za-z0-9._-]+", "_", str(run_id)).strip("._-")
        if not self.run_id:
            raise ValueError("run_id must contain at least one letter or digit")
        if not dataset:
            raise ValueError("Provide the dataset folder name with --dataset.")
        folder = Path(str(dataset))
        if folder.is_absolute() or len(folder.parts) != 1 or str(dataset) in {".", ".."}:
            raise ValueError("--dataset must be a single directory name under ./data")
        self.dataset = str(dataset)
        self.query_file = str(query_file)
        _query_path(folder, self.query_file)
        self.embed_model_name_vl = embed_model_name_vl or ("vidore/colqwen2-v1.0" if experiment_type == "archirag" else None)
        self.embed_model_name_text = embed_model_name_text or ("BAAI/bge-m3" if experiment_type == "archirag" else None)
        self.dataset_dir = os.path.join("./data", self.dataset)
        self.img_dir = os.path.join(self.dataset_dir, "img")
        self.results_dir = os.path.join(self.dataset_dir, "results")
        self.debug_logs_dir = os.path.join(self.results_dir, "debug_logs")
        self._output_lock = Lock()
        source_map_sha256 = None
        self.preflight_query_sha256 = None
        if experiment_type == "archirag":
            readiness = build_report("./data", self.dataset, self.query_file, variant=variant)
            if not readiness["passed"]:
                raise ValueError("Dataset preflight failed: " + "; ".join(readiness["errors"]))
            source_map_sha256 = readiness["checks"].get("source_map_sha256")
            self.preflight_query_sha256 = readiness["checks"].get("query_file_sha256")
        self.judge_model_name = judge_model or os.getenv("ARCHIRAG_JUDGE_MODEL", "gpt-5.4")
        self.judge_base_url = judge_base_url or os.getenv("ARCHIRAG_JUDGE_BASE_URL")
        self.judge_api_key = judge_api_key if judge_api_key is not None else os.getenv("ARCHIRAG_JUDGE_API_KEY")
        needs_generation = experiment_type == "archirag"
        self.evaluator = (
            Evaluator(self.judge_model_name, base_url=self.judge_base_url, api_key=self.judge_api_key, request_profile=self.judge_request_profile)
            if needs_generation
            else None
        )
        self.vlm = LLM(model_name=generate_vlm, request_profile=request_profile, seed=self.generation_seed) if needs_generation else None
        self.runtime_metadata = build_runtime_metadata(Path(__file__).resolve().parent)
        self.prompt_hashes = _prompt_hashes()
        self.run_config = self._build_run_config(generate_vlm, embed_model_name, judge_model)
        if source_map_sha256 is not None:
            self.run_config["annotation_source_map_sha256"] = source_map_sha256
        self.search_engine = None if (experiment_type == "archirag" and variant == "no_retrieval") else self._build_search_engine(embed_model_name, topk)
        self.run_config["index_provenance"] = getattr(self.search_engine, "index_provenance", None)
        if needs_generation and self.search_engine is not None:
            self.run_config["evidence_files"] = self._evidence_files()
        self.eval_func = self._select_evaluator(embed_model_name, generate_vlm)
        self.output_file_path = os.path.join(self.results_dir, self.output_file_name)

    def _evidence_files(self):
        dataset = Path(self.dataset_dir)
        files = {
            "page_images": _evidence_file_identity(self.img_dir, IMAGE_SUFFIXES),
            "aligned_page_text": _evidence_file_identity(dataset / "ppocr", {".txt"}),
        }
        if self.variant_config["agent_mode"] == "role_specific":
            files["region_annotations"] = _evidence_file_identity(dataset / "vlmocr", {".json"})
        return files

    def _build_run_config(self, generator, default_embedding, requested_judge):
        active = self.variant_config
        both = active["use_visual"] and active["use_text"]
        config = {
            "experiment_type": self.experiment_type,
            "variant": self.variant,
            "evaluation_workers": self.workers_num,
            "judge_workers": self.workers_num if self.evaluator is not None else None,
            "generator": generator,
            "generation_request_profile": getattr(self, "request_profile", "qwen"),
            "generation_seed": getattr(self, "generation_seed", 0),
            "judge_model": self.judge_model_name,
            "judge_request_profile": self.judge_request_profile,
            "judge_base_url": safe_endpoint_url(self.judge_base_url),
            "judge_api_key_configured": bool(self.judge_api_key),
            "text_retriever": self.embed_model_name_text if active["use_text"] else None,
            "visual_retriever": self.embed_model_name_vl if active["use_visual"] else None,
            "retrieval": {
                "mode": "disabled" if self.variant == "no_retrieval" else "two-channel page retrieval" if both else "text page retrieval",
                "candidate_unit": "unique_page",
                "initial_candidates_per_channel": 100 if self.variant != "no_retrieval" else None,
                "text_chunk_size": 1024 if active["use_text"] else None,
                "text_chunk_overlap": 0 if active["use_text"] else None,
                "text_chunk_to_page_aggregation": "maximum_chunk_score_per_page_before_gmm" if active["use_text"] else None,
                "text_candidate_overfetch": "double_requested_index_nodes_until_100_unique_pages_or_exhaustion" if active["use_text"] else None,
                "gmm_enabled": active["gmm"],
                "gmm_input_per_channel": 20 if active["gmm"] else None,
                "gmm_n_components": 2 if active["gmm"] else None,
                "gmm_n_init": 1 if active["gmm"] else None,
                "gmm_random_state": 0 if active["gmm"] else None,
                "gmm_posterior_threshold": 0.5 if active["gmm"] else None,
                "gmm_min_retained": 5 if active["gmm"] else None,
                "gmm_max_retained": 10 if active["gmm"] else None,
                "gmm_fallback": "top-ranked candidates if fewer than 5 pass threshold or scores are degenerate" if active["gmm"] else None,
                "fusion": "per-channel min-max normalization and alpha*text+(1-alpha)*visual" if both else "single active channel; per-query min-max normalized score" if self.variant != "no_retrieval" else None,
                "fusion_alpha": 0.5 if both else None,
                "visual_score_function": "ColQwen2 native multi-vector MaxSim score" if active["use_visual"] else None,
                "top_k_per_round": self.top_k,
                "max_hops": self.max_hops,
                "max_hops_semantics": "includes_initial_retrieval",
                "max_candidate_pages": self.max_candidate_pages,
                "trace_top_pages": self.trace_top_pages,
            },
            "agent_workflow": {
                "planning_enabled": active["planning_enabled"],
                "agent_mode": active["agent_mode"],
                "generic_agent_calls": active["generic_agent_calls"],
                "target_total_tokens": active["target_total_tokens"],
                "token_budget_note": "Target is approximate; per-call max output tokens are capped and actual prompt/completion tokens are logged.",
                "planner_max_attempts": PLANNER_MAX_RETRIES + 1 if active["planning_enabled"] else None,
                "agent_max_attempts": 3,
                "reviewer_always_synthesizes_when_evidence_exists": active["agent_mode"] == "role_specific",
                "region_annotations": "optional vlmocr/page-stem.json; full-page fallback",
            },
            "max_candidate_pages": self.max_candidate_pages,
            "trace_top_pages": self.trace_top_pages,
            "top_k": self.top_k,
            "gmm": active["gmm"] if self.experiment_type == "archirag" else self.experiment_type == "dynamic_hybird_retrieval_infer",
            "fusion_alpha": 0.5 if self.experiment_type == "archirag" and both else None,
            "decoding": {
                stage: self.vlm.model.stage_decoding(stage)
                for stage in ARCHIRAG_STAGE_DECODING if stage != "evaluator"
            } if self.vlm is not None else {},
            "judge_decoding": self.evaluator.llm.model.stage_decoding("evaluator") if self.evaluator is not None else None,
            "judge_temperature": 0.0,
            "judge_max_retries": 4,
            "judge_max_attempts": 5,
            "prompts_sha256": self.prompt_hashes,
            "runtime": self.runtime_metadata,
            "run_id": self.run_id,
        }
        if self.vlm is not None:
            config["generation_effective_request_profile"] = self.vlm.model.effective_profile()
            config["generation_api_model"] = self.vlm.model.model_name
            config["generation_base_url"] = safe_endpoint_url(self.vlm.model.base_url)
            config["runtime"] = {
                **self.runtime_metadata,
                "inference_model": config["generation_api_model"],
                "inference_endpoint": config["generation_base_url"],
            }
        if self.evaluator is not None:
            config["judge_effective_request_profile"] = self.evaluator.llm.model.effective_profile()
            config["judge_api_model"] = self.evaluator.llm.model.model_name
        if self.experiment_type == "retrieval_infer":
            both_channels = bool(self.embed_model_name_vl and self.embed_model_name_text)
            config.update({
                "generator": None,
                "judge_model": None,
                "judge_request_profile": None,
                "judge_base_url": None,
                "judge_api_key_configured": False,
                "judge_decoding": None,
                "judge_temperature": None,
                "judge_max_retries": None,
                "judge_max_attempts": None,
                "decoding": {},
                "gmm": False,
                "fusion_alpha": 0.5 if both_channels else None,
            })
            if both_channels:
                config["text_retriever"] = self.embed_model_name_text
                config["visual_retriever"] = self.embed_model_name_vl
                config["retrieval"] = {
                    "mode": "two-channel page retrieval",
                    "candidate_unit": "unique_page",
                    "text_retriever": self.embed_model_name_text,
                    "visual_retriever": self.embed_model_name_vl,
                    "initial_candidates_per_channel": 100,
                    "gmm_enabled": False,
                    "fusion": "per-channel min-max normalization and alpha*text+(1-alpha)*visual",
                    "fusion_alpha": 0.5,
                    "top_k": self.top_k,
                    "max_hops": 1,
                }
            else:
                selected = self.embed_model_name_vl or self.embed_model_name_text or default_embedding
                visual = bool(detect_vl_embedding_kind(selected))
                config["text_retriever"] = None if visual else selected
                config["visual_retriever"] = selected if visual else None
                config["retrieval"] = {
                    "mode": "single-channel retrieval",
                    "candidate_unit": "page" if visual else "index_node",
                    "retriever": selected,
                    "retrieval_limit": 100,
                    "gmm_enabled": False,
                    "fusion": None,
                    "max_hops": 1,
                }
            config["agent_workflow"] = {
                "planning_enabled": False,
                "agent_mode": "none",
                "generation_enabled": False,
                "judge_enabled": False,
            }
            config["max_candidate_pages"] = None
            config["trace_top_pages"] = None
            config["top_k"] = self.top_k if both_channels else None
        elif self.experiment_type == "dynamic_hybird_retrieval_infer":
            config.update({
                "generator": None,
                "judge_model": None,
                "judge_request_profile": None,
                "judge_base_url": None,
                "judge_api_key_configured": False,
                "judge_decoding": None,
                "judge_temperature": None,
                "judge_max_retries": None,
                "judge_max_attempts": None,
                "decoding": {},
                "gmm": True,
                "fusion_alpha": 0.5,
                "max_hops": 1,
            })
            config["retrieval"] = {
                "mode": "two-channel page retrieval",
                "candidate_unit": "unique_page",
                "text_retriever": self.embed_model_name_text,
                "visual_retriever": self.embed_model_name_vl,
                "initial_candidates_per_channel": 100,
                "gmm_enabled": True,
                "gmm_input_per_channel": 20,
                "gmm_n_components": 2,
                "gmm_n_init": 1,
                "gmm_random_state": 0,
                "gmm_posterior_threshold": 0.5,
                "gmm_min_retained": 5,
                "gmm_max_retained": 10,
                "fusion": "per-channel min-max normalization and alpha*text+(1-alpha)*visual",
                "fusion_alpha": 0.5,
                "top_k": self.top_k,
                "max_hops": 1,
            }
            config["agent_workflow"] = {
                "planning_enabled": False,
                "agent_mode": "none",
                "generation_enabled": False,
                "judge_enabled": False,
            }
        return config

    def _build_search_engine(self, embedding, topk):
        if self.experiment_type == "archirag":
            if self.variant == "no_retrieval":
                return None
            return HybridSearchEngine(
                self.dataset,
                node_dir_prefix_vl="colqwen_ingestion",
                node_dir_prefix_text="bge_ingestion",
                embed_model_name_vl=self.embed_model_name_vl,
                embed_model_name_text=self.embed_model_name_text,
                topk=topk,
                gmm=self.variant_config["gmm"],
                fusion_alpha=0.5,
                use_visual=self.variant_config["use_visual"],
                use_text=self.variant_config["use_text"],
            )
        if self.embed_model_name_vl is not None and self.embed_model_name_text is not None:
            return HybridSearchEngine(
                self.dataset,
                embed_model_name_vl=self.embed_model_name_vl,
                embed_model_name_text=self.embed_model_name_text,
                topk=topk,
                gmm=self.experiment_type == "dynamic_hybird_retrieval_infer",
            )
        selected = self.embed_model_name_vl or self.embed_model_name_text or embedding
        return SearchEngine(self.dataset, embed_model_name=selected)

    def _select_evaluator(self, embedding, generator):
        if self.experiment_type == "archirag":
            stem = f"archirag_{self.variant}_{_safe_filename_component(generator)}_{self.run_id}"
            self.output_file_name = _bounded_result_name(stem) + ".jsonl"
            return self.no_retrieval if self.variant == "no_retrieval" else self.archirag
        if self.experiment_type == "dynamic_hybird_retrieval_infer":
            self.search_engine.gmm = True
            visual = _safe_filename_component(self.embed_model_name_vl)
            text = _safe_filename_component(self.embed_model_name_text)
            stem = f"dynamic_hybird_retrieval_{visual}_{text}_{self.run_id}"
        else:
            models = [name for name in (self.embed_model_name_vl, self.embed_model_name_text) if name] or [embedding]
            model_label = "_".join(_safe_filename_component(name) for name in models)
            stem = f"base_retrieval_{model_label}_{self.run_id}"
        self.output_file_name = _bounded_result_name(stem) + ".jsonl"
        return self.retrieval_infer

    @staticmethod
    def _validate_examples(examples, dataset_path):
        if not isinstance(examples, list) or not examples:
            raise ValueError(f"No QA examples found in {dataset_path}")
        seen = set()
        for number, row in enumerate(examples):
            if not isinstance(row, dict):
                raise ValueError(f"Example {number} in {dataset_path} is not an object")
            uid = row.get("uid")
            if not isinstance(uid, str) or not uid.strip() or uid in seen:
                reason = "missing or empty" if not isinstance(uid, str) or not uid.strip() else "duplicate"
                raise ValueError(f"Example {number} has a {reason} uid")
            seen.add(uid)
            for name in ("query", "reference_answer"):
                if not isinstance(row.get(name), str) or not row[name].strip():
                    raise ValueError(f"Example {uid} is missing a non-empty {name}")
            metadata = row.get("meta_info")
            if not isinstance(metadata, dict) or not isinstance(metadata.get("file_name"), str) or not metadata["file_name"].strip():
                raise ValueError(f"Example {uid} is missing meta_info.file_name")
            filename = metadata["file_name"].replace("\\", "/")
            if os.path.basename(filename) != filename:
                raise ValueError(f"Example {uid} meta_info.file_name must be a canonical basename")
            references = metadata.get("reference_page")
            if not isinstance(references, list) or len(references) != 1:
                raise ValueError(f"Example {uid} must have exactly one primary meta_info.reference_page value")
            if any(type(page) is not int or page < 1 for page in references):
                raise ValueError(f"Example {uid} meta_info.reference_page values must be positive one-based integers")
            physical_pages = metadata.get("pdf_physical_page")
            if physical_pages is not None and (not isinstance(physical_pages, list) or len(physical_pages) != 1 or type(physical_pages[0]) is not int or physical_pages[0] < 1):
                raise ValueError(f"Example {uid} meta_info.pdf_physical_page must contain one positive one-based integer")

    def retrieval_infer(self, sample):
        result = self.search_engine.search(sample["query"])
        result["source_nodes"] = result["source_nodes"][:100]
        sample.update({"recall_results": sanitize_result_paths(result), "run_id": self.run_id, "run_config": self.run_config})
        return sample

    def _persist_debug_artifacts(self, result, *, judge_only=False):
        uid = result.get("uid")
        if not uid:
            return result
        digest = sha256_text(str(uid))
        readable = re.sub(r"[^A-Za-z0-9._-]+", "_", str(uid)).strip("._-")[:48] or digest[:16]
        fingerprint = _run_config_hash(self.run_config)[:16]
        prefix = _bounded_result_name(f"{readable}_{digest[:10]}_{self.experiment_type}_{self.variant}_{self.run_id}_{fingerprint}")
        artifacts = (
            ("dialogue_logs", "dialogue", True),
            ("judge_dialogue_logs", "judge_dialogue", True),
            ("retrieval_trajectory", "retrieval", False),
            ("evidence_agent_trajectory", "evidence_agents", False),
        )
        for field, suffix, compact in artifacts:
            if judge_only and field != "judge_dialogue_logs":
                continue
            value = result.get(field)
            if not value:
                continue
            destination = os.path.join(self.debug_logs_dir, f"{prefix}_{suffix}.json")
            _write_json_artifact(destination, value)
            result_root = getattr(self, "results_dir", self.debug_logs_dir)
            result[f"{suffix}_log_path"] = os.path.relpath(destination, result_root).replace(os.sep, "/")
            if compact:
                result[field] = _compact_logs(value)
        return result

    def _judge_answer(self, sample):
        self.evaluator.llm.clear_logs()
        started = time.perf_counter()
        sample["eval_result"] = self.evaluator.evaluate(sample["query"], sample["reference_answer"], str(sample["response"]))
        sample["judge_time_seconds"] = time.perf_counter() - started
        sample["judge_dialogue_logs"] = self.evaluator.llm.get_logs()
        sample["judge_generation_usage"] = _usage_totals(sample["judge_dialogue_logs"])
        return sample

    def _retry_judgment(self, previous):
        return self._persist_debug_artifacts(self._judge_answer(dict(previous)), judge_only=True)

    def no_retrieval(self, sample):
        self.vlm.clear_logs()
        prompt = no_retrieval_prompt.format(question=sample["query"])
        started = time.perf_counter()
        response = self.vlm.generate(query=prompt, image=[], stage="reviewer")
        elapsed = time.perf_counter() - started
        sample.update({
            "response": response,
            "response_time_seconds": elapsed,
            "answer_citations": [],
            "recall_results": {"source_nodes": [], "response": None, "metadata": {"mode": "no_retrieval"}},
            "final_candidate_pages": [],
            "run_id": self.run_id,
            "run_config": self.run_config,
            "dialogue_logs": self.vlm.get_logs(),
            "generation_usage": _usage_totals(self.vlm.get_logs()),
        })
        return self._persist_debug_artifacts(self._judge_answer(sample))

    def archirag(self, sample):
        self.vlm.clear_logs()
        workflow = ArchiRAGWorkflow(
            search_engine=self.search_engine,
            vlm=self.vlm,
            img_dir=self.img_dir,
            max_hops=self.max_hops,
            max_candidate_pages=self.max_candidate_pages,
            trace_top_pages=self.trace_top_pages,
            planning_enabled=self.variant_config["planning_enabled"],
            agent_mode=self.variant_config["agent_mode"],
            generic_agent_calls=self.variant_config["generic_agent_calls"],
            target_total_tokens=self.variant_config["target_total_tokens"],
        )
        started = time.perf_counter()
        output = workflow.run(sample["query"])
        elapsed = time.perf_counter() - started
        response = output["answer"]
        trajectory = output["retrieval_trajectory"]
        sample.update({
            "response": response,
            "response_time_seconds": elapsed,
            "answer_citations": output.get("answer_citations", []),
            "recall_results": output["recall_results"],
            "final_candidate_pages": output["final_candidate_pages"],
            "retrieval_trajectory": trajectory,
            "initial_retrieval_pages": trajectory.get("initial_retrieval_pages", []),
            "evidence_agent_trajectory": output.get("evidence_agent_trajectory", []),
            "candidate_images": output["candidate_images"],
            "retrieval_metadata": output["recall_results"].get("metadata", {}),
            "run_id": self.run_id,
            "run_config": self.run_config,
            "dialogue_logs": self.vlm.get_logs(),
            "generation_usage": _usage_totals(self.vlm.get_logs()),
        })
        return self._persist_debug_artifacts(self._judge_answer(sample))

    def eval_dataset(self, *, write_summaries=False):
        destination = Path(self.output_file_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            with FileLock(str(destination) + ".lock", timeout=0):
                output = self._eval_dataset_locked()
                if write_summaries:
                    summary = self.eval_overall()
                    self.eval_overall_type_wise()
                    return summary
                return output
        except FileLockTimeout:
            raise RuntimeError(f"Another evaluation is writing {destination.name}. Wait for it to exit or choose a different run ID.") from None

    def _eval_dataset_locked(self):
        expected_evidence = self.run_config.get("evidence_files")
        if expected_evidence is not None:
            _, errors = _inspect_local_render_sources(Path(self.dataset_dir))
            if errors:
                raise ValueError("Dataset preflight failed: " + "; ".join(errors))
            if self._evidence_files() != expected_evidence:
                raise ValueError("The corpus evidence changed after loading the indexes; start the evaluation again")
        dataset_path = _query_path(Path(self.dataset_dir), self.query_file)
        query_bytes = dataset_path.read_bytes()
        query_hash = hashlib.sha256(query_bytes).hexdigest()
        preflight_hash = getattr(self, "preflight_query_sha256", None)
        if preflight_hash and query_hash != preflight_hash:
            raise ValueError("The query file changed after preflight; start the evaluation again")
        source_map_hash = self.run_config.get("annotation_source_map_sha256")
        if source_map_hash and sha256_file(Path(self.dataset_dir) / "record_source_map.json") != source_map_hash:
            raise ValueError("The source map changed after preflight; start the evaluation again")
        dataset = json.loads(query_bytes.decode("utf-8-sig"))
        if isinstance(dataset, dict):
            dataset = dataset.get("examples")
        elif not isinstance(dataset, list):
            raise ValueError(f"Dataset root must be a JSON object with 'examples' or a JSON list: {dataset_path}")
        self._validate_examples(dataset, dataset_path)
        expected = {row["uid"] for row in dataset}
        self.run_config.update({
            "query_file": self.query_file,
            "query_count": len(dataset),
            "query_file_sha256": query_hash,
        })
        self.run_config["configuration_sha256"] = _run_config_hash(self.run_config)
        output_stem = Path(self.output_file_path).stem
        manifest = os.path.join(self.results_dir, f"{output_stem}_manifest.json")
        completed = set()
        missing_judgments = []
        saved, incomplete_tail = _read_resume_results(self.output_file_path, manifest, self.run_config["configuration_sha256"])
        for result in saved:
            uid = result.get("uid")
            if uid not in expected:
                raise ValueError(f"Existing result has an unexpected uid {uid!r}; use a new run_id")
            if uid in completed:
                raise ValueError(f"Existing result contains duplicate uid {uid!r}; repair it or use a new run_id")
            completed.add(uid)
            if _run_config_hash(result.get("run_config", {})) != self.run_config["configuration_sha256"]:
                raise ValueError("Existing results use a different run configuration; choose a new run_id")
            evaluation = result.get("eval_result")
            if getattr(self, "evaluator", None) is not None and (evaluation is None or isinstance(evaluation, dict) and evaluation.get("score") is None):
                if not isinstance(result.get("response"), str):
                    raise ValueError(f"Existing result for {uid!r} is missing its generated answer; choose a new run_id")
                missing_judgments.append(result)
        if incomplete_tail is not None:
            with open(self.output_file_path, "r+b") as stream:
                stream.truncate(incomplete_tail)
        _write_json_artifact(manifest, self.run_config)
        pending = [row for row in dataset if row["uid"] not in completed]
        if not hasattr(self, "_output_lock"):
            self._output_lock = Lock()

        def append_result(uid, result):
            if result is None:
                raise RuntimeError("Evaluation returned no result for a pending query")
            if result.get("uid") != uid:
                raise RuntimeError("Evaluation returned a different query ID")
            with self._output_lock:
                _append_jsonl(self.output_file_path, [result])

        def evaluate_pending(row):
            model = getattr(self, "vlm", None)
            get_logs = getattr(model, "get_logs", None)
            try:
                return row["uid"], self.eval_func(row), None
            except Exception as error:
                logs = get_logs() if callable(get_logs) else ()
                return row["uid"], None, _query_failure(row["uid"], error, logs)

        failures = []
        def save_completed(outcome):
            uid, result, failure = outcome
            if failure is None:
                append_result(uid, result)
            else:
                failures.append(failure)

        if self.workers_num == 1:
            for row in tqdm(pending):
                save_completed(evaluate_pending(row))
        elif pending:
            with ThreadPoolExecutor(max_workers=self.workers_num) as executor:
                try:
                    futures = [executor.submit(evaluate_pending, row) for row in pending]
                    for future in tqdm(as_completed(futures), total=len(futures), desc="Evaluating queries"):
                        save_completed(future.result())
                except BaseException:
                    executor.shutdown(wait=False, cancel_futures=True)
                    raise
        if pending:
            failure_path = os.path.join(self.results_dir, f"{output_stem}_failures.json")
            _write_json_artifact(failure_path, failures)
            if failures:
                raise RuntimeError(f"{len(failures)} queries failed; completed records are saved. See {failure_path} for failed query IDs and error details, then resume the same run.")
        results = _load_jsonl(self.output_file_path)
        if missing_judgments:
            with ThreadPoolExecutor(max_workers=self.workers_num) as executor:
                try:
                    retried = {row["uid"]: row for row in tqdm(executor.map(self._retry_judgment, missing_judgments), total=len(missing_judgments), desc="Retrying missing judge scores")}
                except BaseException:
                    executor.shutdown(wait=False, cancel_futures=True)
                    raise
            results = [retried.get(row["uid"], row) for row in results]
            destination = Path(self.output_file_path)
            descriptor, staging = tempfile.mkstemp(prefix=".judgments-", suffix=".jsonl", dir=destination.parent)
            os.close(descriptor)
            try:
                _append_jsonl(staging, results)
                os.replace(staging, destination)
            finally:
                Path(staging).unlink(missing_ok=True)
        identifiers = [record.get("uid") for record in results]
        if len(identifiers) != len(set(identifiers)):
            raise RuntimeError("Result file contains duplicate query IDs")
        actual = set(identifiers)
        if actual != expected:
            raise RuntimeError(f"Evaluation is incomplete; missing={sorted(expected-actual)[:10]}, unexpected={sorted(actual-expected)[:10]}")
        self.expected_uids = expected
        return self.output_file_path

    def _summarize(self, function, suffix):
        rows = _load_jsonl(self.output_file_path)
        if hasattr(self, "expected_uids") and {record.get("uid") for record in rows} != self.expected_uids:
            raise RuntimeError("Refusing to summarize an incomplete evaluation file")
        summary = function(rows)
        output = Path(self.output_file_path)
        destination = str(output.with_name(output.stem + suffix))
        _write_json_artifact(destination, summary)
        return destination

    def eval_overall(self):
        return self._summarize(eval_search, "_eval.json")

    def eval_overall_type_wise(self):
        return self._summarize(eval_search_type_wise, "_eval_type_wise.json")


def arg_parse(argv=None):
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="Dataset folder under ./data")
    parser.add_argument("--query_file", default="rag_dataset.json", help="QA JSON list or object containing examples within the dataset folder")
    parser.add_argument("--experiment_type", choices=["archirag", "retrieval_infer", "dynamic_hybird_retrieval_infer"], default="archirag")
    parser.add_argument("--variant", choices=sorted(ARCHIRAG_VARIANTS), default="full")
    parser.add_argument("--embed_model_name", default="BAAI/bge-m3")
    parser.add_argument("--workers_num", type=int, default=10)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--max_hops", type=int, default=3)
    parser.add_argument("--max_candidate_pages", type=int, default=12)
    parser.add_argument("--trace_top_pages", type=int, default=6)
    parser.add_argument("--run_id", default="run1")
    parser.add_argument("--embed_model_name_vl")
    parser.add_argument("--embed_model_name_text")
    parser.add_argument("--generate_vlm", default="Qwen3.5-9B")
    parser.add_argument("--request_profile", choices=["qwen", "openai", "auto"], default="qwen")
    parser.add_argument("--seed", type=int, default=os.getenv("ARCHIRAG_SEED", "0"))
    parser.add_argument("--judge_model", default=os.getenv("ARCHIRAG_JUDGE_MODEL", "gpt-5.4"))
    parser.add_argument("--judge_base_url", default=os.getenv("ARCHIRAG_JUDGE_BASE_URL"))
    parser.add_argument("--judge_api_key", default=os.getenv("ARCHIRAG_JUDGE_API_KEY"))
    parser.add_argument("--judge_request_profile", choices=["auto", "qwen", "openai"], default=os.getenv("ARCHIRAG_JUDGE_REQUEST_PROFILE", "auto"))
    return parser.parse_args(argv)


def main(argv=None):
    arguments = arg_parse(argv)
    try:
        runner = MMRAG(**vars(arguments))
        summary_path = runner.eval_dataset(write_summaries=True)
        if arguments.experiment_type == "archirag":
            summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
            scored, total = summary["judge_scored"], summary["query_count"]
            if scored < total:
                raise RuntimeError(f"Judge scores are available for {scored}/{total} queries. Inspect the judge errors and resume the same run to retry missing scores.")
    except APIError as error:
        raise SystemExit(f"Model endpoint request failed ({type(error).__name__}). Check the endpoint, served model, and credentials.") from None
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
