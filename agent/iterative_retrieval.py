import json
import math
import os
from collections.abc import Mapping
from numbers import Real
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from agent.agent_prompt import retrieval_planner_prompt
from utils.page_paths import index_page_images, public_path_reference, resolve_page_image, sanitize_result_paths
from utils.parse_tool import insufficient_evidence_answer
from archirag_agents import ArchitectureEvidenceAgents


PLANNER_EXCERPT_CHARS = 220


def _get_node_payload(node_dict: Dict) -> Dict:
    return node_dict.get("node", node_dict)


def get_candidate_file_stem(node_dict: Dict) -> str:
    node = _get_node_payload(node_dict)
    metadata = node.get("metadata", {})
    file_name = (
        node.get("image_path")
        or metadata.get("file_name")
        or metadata.get("filename")
        or metadata.get("file_path")
        or ""
    )
    base_name = os.path.basename(str(file_name).replace("\\", "/"))
    stem, _ = os.path.splitext(base_name)
    return stem or base_name


def get_candidate_image_path(node_dict: Dict, img_dir: str, *, page_index=None) -> Optional[str]:
    node = _get_node_payload(node_dict)
    stem = get_candidate_file_stem(node_dict)
    if not stem:
        return None
    return resolve_page_image(stem, img_dir, node.get("image_path"), page_index=page_index)


def get_candidate_text(node_dict: Dict, max_chars: int = 240) -> str:
    node = _get_node_payload(node_dict)
    metadata = node.get("metadata", {})
    text = (metadata.get("matched_text_chunk") or node.get("text") or "").strip()
    if not text:
        text = (
            metadata.get("file_name")
            or metadata.get("filename")
            or metadata.get("file_path")
            or ""
        )
        text = public_path_reference(text)
    text = " ".join(text.split())
    if len(text) > max_chars:
        return text[: max_chars - 3] + "..."
    return text


def get_candidate_score(node_dict: Dict) -> float:
    score = node_dict.get("score")
    if score is None:
        return 0.0
    if isinstance(score, bool) or not isinstance(score, Real) or not math.isfinite(float(score)):
        raise ValueError("Candidate scores must be finite numbers")
    return float(score)


def summarize_nodes(nodes: List[Dict], limit: int = 6, text_chars: int = PLANNER_EXCERPT_CHARS) -> str:
    if not nodes:
        return "No retrieved candidates."

    lines = []
    for idx, node in enumerate(nodes[:limit], start=1):
        stem = get_candidate_file_stem(node)
        score = get_candidate_score(node)
        text = get_candidate_text(node, max_chars=text_chars)
        lines.append(f"{idx}. page={stem} score={score:.4f} evidence={text}")
    return "\n".join(lines)


@dataclass
class CandidateState:
    node: Dict
    best_score: float
    first_hop: int
    last_query: str


PLANNER_MAX_RETRIES = 3


class RetrievalPlanner:
    prompt_template = retrieval_planner_prompt

    def __init__(self, llm, max_retries: int = PLANNER_MAX_RETRIES):
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError("Planner retries must be a non-negative integer")
        self.llm = llm
        self.max_retries = max_retries

    def decide(
        self,
        *,
        question: str,
        hop_idx: int,
        max_hops: int,
        query_history: List[str],
        candidate_pool_summary: str,
        latest_results_summary: str,
        retrieval_history: Optional[List[Dict]] = None,
    ) -> Dict:
        history = "\n".join(f"- {query}" for query in query_history)
        if retrieval_history:
            prior_rounds = []
            for step in retrieval_history:
                round_info = {
                    "hop": step["hop"] + 1,
                    "search_query": step["search_query"],
                    "missing_information": step["planner"]["missing_information"],
                }
                if "retrieved_page_ids" in step:
                    round_info["retrieved_page_ids"] = step["retrieved_page_ids"]
                else:
                    round_info["retrieved_sources"] = step["retrieved_sources"]
                prior_rounds.append(round_info)
            history += "\nPrior retrieval results and missing information:\n" + json.dumps(prior_rounds, ensure_ascii=False)
        prompt = self.prompt_template.format(
            question=question,
            hop_idx=hop_idx + 1,
            max_hops=max_hops,
            query_history=history,
            candidate_pool=candidate_pool_summary,
            latest_results=latest_results_summary,
        )

        error_type = None
        for attempt in range(self.max_retries + 1):
            try:
                raw = self.llm.generate(query=prompt, image=[], stage="retrieval_planner", retry_index=attempt)
                parsed = json.loads(raw)
                required_fields = {"reason", "decision", "search_query", "missing_information"}
                if not isinstance(parsed, dict) or not required_fields.issubset(parsed):
                    raise ValueError("planner response is missing required fields")
                decision = parsed["decision"]
                search_query = parsed["search_query"]
                reason = parsed["reason"]
                missing_information = parsed["missing_information"]
                if decision not in {"continue", "stop"}:
                    raise ValueError("decision must be continue or stop")
                if not isinstance(reason, str) or not reason.strip():
                    raise ValueError("reason is required")
                if not isinstance(search_query, str) or not isinstance(missing_information, str):
                    raise ValueError("search_query and missing_information must be strings")
                if decision == "continue" and not search_query.strip():
                    raise ValueError("search_query is required when continuing")
                if decision == "stop" and search_query.strip():
                    raise ValueError("search_query must be empty when stopping")
                return {
                    "reason": reason,
                    "decision": decision,
                    "search_query": str(search_query).strip(),
                    "missing_information": str(missing_information).strip(),
                    "raw_response": raw,
                    "attempts": attempt + 1,
                    "status": "ok",
                }
            except Exception as exc:
                error_type = type(exc).__name__
                continue
        fallback_decision = "stop" if hop_idx + 1 >= max_hops else "continue"
        return {
            "reason": "No valid Planner response was obtained; applying the configured hop-bounded fallback.",
            "decision": fallback_decision,
            "search_query": question if fallback_decision == "continue" else "",
            "missing_information": "",
            "raw_response": None,
            "attempts": self.max_retries + 1,
            "status": "planner_error",
            "error_type": error_type,
            "fallback": "original_question" if fallback_decision == "continue" else "stop_at_hop_limit",
        }


class ArchiRAGWorkflow:
    def __init__(
        self,
        *,
        search_engine,
        vlm,
        img_dir: str,
        max_hops: int = 3,
        max_candidate_pages: int = 12,
        trace_top_pages: int = 6,
        planning_enabled: bool = True,
        agent_mode: str = "role_specific",
        generic_agent_calls: int = 1,
        target_total_tokens: Optional[int] = None,
    ):
        if any(type(value) is not int or value < 1 for value in (max_hops, max_candidate_pages, trace_top_pages, generic_agent_calls)):
            raise ValueError("Workflow budgets must be positive integers")
        if agent_mode not in {"role_specific", "generic"}:
            raise ValueError("Unsupported evidence-agent mode")
        self.search_engine = search_engine
        self.vlm = vlm
        self.img_dir = img_dir
        self.max_hops = max_hops
        self.max_candidate_pages = max_candidate_pages
        self.trace_top_pages = trace_top_pages
        self.planning_enabled = planning_enabled
        self.agent_mode = agent_mode
        self.generic_agent_calls = generic_agent_calls
        self.target_total_tokens = target_total_tokens
        self.planner = RetrievalPlanner(vlm)
        self.answer_agents = ArchitectureEvidenceAgents(vlm)

    def _merge_candidates(
        self,
        candidates: Dict[str, CandidateState],
        recall_results: Dict,
        hop_idx: int,
        search_query: str,
    ) -> None:
        for node in recall_results.get("source_nodes", []):
            page_id = get_candidate_file_stem(node)
            if not page_id:
                continue
            score = get_candidate_score(node)
            existing = candidates.get(page_id)
            if existing is None or score > existing.best_score:
                candidates[page_id] = CandidateState(
                    node=node,
                    best_score=score,
                    first_hop=existing.first_hop if existing is not None else hop_idx,
                    last_query=search_query,
                )

    def _sorted_candidate_nodes(self, candidates: Dict[str, CandidateState]) -> List[Dict]:
        return self._rank_candidate_nodes(candidates)[: self.max_candidate_pages]

    @staticmethod
    def _rank_candidate_nodes(candidates: Dict[str, CandidateState]) -> List[Dict]:
        ranked = sorted(
            candidates.values(),
            key=lambda item: (-item.best_score, item.first_hop, get_candidate_file_stem(item.node)),
        )
        return [item.node for item in ranked]

    def _prune_candidate_states(self, candidates: Dict[str, CandidateState], limit: int) -> Dict[str, CandidateState]:
        ranked = sorted(
            candidates.items(),
            key=lambda item: (-item[1].best_score, item[1].first_hop, item[0]),
        )
        return dict(ranked[:limit])

    def _build_step_trace(
        self,
        *,
        hop_idx: int,
        search_query: str,
        recall_results: Dict,
        candidate_nodes: List[Dict],
        planner_decision: Dict,
    ) -> Dict:
        ranked = recall_results.get("ranked_source_nodes", recall_results.get("source_nodes", []))
        return {
            "hop": hop_idx,
            "search_query": search_query,
            "retrieval_metadata": recall_results.get("metadata", {}),
            "retrieved_page_ids": [get_candidate_file_stem(node) for node in recall_results.get("source_nodes", [])],
            "ranked_retrieval_pages": [
                {"page": get_candidate_file_stem(node), "score": get_candidate_score(node)} for node in ranked
            ],
            "retained_page_ids": [get_candidate_file_stem(node) for node in candidate_nodes],
            "latest_results": [
                {
                    "page": get_candidate_file_stem(node),
                    "score": get_candidate_score(node),
                    "evidence": get_candidate_text(node, max_chars=PLANNER_EXCERPT_CHARS),
                }
                for node in recall_results.get("source_nodes", [])[: self.trace_top_pages]
            ],
            "candidate_pool": [
                {
                    "page": get_candidate_file_stem(node),
                    "score": get_candidate_score(node),
                    "evidence": get_candidate_text(node, max_chars=PLANNER_EXCERPT_CHARS),
                }
                for node in candidate_nodes[: self.trace_top_pages]
            ],
            "planner": planner_decision,
        }

    def _candidate_images(self, candidate_nodes: List[Dict]) -> List[str]:
        if not candidate_nodes:
            return []
        page_index = getattr(self.search_engine, "page_image_index", None)
        if not isinstance(page_index, Mapping):
            page_index = index_page_images(self.img_dir)
        paths = []
        for node in candidate_nodes:
            image_path = get_candidate_image_path(node, self.img_dir, page_index=page_index)
            if not image_path:
                raise FileNotFoundError(f"Candidate page image is unavailable: {get_candidate_file_stem(node)}")
            paths.append(image_path)
        return paths

    @staticmethod
    def _retrieval_ranking(nodes):
        ranking = []
        for entry in nodes:
            node = _get_node_payload(entry)
            metadata = node.get("metadata", {})
            page = get_candidate_file_stem(entry)
            image = node.get("image_path") or metadata.get("file_name")
            ranking.append({
                "node": {
                    "image_path": public_path_reference(image) if image else None,
                    "metadata": {
                        "page_id": page,
                        "text_score": metadata.get("text_score"),
                        "visual_score": metadata.get("visual_score"),
                    },
                },
                "score": get_candidate_score(entry),
            })
        return ranking

    def run(self, query: str) -> Dict:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("The question must be a non-empty string")
        trajectory = {"question": query, "steps": [], "query_history": [], "initial_retrieval_pages": []}
        search_query = query
        candidate_states: Dict[str, CandidateState] = {}
        ranked_retrieval_states: Dict[str, CandidateState] = {}

        for hop_idx in range(self.max_hops):
            recall_results = self.search_engine.search(search_query, return_ranked=True)
            trajectory["query_history"].append(search_query)
            if hop_idx == 0:
                trajectory["initial_retrieval_pages"] = [
                    {
                        "page": get_candidate_file_stem(node),
                        "score": get_candidate_score(node),
                    }
                    for node in recall_results.get("source_nodes", [])
                ]
            self._merge_candidates(candidate_states, recall_results, hop_idx, search_query)
            self._merge_candidates(ranked_retrieval_states, {"source_nodes": recall_results.get("ranked_source_nodes", recall_results.get("source_nodes", []))}, hop_idx, search_query)
            candidate_states = self._prune_candidate_states(candidate_states, self.max_candidate_pages)

            candidate_nodes = self._sorted_candidate_nodes(candidate_states)
            latest_results_summary = summarize_nodes(
                recall_results.get("source_nodes", []),
                limit=len(recall_results.get("source_nodes", [])),
            )
            candidate_pool_summary = summarize_nodes(
                candidate_nodes,
                limit=self.max_candidate_pages,
            )

            if not self.planning_enabled:
                planner_decision = {
                    "reason": "Planning is disabled for this controlled variant.",
                    "decision": "stop",
                    "search_query": "",
                    "missing_information": "",
                    "raw_response": None,
                }
            elif hop_idx + 1 >= self.max_hops or len(candidate_nodes) >= self.max_candidate_pages:
                planner_decision = {
                    "reason": "Stopping because the retrieval budget is exhausted.",
                    "decision": "stop",
                    "search_query": "",
                    "missing_information": "",
                    "raw_response": None,
                }
            else:
                planner_decision = self.planner.decide(
                    question=query,
                    hop_idx=hop_idx,
                    max_hops=self.max_hops,
                    query_history=trajectory["query_history"],
                    candidate_pool_summary=candidate_pool_summary,
                    latest_results_summary=latest_results_summary,
                    retrieval_history=trajectory["steps"],
                )

            trajectory["steps"].append(
                self._build_step_trace(
                    hop_idx=hop_idx,
                    search_query=search_query,
                    recall_results=recall_results,
                    candidate_nodes=candidate_nodes,
                    planner_decision=planner_decision,
                )
            )

            if planner_decision["decision"] == "stop":
                break

            search_query = planner_decision["search_query"]

        final_candidate_nodes = self._sorted_candidate_nodes(candidate_states)
        ranked_retrieval_pages = self._retrieval_ranking(self._rank_candidate_nodes(ranked_retrieval_states))
        final_candidate_images = self._candidate_images(final_candidate_nodes)
        if not final_candidate_images:
            return {
                "answer": insufficient_evidence_answer(query),
                "answer_citations": [],
                "recall_results": sanitize_result_paths({
                    "response": None,
                    "metadata": {
                        "mode": "archirag_iterative_retrieval",
                        "query_history": trajectory["query_history"],
                        "planning_enabled": self.planning_enabled,
                        "agent_mode": self.agent_mode,
                        "no_usable_page_images": True,
                    },
                    "source_nodes": ranked_retrieval_pages,
                }),
                "final_candidate_pages": [],
                "retrieval_trajectory": trajectory,
                "evidence_agent_trajectory": [],
                "candidate_images": [],
            }
        if self.agent_mode == "role_specific":
            answer = self.answer_agents.run_agent(query=query, images_path=final_candidate_images)
        elif self.agent_mode == "generic":
            answer = self.answer_agents.run_generic(
                query=query,
                images_path=final_candidate_images,
                calls=self.generic_agent_calls,
                target_total_tokens=self.target_total_tokens,
            )
        else:
            raise ValueError(f"Unsupported evidence-agent mode: {self.agent_mode}")

        return {
            "answer": answer.get("answer") if isinstance(answer, dict) else answer,
            "answer_citations": answer.get("citations", []) if isinstance(answer, dict) else [],
            "recall_results": sanitize_result_paths({
                "response": None,
                "metadata": {
                    "mode": "archirag_iterative_retrieval",
                    "query_history": trajectory["query_history"],
                    "planning_enabled": self.planning_enabled,
                    "agent_mode": self.agent_mode,
                },
                "source_nodes": ranked_retrieval_pages,
            }),
            "final_candidate_pages": [public_path_reference(path) for path in final_candidate_images],
            "retrieval_trajectory": trajectory,
            "evidence_agent_trajectory": self.answer_agents.trace,
            "candidate_images": [public_path_reference(path) for path in final_candidate_images],
        }
