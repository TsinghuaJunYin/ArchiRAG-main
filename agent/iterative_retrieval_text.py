import os
from dataclasses import dataclass
from typing import Dict, List, Optional

from agent.iterative_retrieval import RetrievalPlanner
from utils.page_paths import public_path_reference


def _get_node_payload(node_dict: Dict) -> Dict:
    return node_dict.get("node", node_dict)


def get_chunk_id(node_dict: Dict) -> str:
    node = _get_node_payload(node_dict)
    nid = node.get("id_") or node.get("node_id")
    if nid:
        return str(nid)
    metadata = node.get("metadata") or {}
    file_name = (
        metadata.get("file_name")
        or metadata.get("filename")
        or metadata.get("file_path")
        or ""
    )
    return f"{file_name}::{(node.get('text') or '')[:64]}"


def get_chunk_source(node_dict: Dict) -> str:
    node = _get_node_payload(node_dict)
    metadata = node.get("metadata") or {}
    file_name = (
        metadata.get("file_name")
        or metadata.get("filename")
        or metadata.get("file_path")
        or ""
    )
    base = public_path_reference(file_name)
    stem, _ = os.path.splitext(base)
    return stem or base


def get_chunk_text(node_dict: Dict, max_chars: int = 240) -> str:
    node = _get_node_payload(node_dict)
    text = (node.get("text") or "").strip()
    text = " ".join(text.split())
    if len(text) > max_chars:
        return text[: max_chars - 3] + "..."
    return text


def get_chunk_score(node_dict: Dict) -> float:
    score = node_dict.get("score")
    return float(score) if isinstance(score, (int, float)) else 0.0


def summarize_chunks(nodes: List[Dict], limit: int = 8, text_chars: int = 220) -> str:
    if not nodes:
        return "No retrieved chunks."
    lines = []
    for idx, node in enumerate(nodes[:limit], start=1):
        source = get_chunk_source(node)
        score = get_chunk_score(node)
        text = get_chunk_text(node, max_chars=text_chars)
        lines.append(f"{idx}. source={source} score={score:.4f} evidence={text}")
    return "\n".join(lines)


@dataclass
class CandidateState:
    node: Dict
    best_score: float
    first_hop: int


class TextRetrievalPlanner(RetrievalPlanner):
    prompt_template = """You are the Retrieval Planner for text question answering. The first retrieval round uses the original question. After each round, use the candidate text chunks and the retrieval history to decide whether more evidence is needed. If continuing, refine the search query for the missing evidence. The text reader will answer from the final set of chunks.

Original question:
{question}

Current hop:
{hop_idx}/{max_hops}

Retrieval history:
{query_history}

Current candidate text chunks:
{candidate_pool}

Latest retrieval results:
{latest_results}

Return one JSON object with these fields:
{{
  "reason": "rationale for the decision",
  "decision": "continue or stop",
  "search_query": "refined search query or an empty string when stopping",
  "missing_information": "evidence still needed, or an empty string"
}}"""


TEXT_ANSWER_PROMPT = """根据以下文档回答问题。如果文档中没有相关信息，请如实说明，不要编造答案。

文档：
{context}

问题：{question}

请使用提问所用的语言简洁作答，保留证据中的数值、单位及适用条件。
"""


class TextReader:
    def __init__(self, llm, max_context_chars: int = 12000):
        if type(max_context_chars) is not int or max_context_chars < 1:
            raise ValueError("The text context budget must be a positive integer")
        self.llm = llm
        self.max_context_chars = max_context_chars

    def _format_context(self, candidate_nodes: List[Dict]) -> str:
        pieces, total = [], 0
        for idx, node in enumerate(candidate_nodes, start=1):
            payload = _get_node_payload(node)
            text = (payload.get("text") or "").strip()
            if not text:
                continue
            source = get_chunk_source(node)
            header = f"[文档 {idx} | 来源: {source}]\n"
            separator_length = 2 if pieces else 0
            room = self.max_context_chars - total - separator_length
            if len(header) >= room or (pieces and len(header) + len(text) > room):
                break
            block = (header + text)[:room]
            pieces.append(block)
            total += separator_length + len(block)
        return "\n\n".join(pieces)

    def run(self, question: str, candidate_nodes: List[Dict]) -> Optional[str]:
        context = self._format_context(candidate_nodes)
        if not context:
            return None
        prompt = TEXT_ANSWER_PROMPT.format(context=context, question=question)
        return self.llm.generate(query=prompt, image=[], stage="text_reader")


class FrugalTextRAGWorkflow:
    def __init__(
        self,
        *,
        search_engine,
        llm,
        max_hops: int = 3,
        max_candidate_chunks: int = 12,
        trace_top_chunks: int = 8,
        reader: Optional[TextReader] = None,
    ):
        if any(type(value) is not int or value < 1 for value in (max_hops, max_candidate_chunks, trace_top_chunks)):
            raise ValueError("Hop, candidate-chunk, and trace budgets must be positive integers")
        self.search_engine = search_engine
        self.llm = llm
        self.max_hops = max_hops
        self.max_candidate_chunks = max_candidate_chunks
        self.trace_top_chunks = trace_top_chunks
        self.ranked_chunks_per_hop = max_candidate_chunks if max_hops == 1 else min(10, max(1, max_candidate_chunks - 1))
        self.planner = TextRetrievalPlanner(llm)
        self.reader = reader or TextReader(llm)

    def _merge_candidates(
        self,
        candidates: Dict[str, CandidateState],
        latest_nodes: List[Dict],
        hop_idx: int,
    ) -> None:
        for node in latest_nodes:
            chunk_id = get_chunk_id(node)
            if not chunk_id:
                continue
            score = get_chunk_score(node)
            existing = candidates.get(chunk_id)
            if existing is None or score > existing.best_score:
                candidates[chunk_id] = CandidateState(
                    node=node,
                    best_score=score,
                    first_hop=existing.first_hop if existing is not None else hop_idx,
                )

    def _prune_candidate_states(
        self, candidates: Dict[str, CandidateState]
    ) -> Dict[str, CandidateState]:
        ranked = sorted(
            candidates.items(),
            key=lambda item: (-item[1].best_score, item[1].first_hop, get_chunk_source(item[1].node)),
        )
        return dict(ranked[: self.max_candidate_chunks])

    def _build_step_trace(
        self,
        *,
        hop_idx: int,
        search_query: str,
        latest_nodes: List[Dict],
        candidate_nodes: List[Dict],
        planner_decision: Dict,
    ) -> Dict:
        return {
            "hop": hop_idx,
            "search_query": search_query,
            "retrieved_sources": list(dict.fromkeys(get_chunk_source(node) for node in latest_nodes)),
            "latest_results": [
                {
                    "source": get_chunk_source(node),
                    "score": get_chunk_score(node),
                    "evidence": get_chunk_text(node),
                }
                for node in latest_nodes[: self.trace_top_chunks]
            ],
            "candidate_pool": [
                {
                    "source": get_chunk_source(node),
                    "score": get_chunk_score(node),
                    "evidence": get_chunk_text(node),
                }
                for node in candidate_nodes[: self.trace_top_chunks]
            ],
            "planner": planner_decision,
        }

    def run(self, query: str) -> Dict:
        trajectory = {
            "question": query,
            "steps": [],
            "query_history": [],
            "budgets": {
                "max_hops": self.max_hops,
                "max_candidate_chunks": self.max_candidate_chunks,
                "trace_top_chunks": self.trace_top_chunks,
                "ranked_chunks_per_hop": self.ranked_chunks_per_hop,
            },
        }
        search_query = query
        candidate_states: Dict[str, CandidateState] = {}
        candidate_nodes: List[Dict] = []

        for hop_idx in range(self.max_hops):
            recall_results = self.search_engine.search(search_query)
            latest_nodes = recall_results.get("source_nodes", [])
            if self.max_hops > 1:
                latest_nodes = latest_nodes[: self.ranked_chunks_per_hop]
            trajectory["query_history"].append(search_query)
            self._merge_candidates(candidate_states, latest_nodes, hop_idx)
            candidate_states = self._prune_candidate_states(candidate_states)
            candidate_nodes = [item.node for item in candidate_states.values()]

            latest_results_summary = summarize_chunks(
                latest_nodes,
                limit=self.ranked_chunks_per_hop,
            )
            candidate_pool_summary = summarize_chunks(
                candidate_nodes,
                limit=self.max_candidate_chunks,
            )

            if hop_idx + 1 >= self.max_hops or len(candidate_nodes) >= self.max_candidate_chunks:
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
                    latest_nodes=latest_nodes,
                    candidate_nodes=candidate_nodes,
                    planner_decision=planner_decision,
                )
            )

            if planner_decision["decision"] == "stop":
                break

            search_query = planner_decision["search_query"]

        if candidate_nodes:
            answer = self.reader.run(query, candidate_nodes)
        else:
            answer = None

        return {
            "answer": answer,
            "recall_results": {
                "response": None,
                "metadata": {
                    "mode": "frugal_text_iterative_retrieval",
                    "query_history": trajectory["query_history"],
                },
                "source_nodes": candidate_nodes,
            },
            "retrieval_trajectory": trajectory,
            "candidate_sources": [get_chunk_source(node) for node in candidate_nodes],
        }
