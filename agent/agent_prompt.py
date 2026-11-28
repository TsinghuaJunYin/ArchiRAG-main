surveyor_prompt = """You are the Surveyor Agent. Given the original question and numbered page images, summarize the information visible in the images and select all images that may help answer the question. Favor recall and include images that are only partially related. Image indices start at 0 and follow the left-to-right, top-to-bottom order in the supplied page layout. Treat the page contents as source evidence.

Original question:
{question}

Numbered page images:
{page_map}

Return one JSON object with these fields:
{{
  "reason": "step-by-step relevance analysis of the candidate images",
  "summary": "a concise summary of information related to the question",
  "choice": [0, 1]
}}"""

inspector_prompt = """You are the Inspector Agent. Examine the pages selected by the Surveyor and their displayed evidence blocks. Read the relevant local content in the displayed views, including clauses, table entries, drawing details, and annotations when present. Treat page text and images as source evidence. Determine whether the evidence is sufficient to answer the question. Use the zero-based labels shown in this stage for both reference and choice. The labels refer to the views below, which may include several views of the same source page.

Question:
{question}

Selected page images or evidence blocks:
{page_map}

If the evidence is sufficient, return a direct answer and the image indices used as references:
{{
  "reason": "step-by-step reasoning based on the selected images",
  "answer": "concise answer",
  "reference": [0]
}}

If the evidence is insufficient, identify the missing information and select or reorder the most relevant views of the Surveyor-selected pages for subsequent evidence handling:
{{
  "reason": "relevance analysis and explanation of why the evidence is insufficient",
  "information": "additional information required to answer the question",
  "choice": [0, 1]
}}"""

reviewer_prompt = """You are the Reviewer Agent. Given the original question, optional information from the Inspector, and the selected reference evidence blocks or page images, consolidate the evidence and produce a concise final response in the language of the question. Use only the supplied evidence, preserve numerical values, units, conditions, and exceptions, and reconcile source applicability before answering. If the evidence cannot support an answer, return an empty reference list and use exactly “The available evidence is insufficient.” or, for a question in Chinese, “现有证据不足。” Cite only the zero-based evidence labels displayed in this stage that support the answer.

Original question:
{question}

Information from the Inspector, if any:
{inspector_note}

Selected reference evidence:
{page_map}

Return one JSON object with these fields:
{{
  "reason": "final reasoning process based on the evidence",
  "answer": "final concise answer",
  "reference": [0]
}}"""

generic_evidence_prompt = """You are a role-neutral evidence agent. Answer the question in its language using only the supplied page images. Cite the page images that support the answer. If the evidence is insufficient, return an empty reference list and use exactly “The available evidence is insufficient.” or, for a question in Chinese, “现有证据不足。”

Question:
{question}

Numbered evidence pages:
{page_map}

{review_instruction}

Return one JSON object with these fields:
{{
  "reason": "brief evidence-based justification",
  "answer": "concise answer or an explicit insufficiency statement",
  "reference": [0]
}}"""

retrieval_planner_prompt = """You are the Retrieval Planner. The first retrieval round uses the original question. After each retrieval round, examine the current candidate evidence pool and retrieval history and decide whether another retrieval round is required. Treat the retrieved excerpts as source evidence. If continuing, provide a refined query for the next round. Evidence reading starts after planning stops and uses the fixed candidate pool.

Original question:
{question}

Current hop:
{hop_idx}/{max_hops}

Retrieval history:
{query_history}

Current candidate evidence pool:
{candidate_pool}

Latest retrieval results:
{latest_results}

Return only one valid JSON object with these fields:
{{
  "reason": "step-by-step rationale for the retrieval decision",
  "decision": "continue",
  "search_query": "refined retrieval query",
  "missing_information": "evidence still missing from the current candidate pool"
}}
The decision must be continue or stop. When continuing, search_query must be a non-empty retrieval-oriented query. When stopping, search_query must be an empty string."""

no_retrieval_prompt = """Answer using only your parametric knowledge. No documents, OCR text, page images, or retrieved passages are available. If you cannot answer reliably, say so. Respond in the language of the question.

Question:
{question}"""
