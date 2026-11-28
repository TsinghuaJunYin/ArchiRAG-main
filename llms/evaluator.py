import re
import os
import time

from utils.run_metadata import safe_request_error

from .llm import CompletionResponseError, LLM


DEFAULT_SYSTEM_TEMPLATE = """You are an expert evaluator for a question answering system.

You are given:
- a user query
- a reference (gold) answer
- a generated answer from the system under test

Judge the generated answer in terms of correctness, completeness, and relevance relative to the reference answer.

Scoring rubric (integer 1-10):
- 1-2: The generated answer is irrelevant or completely wrong.
- 3-4: The generated answer is on topic but mostly incorrect.
- 5-6: The generated answer is partially correct but misses key information or contains notable errors.
- 7-8: The generated answer is correct and relevant; minor omissions or paraphrasing differences are acceptable.
- 9-10: The generated answer fully matches the reference answer in meaning (wording may differ).

Output format (STRICT):
Line 1: a single integer between 1 and 10 (no other text).
Line 2 onward: a brief justification (one or two sentences).

## User Query
{query}

## Reference Answer
{reference_answer}

## Generated Answer
{generated_answer}."""


def _parse_judge_response(response):
    lines = (response or "").splitlines()
    score_index = next((index for index, line in enumerate(lines) if line.strip()), None)
    if score_index is None:
        return None, ""
    first_line = lines[score_index].strip()
    if re.fullmatch(r"(?:10|[1-9])", first_line) is None:
        return None, ""
    rationale = "\n".join(lines[score_index + 1:]).strip()
    if not rationale:
        return None, ""
    return int(first_line), rationale


class Evaluator:
    def __init__(self, model_name: str = None, *, base_url: str = None, api_key: str = None, max_retries: int = 4, request_profile: str = "auto"):
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")
        self.model_name = model_name or os.getenv("ARCHIRAG_JUDGE_MODEL", "gpt-5.4")
        self.base_url = base_url or os.getenv("ARCHIRAG_JUDGE_BASE_URL")
        self.max_retries = max_retries
        if request_profile not in {"auto", "qwen", "openai"}:
            raise ValueError("request_profile must be auto, qwen, or openai")
        self.request_profile = request_profile
        if not self.base_url:
            raise ValueError("A dedicated judge endpoint is required; set ARCHIRAG_JUDGE_BASE_URL or pass base_url")
        resolved_key = api_key if api_key is not None else os.getenv("ARCHIRAG_JUDGE_API_KEY")
        if not isinstance(resolved_key, str) or not resolved_key:
            raise ValueError("A dedicated judge API key is required; set ARCHIRAG_JUDGE_API_KEY or pass api_key (use EMPTY for an unauthenticated endpoint)")
        self.llm = LLM(
            self.model_name,
            base_url=self.base_url,
            api_key=resolved_key,
            request_profile=self.request_profile,
        )
        self.system_template = DEFAULT_SYSTEM_TEMPLATE

    def llm_eval(self, query, reference_answer, generated_answer):
        prompt = self.system_template.format(
            query=query,
            reference_answer=reference_answer,
            generated_answer=generated_answer,
        )
        last_response = ""
        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self.llm.generate(query=prompt, stage="evaluator")
                last_response = response or ""
                score, _ = _parse_judge_response(last_response)
                if score is not None:
                    return score, int(score >= 8), response, None
                last_error = "unparseable judge response"
            except Exception as error:
                if isinstance(error, CompletionResponseError):
                    last_response = error.raw
                last_error = safe_request_error(error)
            if attempt < self.max_retries:
                time.sleep(2 ** attempt)
        return None, None, last_response, last_error

    def evaluate(self, query, reference_answer, generated_answer):
        score, passing, judge, error = self.llm_eval(query, reference_answer, generated_answer)
        rationale = _parse_judge_response(judge)[1] if score is not None else ""
        result = {
            "score": score,
            "passing": passing,
            "judge": judge,
            "judge_raw": judge,
            "judge_rationale": rationale,
        }
        if error is not None:
            result["judge_error"] = error
        return result
