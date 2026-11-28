import math
import json
import os
from typing import Any, Dict, List

from PIL import Image
from agent.agent_prompt import generic_evidence_prompt, inspector_prompt, reviewer_prompt, surveyor_prompt
from utils.image_preprosser import concat_images_with_bbox
from utils.parse_tool import extract_json, insufficient_evidence_answer, is_explicit_abstention
from utils.run_metadata import safe_request_error


class EvidenceResponseError(ValueError):
    def __init__(self, stage, attempts, last_error=None):
        self.stage = stage
        self.attempts = attempts
        message = f"{stage} did not return a valid response after {attempts} attempts"
        if last_error is not None:
            message += f" ({safe_request_error(last_error)})"
        super().__init__(message)


class ArchitectureEvidenceAgents:
    def __init__(self, vlm, max_attempts: int = 3):
        if type(max_attempts) is not int or max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")
        self.vlm = vlm
        self.max_attempts = max_attempts
        self.trace = []

    @staticmethod
    def _page_name(path):
        return os.path.basename(str(path))

    @staticmethod
    def _page_map(pages):
        return "\n".join(f"Image {index}: {os.path.basename(path)}" for index, path in enumerate(pages))

    @staticmethod
    def _block_map(blocks):
        return "\n".join(
            f"Evidence {index}: source page={os.path.basename(block['page'])}; "
            f"region type={block['kind']}; extracted content={block['content']}"
            for index, block in enumerate(blocks)
        )

    @staticmethod
    def _describe_views(blocks):
        return [
            {
                "block_index": index,
                "page": os.path.basename(block["page"]),
                "region_type": block["kind"],
                "bounding_box_0_1000_yxyx": block.get("bounding_box_0_1000_yxyx"),
            }
            for index, block in enumerate(blocks)
        ]

    @staticmethod
    def _unique_pages(pages):
        result = []
        identities = {}
        for value in pages:
            page = os.path.normpath(os.fspath(value))
            identity = os.path.normcase(os.path.abspath(page))
            name = os.path.normcase(os.path.basename(page))
            previous = identities.get(name)
            if previous is not None and previous != identity:
                raise ValueError(f"Ambiguous source-page name: {os.path.basename(page)}")
            if previous is None:
                identities[name] = identity
                result.append(page)
        return result

    @staticmethod
    def _montage(pages):
        if not pages:
            raise ValueError("At least one page is required")
        columns = math.ceil(math.sqrt(len(pages)))
        rows = math.ceil(len(pages) / columns)
        return concat_images_with_bbox(
            pages,
            arrangement=(rows, columns),
            scale=1,
            line_width=40,
            max_pixel=8_000_000,
            labels=[str(index) for index in range(len(pages))],
        )

    def _generate_json(self, *, prompt, pages, stage, image_views=None, validate=None, max_tokens_override=None):
        image = self._montage(image_views if image_views is not None else pages)
        last_error = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                token_cap = max_tokens_override() if callable(max_tokens_override) else max_tokens_override
                raw = self.vlm.generate(
                    query=prompt,
                    image=[image],
                    stage=stage,
                    max_tokens_override=token_cap,
                    retry_index=attempt - 1,
                )
                payload = extract_json(raw, strict=True)
                if isinstance(payload, dict):
                    if validate is not None:
                        validate(payload)
                    return payload
                raise ValueError("The response must contain a JSON object")
            except Exception as error:
                last_error = error
                self.trace.append({"stage": stage, "mode": "invalid_response", "attempt": attempt, "error_type": type(error).__name__})
        raise EvidenceResponseError(stage, self.max_attempts, last_error) from last_error

    def _survey(self, question, pages):
        if not pages:
            return [], "No candidate pages remain."
        prompt = surveyor_prompt.format(question=question, page_map=self._page_map(pages))
        def validate(payload):
            reason, summary, choices = payload.get("reason"), payload.get("summary"), payload.get("choice")
            if not isinstance(reason, str) or not reason.strip() or not isinstance(summary, str) or not summary.strip() or not isinstance(choices, list):
                raise ValueError("Surveyor output is missing reason, summary, or choice fields")
            if any(type(index) is not int or index < 0 or index >= len(pages) for index in choices):
                raise ValueError("Surveyor returned an invalid page index")

        payload = self._generate_json(prompt=prompt, pages=pages, stage="surveyor", validate=validate)
        reason, summary, choices = payload["reason"], payload["summary"], payload["choice"]
        selected_indices = list(dict.fromkeys(choices))
        selected_pages = [pages[index] for index in selected_indices]
        self.trace.append({
            "stage": "surveyor",
            "candidate_pages": [self._page_name(page) for page in pages],
            "selected_indices": selected_indices,
            "selected_pages": [self._page_name(page) for page in selected_pages],
            "summary": summary,
            "reason": reason,
        })
        return selected_pages, summary

    @staticmethod
    def _evidence_blocks(pages):
        blocks = []
        for page in pages:
            with Image.open(page) as source_image:
                page_image = source_image.convert("RGB")
            image_dir = os.path.dirname(page)
            if os.path.basename(image_dir).lower() == "img":
                dataset_dir = os.path.dirname(image_dir)
                region_path = os.path.join(dataset_dir, "vlmocr", f"{os.path.splitext(os.path.basename(page))[0]}.json")
            else:
                region_path = os.path.splitext(page)[0] + ".json"
            regions = []
            if os.path.exists(region_path):
                try:
                    with open(region_path, "r", encoding="utf-8") as stream:
                        region_data = json.load(stream)
                    objects = region_data.get("objects") if isinstance(region_data, dict) else None
                    for region in objects if isinstance(objects, list) else []:
                        if not isinstance(region, dict):
                            continue
                        box = region.get("bounding_box")
                        if not isinstance(box, list) or len(box) != 4 or any(isinstance(value, bool) for value in box):
                            continue
                        try:
                            y0, x0, y1, x1 = [float(value) for value in box]
                        except (TypeError, ValueError, OverflowError):
                            continue
                        if not all(math.isfinite(value) for value in (y0, x0, y1, x1)):
                            continue
                        if not (0 <= y0 < y1 <= 1000 and 0 <= x0 < x1 <= 1000):
                            continue
                        left = max(0, min(page_image.width, round(x0 * page_image.width / 1000)))
                        top = max(0, min(page_image.height, round(y0 * page_image.height / 1000)))
                        right = max(0, min(page_image.width, round(x1 * page_image.width / 1000)))
                        bottom = max(0, min(page_image.height, round(y1 * page_image.height / 1000)))
                        if right <= left or bottom <= top:
                            continue
                        regions.append({
                            "image": page_image.crop((left, top, right, bottom)),
                            "page": page,
                            "kind": str(region.get("type", "region")),
                            "content": str(region.get("content", "")),
                            "bounding_box_0_1000_yxyx": [y0, x0, y1, x1],
                        })
                except (OSError, ValueError, TypeError, OverflowError):
                    regions = []
            blocks.append({"image": page_image, "page": page, "kind": "full page", "content": "", "bounding_box_0_1000_yxyx": None})
            blocks.extend(regions)
        return blocks

    def _inspect(self, question, pages):
        blocks = self._evidence_blocks(pages)
        block_map = self._block_map(blocks)
        prompt = inspector_prompt.format(question=question, page_map=block_map)

        def validate(payload):
            if not isinstance(payload.get("reason"), str) or not payload["reason"].strip():
                raise ValueError("Inspector output is missing its evidence assessment")
            if any(key in payload for key in ("answer", "reference")) and any(key in payload for key in ("information", "choice")):
                raise ValueError("Inspector output must select exactly one response mode")
            answer, references = payload.get("answer"), payload.get("reference")
            if isinstance(answer, str) and answer.strip() and isinstance(references, list):
                if any(type(index) is not int or index < 0 or index >= len(blocks) for index in references):
                    raise ValueError("Inspector returned an invalid reference index")
                if not references:
                    raise ValueError("Inspector returned a candidate answer without cited evidence")
                if is_explicit_abstention(answer):
                    raise ValueError("Inspector must report missing information when the evidence is insufficient")
                return
            missing, choices = payload.get("information"), payload.get("choice")
            if isinstance(missing, str) and missing.strip() and isinstance(choices, list):
                if any(type(index) is not int or index < 0 or index >= len(blocks) for index in choices):
                    raise ValueError("Inspector returned an invalid retained-page index")
                return
            raise ValueError("Inspector output must contain answer/reference or information/choice")

        payload = self._generate_json(
            prompt=prompt,
            pages=pages,
            stage="inspector",
            image_views=[block["image"] for block in blocks],
            validate=validate,
        )
        answer, references = payload.get("answer"), payload.get("reference")
        if isinstance(answer, str) and isinstance(references, list):
            cited = list(dict.fromkeys(blocks[index]["page"] for index in references))
            verified_blocks = [blocks[index] for index in dict.fromkeys(references)]
            self.trace.append({
                "stage": "inspector",
                "mode": "sufficient",
                "evidence_blocks": self._describe_views(blocks),
                "selected_block_indices": references,
                "selected_pages": [self._page_name(page) for page in cited],
                "reason": payload["reason"],
            })
            return {
                "sufficient": True,
                "answer": answer,
                "pages": cited,
                "evidence_blocks": verified_blocks,
                "note": payload["reason"],
            }
        missing, choices = payload.get("information"), payload.get("choice")
        if isinstance(missing, str) and isinstance(choices, list):
            retained = list(dict.fromkeys(blocks[index]["page"] for index in choices))
            retained_blocks = [blocks[index] for index in dict.fromkeys(choices)]
            self.trace.append({
                "stage": "inspector",
                "mode": "insufficient",
                "evidence_blocks": self._describe_views(blocks),
                "retained_block_indices": choices,
                "retained_pages": [self._page_name(page) for page in retained],
                "missing_information": missing,
                "reason": payload["reason"],
            })
            return {
                "sufficient": False,
                "answer": None,
                "pages": retained,
                "evidence_blocks": retained_blocks,
                "note": payload["reason"],
                "missing_information": missing,
            }
        raise RuntimeError("Validated Inspector output had no recognized mode")

    def _review(self, question, inspector_note, pages, evidence_blocks=None):
        if not pages:
            self.trace.append({"stage": "reviewer", "mode": "no_evidence", "input_pages": [], "cited_pages": []})
            return insufficient_evidence_answer(question), []
        blocks = list(evidence_blocks or [])
        reference_items = blocks if blocks else pages
        prompt = reviewer_prompt.format(
            question=question,
            inspector_note=inspector_note or "No evidence-gap note was provided.",
            page_map=self._block_map(blocks) if blocks else self._page_map(pages),
        )
        def validate(payload):
            answer, references = payload.get("answer"), payload.get("reference")
            if not isinstance(payload.get("reason"), str) or not payload["reason"].strip() or not isinstance(answer, str) or not answer.strip() or not isinstance(references, list):
                raise ValueError("Reviewer output is missing answer or reference fields")
            if bool(references) == is_explicit_abstention(answer):
                raise ValueError("Reviewer must cite supported answers and use no references when abstaining")
            if any(type(index) is not int or index < 0 or index >= len(reference_items) for index in references):
                raise ValueError("Reviewer returned an invalid reference index")

        payload = self._generate_json(
            prompt=prompt,
            pages=pages,
            stage="reviewer",
            image_views=[block["image"] for block in blocks] if blocks else None,
            validate=validate,
        )
        answer, references = payload["answer"], payload["reference"]
        cited_pages = list(
            dict.fromkeys(
                os.path.basename(reference_items[index]["page"] if blocks else reference_items[index])
                for index in references
            )
        )
        self.trace.append({
            "stage": "reviewer",
            "input_pages": [self._page_name(page) for page in pages],
            "evidence_blocks": self._describe_views(blocks),
            "cited_indices": list(dict.fromkeys(references)),
            "cited_pages": cited_pages,
            "inspector_note": inspector_note,
        })
        return answer, cited_pages

    @staticmethod
    def _logged_total_tokens(logs):
        total = 0
        for entry in logs or []:
            usage = (entry.get("metadata") or {}).get("usage") or {}
            value = usage.get("total_tokens")
            if isinstance(value, int):
                total += value
        return total

    def run_generic(self, query: str, images_path: List[str], *, calls: int = 1, target_total_tokens=None) -> Dict[str, Any]:
        self.trace = []
        pages = self._unique_pages(images_path)
        if type(calls) is not int or calls < 1:
            raise ValueError("calls must be a positive integer")
        if target_total_tokens is not None and (type(target_total_tokens) is not int or target_total_tokens < 1):
            raise ValueError("target_total_tokens must be a positive integer")
        if not pages:
            self.trace.append({"stage": "generic_evidence_agent", "mode": "no_evidence", "input_pages": []})
            return {
                "answer": insufficient_evidence_answer(query),
                "citations": [],
            }
        final_payload = None
        for call_index in range(calls):
            previous = "" if final_payload is None else (
                "Review and improve the previous answer for correctness, completeness, and citation support. "
                "Return the revised answer, not a description of the review.\nPrevious draft: "
                + json.dumps(final_payload, ensure_ascii=False)
            )
            remaining_calls = calls - call_index
            token_cap = None
            if target_total_tokens is not None:
                def token_cap():
                    used = self._logged_total_tokens(self.vlm.get_logs())
                    remaining = max(256, int(target_total_tokens) - used)
                    return max(256, min(32768, remaining // remaining_calls))
            prompt = generic_evidence_prompt.format(
                question=query,
                page_map=self._page_map(pages),
                review_instruction=previous,
            )

            def validate(payload):
                answer, references = payload.get("answer"), payload.get("reference")
                if not isinstance(payload.get("reason"), str) or not payload["reason"].strip() or not isinstance(answer, str) or not answer.strip() or not isinstance(references, list):
                    raise ValueError("Generic evidence agent output is missing answer or reference fields")
                if bool(references) == is_explicit_abstention(answer):
                    raise ValueError("The evidence agent must cite supported answers and use no references when abstaining")
                if any(type(index) is not int or index < 0 or index >= len(pages) for index in references):
                    raise ValueError("Generic evidence agent returned an invalid page index")

            final_payload = self._generate_json(
                prompt=prompt,
                pages=pages,
                stage="reviewer",
                validate=validate,
                max_tokens_override=token_cap,
            )

        citations = list(dict.fromkeys(os.path.basename(pages[index]) for index in final_payload["reference"]))
        self.trace.append({
            "stage": "generic_evidence_agent",
            "calls": calls,
            "input_pages": [self._page_name(page) for page in pages],
            "cited_indices": list(dict.fromkeys(final_payload["reference"])),
            "cited_pages": citations,
            "target_total_tokens": target_total_tokens,
        })
        return {"answer": final_payload["answer"], "citations": citations}

    def run_agent(self, query: str, images_path: List[str]) -> Dict[str, Any]:
        self.trace = []
        candidates = self._unique_pages(images_path)
        selected, _ = self._survey(query, candidates)
        if not selected:
            answer, citations = self._review(query, "", [])
            return {"answer": answer, "citations": citations}

        inspected = self._inspect(query, selected)
        if inspected["sufficient"]:
            note = f"Candidate answer: {inspected['answer']}\nEvidence assessment: {inspected['note']}"
        else:
            note = (
                f"Evidence assessment: {inspected['note']}\n"
                f"Missing information: {inspected['missing_information']}"
            )
        answer, citations = self._review(query, note, inspected["pages"], inspected.get("evidence_blocks"))
        return {"answer": answer, "citations": citations}
