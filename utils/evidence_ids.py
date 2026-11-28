import os
from hashlib import sha256


def text_query_uid(question):
    return "text-" + sha256(question.strip().encode("utf-8")).hexdigest()


def page_id(value):
    name = str(value or "").replace("\\", "/").rsplit("/", 1)[-1]
    stem, suffix = os.path.splitext(name)
    return stem if suffix.lower() in {".jpg", ".jpeg", ".png", ".pdf", ".docx", ".txt", ".node", ".json"} else name


def gold_page_ids(record):
    meta = record.get("meta_info") if isinstance(record, dict) else None
    if not isinstance(meta, dict):
        return []
    source = meta.get("file_name")
    reference_pages = meta.get("reference_page")
    if not isinstance(source, str) or not source.strip() or not isinstance(reference_pages, list) or not reference_pages:
        return []
    if any(type(page) is not int or page < 1 for page in reference_pages):
        return []
    physical_pages = meta.get("pdf_physical_page")
    if physical_pages is None:
        physical_pages = reference_pages
    if not isinstance(physical_pages, list) or len(physical_pages) != len(reference_pages) or any(type(page) is not int or page < 1 for page in physical_pages):
        return []
    name = source.replace("\\", "/").rsplit("/", 1)[-1]
    stem, suffix = os.path.splitext(name)
    if not stem or stem in {".", ".."}:
        return []
    if suffix.lower() in {".jpg", ".jpeg", ".png"}:
        return [stem]
    return [f"{stem}_{page}" for page in physical_pages]


def ranked_page_ids(record):
    retrieval = record.get("recall_results")
    nodes = retrieval.get("source_nodes") if isinstance(retrieval, dict) else retrieval
    if not isinstance(nodes, list):
        raise ValueError("Recall@K requires a recorded retrieval ranking")
    output = []
    seen = set()
    for item in nodes:
        if not isinstance(item, dict) or not isinstance(node := item.get("node", item), dict):
            raise ValueError("Each ranked retrieval entry must identify a page")
        meta = node.get("metadata") or {}
        if not isinstance(meta, dict):
            raise ValueError("Ranked retrieval page metadata must be an object")
        value = meta.get("page_id") or node.get("image_path") or meta.get("file_name") or meta.get("filename") or meta.get("file_path")
        if not isinstance(value, str) or not (identifier := page_id(value.strip())):
            raise ValueError("Each ranked retrieval entry must identify a page")
        if identifier not in seen:
            output.append(identifier)
            seen.add(identifier)
    return output


def evidence_page_set(values, *, label, allow_single=False):
    if allow_single and isinstance(values, str):
        values = [values]
    if not isinstance(values, (list, tuple, set)):
        raise ValueError(f"{label} requires recorded page identifiers")
    result = set()
    for value in values:
        if not isinstance(value, str) or not (identifier := page_id(value.strip())):
            raise ValueError(f"{label} requires non-empty page identifiers")
        result.add(identifier)
    return result
