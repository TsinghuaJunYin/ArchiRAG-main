import argparse
import json
import os
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

if not __package__:
    sys.path.insert(0, os.fspath(Path(__file__).resolve().parents[1]))

from utils.evidence_ids import gold_page_ids


PAPER_CATEGORY_COUNTS = {
    "01": 1643,
    "02": 860,
    "03": 2330,
    "04": 1685,
    "05": 615,
    "06": 830,
    "07": 1586,
    "08": 105,
}

PROFILES = {
    "generic": {"record_count": None, "category_counts": None},
    "paper-full": {"record_count": 9654, "category_counts": PAPER_CATEGORY_COUNTS},
    "bundled": {"record_count": 2967, "category_counts": None},
    "release-3000": {"record_count": 3000, "category_counts": None},
}


PDF_RELEASE_PROFILES = ("bundled", "release-3000")


def _read_json(path):
    with open(path, "r", encoding="utf-8-sig") as stream:
        return json.load(stream)


def _examples_from_document(document, path):
    if isinstance(document, list):
        examples = document
    elif isinstance(document, dict):
        examples = document.get("examples")
    else:
        examples = None
    if isinstance(examples, list) and examples:
        return examples
    if examples == [] and isinstance(document, dict):
        release_count = document.get("release_qa_count")
        category = str(document.get("category_code")).zfill(2)
        if type(release_count) is int and release_count == 0 and category in PAPER_CATEGORY_COUNTS:
            return examples
    raise ValueError(f"{path} must contain annotation records or an explicit category with zero released records")


def _count_metadata_errors(document, examples):
    if not isinstance(document, dict):
        return []
    count = document.get("qa_count")
    errors = []
    if "release_qa_count" not in document:
        if "qa_count" in document and (type(count) is not int or count != len(examples)):
            errors.append("qa_count must equal the number of examples in this file")
    else:
        release_count = document["release_qa_count"]
        if type(release_count) is not int or release_count != len(examples):
            errors.append("release_qa_count must equal the number of examples in this file")
        if type(count) is not int or count < len(examples):
            errors.append("qa_count must be an integer at least as large as the number of examples in this file")

        category = str(document.get("category_code")).zfill(2)
        paper_count = PAPER_CATEGORY_COUNTS.get(category)
        if paper_count is not None:
            if type(count) is int and count != paper_count:
                errors.append(f"qa_count must equal the manuscript count {paper_count} for category {category}")
            if any(isinstance(row, dict) and str(row.get("category_code")).zfill(2) != category for row in examples):
                errors.append(f"examples must belong to the declared category {category}")
    metadata = [row.get("meta_info") for row in examples if isinstance(row, dict)]
    if "source_documents" in document:
        declared_sources = document["source_documents"]
        source_ids = {
            meta["source_document_id"] for meta in metadata
            if isinstance(meta, dict) and isinstance(meta.get("source_document_id"), str)
        }
        if (
            not isinstance(declared_sources, list)
            or any(not isinstance(source, str) or not source.strip() for source in declared_sources)
            or len(declared_sources) != len(source_ids)
            or set(declared_sources) != source_ids
        ):
            errors.append("source_documents must list the distinct source document IDs in examples")
    if "pdf_bibliography" in document:
        links = document["pdf_bibliography"]
        filenames = {
            meta["file_name"] for meta in metadata
            if isinstance(meta, dict) and isinstance(meta.get("file_name"), str)
            and Path(meta["file_name"]).suffix.lower() == ".pdf"
        }
        if not isinstance(links, dict) or set(links) != filenames:
            errors.append("pdf_bibliography must map each annotated source filename to a bibliography entry")
        elif "bibliography" in document:
            bibliography = document["bibliography"]
            if not isinstance(bibliography, list) or any(not isinstance(entry, str) for entry in bibliography):
                errors.append("bibliography must be a list of citation strings")
                return errors
            citations = {match[1] for entry in bibliography if (match := re.fullmatch(r"\[(C\d+)\] \S.*", entry))}
            if len(citations) != len(bibliography):
                errors.append("Each bibliography entry must have a unique citation ID and a title")
            if any(not isinstance(citation, str) or citation not in citations for citation in links.values()):
                errors.append("pdf_bibliography must map each annotated source filename to a bibliography entry")
            elif set(links.values()) != citations:
                errors.append("Each bibliography entry must identify an annotated source")
        elif any(
            not isinstance(entry, str) or not entry.strip() or re.fullmatch(r"\[?C\d+\]?", entry.strip())
            for entry in links.values()
        ):
            errors.append("pdf_bibliography must contain a bibliographic description for each annotated source")
    return errors


def _canonical_file_name(value):
    return os.path.basename(str(value).replace("\\", "/"))


def _normalize_duplicate_text(value):
    normalized = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return "".join(character for character in normalized if character.isalnum())


def _load_source_map(path):
    if not path:
        return None
    document = _read_json(path)
    if isinstance(document, dict):
        document = document.get("records") or document.get("examples")
    if not isinstance(document, list):
        raise ValueError("The source-map file must contain a JSON list")
    records = {}
    for index, row in enumerate(document):
        if not isinstance(row, dict) or not isinstance(row.get("uid"), str) or not row["uid"].strip():
            raise ValueError(f"Source-map row {index} is missing a non-empty uid")
        if row["uid"] in records:
            raise ValueError(f"Duplicate uid {row['uid']} in the source map")
        records[row["uid"]] = row
    return records


def validate_dataset(
    dataset_path,
    *,
    profile="generic",
    source_map_path=None,
    allow_source_map_superset=False,
    split_field=None,
    text_labels=None,
    multimodal_labels=None,
    language_field=None,
    chinese_labels=None,
    english_labels=None,
):
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile {profile!r}; choose from {sorted(PROFILES)}")

    document = _read_json(dataset_path)
    examples = _examples_from_document(document, dataset_path)
    source_map = _load_source_map(source_map_path)
    expected = PROFILES[profile]
    pdf_release = profile in PDF_RELEASE_PROFILES
    benchmark = isinstance(document, dict) and document.get("dataset_name") == "ArchInstruct-QA"
    require_pdf_physical_pages = profile != "generic" or (
        isinstance(document, dict) and (
            document.get("release_profile") in (*PDF_RELEASE_PROFILES, "paper-full")
            or benchmark
            or "release_qa_count" in document
        )
    )
    errors = []
    error_count = 0

    def add_error(message):
        nonlocal error_count
        error_count += 1
        if len(errors) < 100:
            errors.append(message)

    for message in _count_metadata_errors(document, examples):
        add_error(message)

    seen_uids = set()
    seen_pairs = set()
    seen_source_evidence = {}
    categories = Counter()
    source_files = set()
    source_file_lookup = {}
    source_editions = {}
    rendered_page_sources = {}
    pdf_fallback_records = []
    pdf_nonidentity_sources = set()
    split_counts = Counter()
    language_counts = Counter()
    referenced_uids = set()

    if expected["record_count"] is not None and len(examples) != expected["record_count"]:
        add_error(f"expected {expected['record_count']} records for {profile}, found {len(examples)}")

    if pdf_release and source_map is None:
        add_error("Bundled annotation validation requires --source-map to check source and page mappings")

    if profile == "paper-full":
        if not split_field:
            add_error("paper-full validation requires --split-field")
        if not text_labels or not multimodal_labels:
            add_error("paper-full validation requires at least one --text-label and one --multimodal-label")
        if source_map is None:
            add_error("paper-full validation requires --source-map to check source and page mappings")
    if profile == "paper-full":
        text_set = {str(label).strip().casefold() for label in (text_labels or [])}
        multimodal_set = {str(label).strip().casefold() for label in (multimodal_labels or [])}
        if text_set & multimodal_set:
            add_error("text and multimodal labels must be disjoint")
        chinese_set = {str(label).strip().casefold() for label in (chinese_labels or [])}
        english_set = {str(label).strip().casefold() for label in (english_labels or [])}
        if language_field and (not chinese_set or not english_set):
            add_error("language validation requires at least one --chinese-label and one --english-label")
        if chinese_set & english_set:
            add_error("Chinese and English language labels must be disjoint")

    for index, record in enumerate(examples):
        if not isinstance(record, dict):
            add_error(f"record {index} is not a JSON object")
            continue

        uid = record.get("uid")
        if not isinstance(uid, str) or not uid.strip():
            add_error(f"record {index} has no non-empty uid")
            continue
        if uid in seen_uids:
            add_error(f"duplicate uid {uid}")
        seen_uids.add(uid)

        query = record.get("query")
        answer = record.get("reference_answer")
        if not isinstance(query, str) or not query.strip():
            add_error(f"{uid} has no non-empty query")
        if not isinstance(answer, str) or not answer.strip():
            add_error(f"{uid} has no non-empty reference_answer")
        elif isinstance(query, str) and pdf_release:
            pair = (_normalize_duplicate_text(query), _normalize_duplicate_text(answer))
            if pair in seen_pairs:
                add_error(f"duplicate exact question-answer pair at {uid}")
            seen_pairs.add(pair)

        if isinstance(query, str) and isinstance(answer, str) and query.strip() and answer.strip():
            meta_for_duplicate = record.get("meta_info") if isinstance(record.get("meta_info"), dict) else {}
            source_key = str(meta_for_duplicate.get("source_document_id") or meta_for_duplicate.get("file_name") or "").strip().casefold()
            locator = [gold_page_ids(record), meta_for_duplicate.get("evidence_locator") or meta_for_duplicate.get("evidence_region")]
            locator_key = json.dumps(locator, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            duplicate_key = (
                _normalize_duplicate_text(query),
                _normalize_duplicate_text(answer),
                source_key,
                locator_key,
            )
            previous_uid = seen_source_evidence.get(duplicate_key)
            if previous_uid is not None:
                add_error(f"{uid} duplicates question/answer/source/evidence record {previous_uid} after normalization")
            else:
                seen_source_evidence[duplicate_key] = uid

        category = record.get("category_code")
        if category is not None:
            category = str(category).zfill(2)
            categories[category] += 1
        elif profile != "generic":
            add_error(f"{uid} has no category_code")

        meta = record.get("meta_info")
        if not isinstance(meta, dict):
            add_error(f"{uid} has no meta_info object")
            continue
        file_name = meta.get("file_name")
        if not isinstance(file_name, str) or not file_name.strip():
            add_error(f"{uid} has no meta_info.file_name")
            continue
        canonical_name = _canonical_file_name(file_name)
        if canonical_name != file_name or canonical_name in {".", ".."}:
            add_error(f"{uid} meta_info.file_name must be a canonical basename")
            continue
        previous_file = source_file_lookup.setdefault(canonical_name.casefold(), canonical_name)
        if previous_file != canonical_name and canonical_name not in source_files:
            add_error(f"{uid} source filename {canonical_name!r} conflicts with {previous_file!r} on case-insensitive filesystems")
        source_files.add(canonical_name)
        source_document = meta.get("source_document_id")
        if profile != "generic" and (not isinstance(source_document, str) or not source_document.strip()):
            add_error(f"{uid} has no meta_info.source_document_id")

        pages = meta.get("reference_page")
        if not isinstance(pages, list) or len(pages) != 1:
            add_error(f"{uid} must have exactly one primary reference page")
            continue
        if any(type(page) is not int or page < 1 for page in pages):
            add_error(f"{uid} has a non-positive or non-integer reference page")
            continue

        is_pdf = Path(canonical_name).suffix.lower() == ".pdf"
        if pdf_release and not is_pdf:
            add_error(f"{uid} must reference a mapped PDF source")
        pdf_physical_page = meta.get("pdf_physical_page")
        if pdf_physical_page is not None:
            if not isinstance(pdf_physical_page, list) or len(pdf_physical_page) != len(pages):
                add_error(f"{uid} meta_info.pdf_physical_page must be a list matching reference_page")
                continue
            if any(type(page) is not int or page < 1 for page in pdf_physical_page):
                add_error(f"{uid} has a non-positive or non-integer PDF physical page")
                continue
            if is_pdf and pdf_physical_page != pages:
                pdf_nonidentity_sources.add(canonical_name)
        else:
            if is_pdf and pages:
                pdf_fallback_records.append((uid, canonical_name))
            pdf_physical_page = pages
        for identifier in gold_page_ids(record):
            previous_source = rendered_page_sources.setdefault(identifier.casefold(), canonical_name)
            if previous_source != canonical_name:
                add_error(f"{uid} rendered page ID {identifier!r} is shared by {previous_source!r} and {canonical_name!r}")

        if profile == "paper-full":
            value = record.get(split_field, meta.get(split_field)) if split_field else None
            normalized = str(value or "").strip().casefold()
            text_set = {str(label).strip().casefold() for label in (text_labels or [])}
            multimodal_set = {str(label).strip().casefold() for label in (multimodal_labels or [])}
            if not normalized:
                add_error(f"{uid} is missing split label {split_field!r}")
            elif normalized in text_set:
                split_counts["text"] += 1
            elif normalized in multimodal_set:
                split_counts["multimodal"] += 1
            else:
                add_error(f"{uid} has unrecognized {split_field} value {value!r}")
            if language_field:
                language = record.get(language_field, meta.get(language_field))
                normalized_language = str(language or "").strip().casefold()
                chinese_set = {str(label).strip().casefold() for label in (chinese_labels or [])}
                english_set = {str(label).strip().casefold() for label in (english_labels or [])}
                if normalized_language in chinese_set:
                    language_counts["Chinese"] += 1
                elif normalized_language in english_set:
                    language_counts["English"] += 1
                else:
                    add_error(f"{uid} has missing or unrecognized language value {language!r}")

        if source_map is not None:
            row = source_map.get(uid)
            if row is None:
                add_error(f"{uid} is absent from the source map")
                continue
            referenced_uids.add(uid)
            mapped_file = row.get("pdf_file") or row.get("file_name")
            if mapped_file is not None:
                if not isinstance(mapped_file, str) or not mapped_file.strip():
                    add_error(f"{uid} source-map filename must be a non-empty string")
                elif _canonical_file_name(mapped_file) != canonical_name:
                    add_error(f"{uid} source-map filename does not match meta_info.file_name")
            mapped_document = row.get("source_document_id")
            if mapped_document is not None:
                if not isinstance(mapped_document, str) or not mapped_document.strip():
                    add_error(f"{uid} source-map document ID must be a non-empty string")
                elif source_document and mapped_document.strip() != str(source_document).strip():
                    add_error(f"{uid} source-map document ID does not match meta_info.source_document_id")
            if not mapped_file and not mapped_document:
                add_error(f"{uid} source-map row has no source identifier")
            mapped_page = row.get("reference_page", row.get("source_page"))
            if isinstance(mapped_page, list):
                mapped_pages = mapped_page
            elif mapped_page is None:
                mapped_pages = []
            else:
                mapped_pages = [mapped_page]
            if not mapped_pages and pages:
                add_error(f"{uid} source-map row has no primary evidence page")
            elif any(type(page) is not int or page < 1 for page in mapped_pages):
                add_error(f"{uid} source-map reference pages must be positive integers")
            elif pages != mapped_pages:
                add_error(f"{uid} source-map page does not match meta_info.reference_page")
            mapped_physical_page = row.get("pdf_physical_page")
            if meta.get("pdf_physical_page") is not None and mapped_physical_page is None:
                add_error(f"{uid} source-map row is missing pdf_physical_page from meta_info")
            if mapped_physical_page is not None:
                if not isinstance(mapped_physical_page, list):
                    mapped_physical_page = [mapped_physical_page]
                if is_pdf and meta.get("pdf_physical_page") is None:
                    add_error(f"{uid} requires explicit meta_info.pdf_physical_page to match the source map")
                elif any(type(page) is not int or page < 1 for page in mapped_physical_page):
                    add_error(f"{uid} source-map PDF physical pages must be positive integers")
                elif mapped_physical_page != pdf_physical_page:
                    add_error(f"{uid} source-map PDF physical page does not match meta_info.pdf_physical_page")
            if row.get("category_code") is not None and str(row["category_code"]).zfill(2) != category:
                add_error(f"{uid} source-map category does not match category_code")
            physical_pages = row.get("pdf_physical_pages", row.get("pdf_pages"))
            if physical_pages is not None and (type(physical_pages) is not int or physical_pages < 1):
                add_error(f"{uid} source-map physical page count is invalid")
            elif physical_pages is not None and any(page > physical_pages for page in pdf_physical_page):
                add_error(f"{uid} PDF physical page exceeds mapped PDF physical page count {physical_pages}")
            if row.get("physical_page_count_ok") is False:
                add_error(f"{uid} source map marks the physical page count as invalid")
            if is_pdf and pdf_release:
                checksum = row.get("pdf_sha256")
                if not isinstance(checksum, str) or re.fullmatch(r"[0-9a-fA-F]{64}", checksum) is None:
                    add_error(f"{uid} source map must provide the PDF SHA-256")
                elif type(physical_pages) is not int or physical_pages < 1 or mapped_file != canonical_name or mapped_document != source_document:
                    add_error(f"{uid} source map must identify the exact PDF and its physical page count")
                else:
                    edition = (checksum.lower(), physical_pages, source_document)
                    if source_editions.setdefault(canonical_name, edition) != edition:
                        add_error(f"{uid} uses inconsistent edition metadata for {canonical_name}")

    for uid, canonical_name in pdf_fallback_records:
        if require_pdf_physical_pages or canonical_name in pdf_nonidentity_sources:
            add_error(f"{uid} requires explicit meta_info.pdf_physical_page for {canonical_name!r}")

    actual_category_counts = dict(sorted(categories.items()))
    if isinstance(document, dict) and "category_counts" in document:
        declared_counts = document["category_counts"]
        if not isinstance(declared_counts, dict) or any(type(count) is not int for count in declared_counts.values()) or declared_counts != actual_category_counts:
            add_error("category_counts must match the category counts in examples")
    if expected["category_counts"] is not None and actual_category_counts != expected["category_counts"]:
        add_error(f"category counts do not match {profile}: found {actual_category_counts}")
    if profile == "paper-full":
        expected_split = {"multimodal": 7906, "text": 1748}
        if dict(split_counts) != expected_split:
            add_error(f"task-split counts do not match the manuscript: found {dict(split_counts)}")
        if language_field and dict(language_counts) != {"Chinese": 8814, "English": 840}:
            add_error(f"language counts do not match the manuscript: found {dict(language_counts)}")
    if source_map is not None and not allow_source_map_superset:
        extra_uids = set(source_map) - seen_uids
        if extra_uids:
            add_error(f"source map contains {len(extra_uids)} uid(s) absent from the dataset")

    report = {
        "profile": profile,
        "dataset_path": str(dataset_path),
        "record_count": len(examples),
        "category_counts": actual_category_counts,
        "unique_source_files": len(source_files),
        "split_counts": dict(split_counts),
        "language_counts": dict(language_counts),
        "source_map_count": len(source_map) if source_map is not None else None,
        "source_map_rows_matched": len(referenced_uids),
        "source_mapping_checked": source_map is not None,
        "source_mapping_scope": "annotation and source-map metadata consistency" if source_map is not None else None,
        "passed": error_count == 0,
        "error_count": error_count,
        "errors_truncated": error_count > len(errors),
        "errors": errors,
    }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate QA annotations, category counts, and source-page mappings.")
    parser.add_argument("--dataset", required=True, help="JSON list or object with an examples list")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="generic", metavar="{generic,bundled,paper-full}")
    parser.add_argument("--source-map", help="JSON list for checking source and page metadata by uid")
    parser.add_argument("--split-field", help="Record or meta_info field that distinguishes text-based from multimodal tasks")
    parser.add_argument("--text-label", action="append", dest="text_labels", help="Text split value; repeat for aliases")
    parser.add_argument("--multimodal-label", action="append", dest="multimodal_labels", help="Multimodal split value; repeat for aliases")
    parser.add_argument("--language-field", help="Optional record or meta_info field that labels Chinese and English samples")
    parser.add_argument("--chinese-label", action="append", dest="chinese_labels", help="Chinese language value; repeat for aliases")
    parser.add_argument("--english-label", action="append", dest="english_labels", help="English language value; repeat for aliases")
    args = parser.parse_args(argv)
    try:
        report = validate_dataset(
            args.dataset,
            profile=args.profile,
            source_map_path=args.source_map,
            split_field=args.split_field,
            text_labels=args.text_labels,
            multimodal_labels=args.multimodal_labels,
            language_field=args.language_field,
            chinese_labels=args.chinese_labels,
            english_labels=args.english_labels,
        )
    except (OSError, json.JSONDecodeError, ValueError) as error:
        print(json.dumps({"passed": False, "error": str(error)}, indent=2, ensure_ascii=False))
        return 2
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
