import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from scripts.validate_dataset import _examples_from_document, _load_source_map, _read_json, validate_dataset
from utils.evidence_ids import gold_page_ids
from utils.run_metadata import sha256_file


def _read_pdf_sources(pdf_dir, filenames):
    from pdf2image import pdfinfo_from_path
    from pdf2image.exceptions import PDFPageCountError, PDFSyntaxError, PopplerNotInstalledError

    directory = Path(pdf_dir)
    if not directory.is_dir():
        raise ValueError(f"The PDF directory does not exist: {directory}")
    files = {path.name: path for path in directory.iterdir() if path.is_file()}
    result = {}
    for filename in sorted(filenames):
        if filename not in files:
            result[filename] = {"error": "Source PDF is missing"}
            continue
        path = files[filename]
        try:
            digest = sha256_file(path)
            page_count = int(pdfinfo_from_path(path)["Pages"])
            if page_count < 1 or sha256_file(path) != digest:
                raise ValueError("The source PDF changed during verification or has no pages")
            result[filename] = {"sha256": digest, "physical_pages": page_count}
        except PopplerNotInstalledError:
            raise ValueError("Install Poppler and make pdfinfo available on PATH before verifying source PDFs") from None
        except (OSError, ValueError, KeyError, PDFPageCountError, PDFSyntaxError):
            result[filename] = {"error": "Unable to read a stable source PDF and its physical page count"}
    return result


def _verify_pdf_mapping(record, mapped, source):
    if "error" in source:
        return source["error"]
    if (mapped.get("pdf_file") or mapped.get("file_name")) != record["file_name"]:
        return "Source map must name the exact PDF basename"
    source_id = record.get("source_document_id")
    if source_id and mapped.get("source_document_id") != source_id:
        return "Source map must record the annotation's source document ID"
    expected = mapped.get("pdf_sha256")
    if not isinstance(expected, str) or re.fullmatch(r"[0-9a-fA-F]{64}", expected) is None:
        return "Source map must provide the reference PDF SHA-256"
    if expected.lower() != source["sha256"]:
        return "Source PDF SHA-256 does not match the mapped file"
    if not record["pdf_physical_page"] or mapped.get("pdf_physical_page") is None:
        return "An explicit physical page is required in the annotation and source map"
    declared_count = mapped.get("pdf_physical_pages", mapped.get("pdf_pages"))
    if declared_count is not None and declared_count != source["physical_pages"]:
        return "Source PDF physical page count does not match the source map"
    if record["pdf_physical_page"][0] > source["physical_pages"]:
        return "Annotated physical page is outside the source PDF"
    return None


def audit_evidence_pages(dataset_path, *, source_map_path=None, pdf_dir=None):
    if pdf_dir is not None and source_map_path is None:
        raise ValueError("PDF verification requires --source-map with reference edition checksums")
    dataset_hash = sha256_file(dataset_path)
    source_map_hash = sha256_file(source_map_path) if source_map_path is not None else None
    schema = validate_dataset(dataset_path, source_map_path=source_map_path, allow_source_map_superset=True)
    if not schema["passed"]:
        return {"passed": False, "annotation_sha256": dataset_hash, "schema": schema}
    examples = _examples_from_document(_read_json(dataset_path), dataset_path)
    source_map = _load_source_map(source_map_path)
    if sha256_file(dataset_path) != dataset_hash or (source_map_path is not None and sha256_file(source_map_path) != source_map_hash):
        raise ValueError("The annotations or source map changed during verification. Retry with stable files.")

    groups = defaultdict(list)
    source_ids = defaultdict(set)
    pdf_records = []
    records = []
    for example in examples:
        meta = example["meta_info"]
        filename = meta["file_name"]
        ids = gold_page_ids(example)
        is_pdf = Path(filename).suffix.lower() == ".pdf"
        row = {
            "uid": example["uid"],
            "file_name": filename,
            "source_document_id": meta.get("source_document_id"),
            "reference_page": meta["reference_page"],
            "pdf_physical_page": meta.get("pdf_physical_page") if is_pdf else None,
            "rendered_page_id": ids[0] if ids else None,
            "verification": "annotation_only" if is_pdf else "non_pdf_source",
        }
        records.append(row)
        if is_pdf and row["reference_page"]:
            pdf_records.append(row)
            if row["source_document_id"]:
                source_ids[filename].add(row["source_document_id"])
            groups[(filename, row["reference_page"][0])].append(row)

    ambiguous = []
    for (filename, reference), rows in sorted(groups.items()):
        positions = sorted({row["pdf_physical_page"][0] for row in rows if row["pdf_physical_page"]})
        if len(positions) > 1:
            ambiguous.append({"file_name": filename, "reference_page": reference, "physical_pages": positions,
                              "uids": [row["uid"] for row in rows]})
            for row in rows:
                row["reference_page_ambiguous"] = True

    if pdf_dir is not None and not pdf_records:
        raise ValueError("The selected annotations contain no PDF evidence to verify")
    pdf_sources = _read_pdf_sources(pdf_dir, {row["file_name"] for row in pdf_records}) if pdf_dir is not None else {}
    errors = 0
    for row in pdf_records:
        if pdf_dir is None:
            continue
        mapped = source_map[row["uid"]]
        error = _verify_pdf_mapping(row, mapped, pdf_sources[row["file_name"]])
        if error:
            errors += 1
            row.update(verification="pdf_verification_failed", verification_error=error, expected_sha256=mapped.get("pdf_sha256"))
        else:
            row["verification"] = "pdf_checksum_and_page_verified"
    return {
        "format": "archirag-evidence-crosswalk-v1",
        "annotation_sha256": dataset_hash,
        "source_map_sha256": source_map_hash,
        "verification_scope": "PDF checksums and physical page bounds" if pdf_dir is not None else "annotation metadata",
        "page_content_checked": False,
        "summary": {
            "records": len(records),
            "pdf_evidence_records": len(pdf_records),
            "explicit_pdf_physical_pages": sum(bool(row["pdf_physical_page"]) for row in pdf_records),
            "unique_rendered_page_ids": len({row["rendered_page_id"] for row in records if row["rendered_page_id"]}),
            "ambiguous_pdf_reference_pairs": len(ambiguous),
            "records_in_ambiguous_pairs": sum(len(group["uids"]) for group in ambiguous),
            "pdf_evidence_records_verified": len(pdf_records) - errors if pdf_dir is not None else 0,
            "pdf_evidence_records_failed": errors,
        },
        "source_id_aliases": {file: sorted(ids) for file, ids in sorted(source_ids.items()) if len(ids) > 1},
        "ambiguous_pdf_reference_pages": ambiguous,
        "pdf_sources": pdf_sources,
        "records": records,
        "passed": not errors,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export a UID-level evidence map or check it against reference PDF editions.")
    parser.add_argument("--dataset", required=True, help="QA annotation JSON")
    parser.add_argument("--source-map", help="Independent UID-level source map with PDF basenames and pdf_sha256 fields")
    parser.add_argument("--pdf-dir", help="Directory of reference PDF files to verify against --source-map")
    parser.add_argument("--output", help="New JSON report path, including all UID-level rows")
    args = parser.parse_args(argv)
    try:
        report = audit_evidence_pages(args.dataset, source_map_path=args.source_map, pdf_dir=args.pdf_dir)
        if args.output:
            with Path(args.output).open("x", encoding="utf-8") as stream:
                json.dump(report, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
    except (OSError, ValueError) as error:
        print(json.dumps({"passed": False, "error": str(error)}, ensure_ascii=False, indent=2))
        return 2
    details = {"records", "ambiguous_pdf_reference_pages", "pdf_sources", "source_id_aliases"}
    summary = {key: value for key, value in report.items() if key not in details}
    if not report["passed"] and "records" in report:
        failures = {}
        for row in report["records"]:
            if "verification_error" in row:
                uid = row["uid"]
                failures.setdefault(
                    (row["file_name"], row["verification_error"]),
                    (uid, row["expected_sha256"]),
                )
        summary["verification_errors"] = [
            {"file_name": filename, "expected_sha256": digest, "example_uid": uid, "error": error}
            for (filename, error), (uid, digest) in sorted(failures.items())[:20]
        ]
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
