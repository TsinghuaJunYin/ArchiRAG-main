import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
import tempfile

from scripts.validate_dataset import (
    _count_metadata_errors,
    _examples_from_document,
    _load_source_map,
    validate_dataset,
)


SOURCE_MAP_FILENAME = "record_source_map.json"


def _read_stable(path):
    before = path.stat()
    raw = path.read_bytes()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"Annotation file changed while being read: {path}")
    return raw


def _is_aggregate(document):
    return isinstance(document, dict) and "category_code" not in document and (
        isinstance(document.get("prepared_from"), list) or isinstance(document.get("category_counts"), dict)
    )


def prepare_queries(input_dir, output, *, overwrite=False, pdf_only=False):
    directory = Path(input_dir).expanduser().resolve()
    destination = Path(output).expanduser().resolve()
    if not directory.is_dir():
        raise ValueError(f"Annotation directory does not exist: {directory}")
    if destination.name.casefold() == SOURCE_MAP_FILENAME:
        raise ValueError("The output cannot replace the record source map")
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {destination}; use --overwrite to replace it")
    if destination.exists():
        existing = json.loads(destination.read_text(encoding="utf-8-sig"))
        if (destination.parent == directory and not _is_aggregate(existing)) or (isinstance(existing, dict) and "category_code" in existing):
            raise ValueError("The output cannot overwrite a category annotation file")
    source_map_path = directory / SOURCE_MAP_FILENAME
    if not source_map_path.is_file():
        source_map_path = None
    mapped_records = _load_source_map(source_map_path)
    category_paths = sorted(directory.glob("0[1-8]_*.json")) if source_map_path is not None else []
    paths = category_paths or sorted(directory.glob("*.json"))
    paths = [path for path in paths if path.name.casefold() != SOURCE_MAP_FILENAME and path.resolve() != destination]
    records = []
    sources = []
    for path in paths:
        raw = _read_stable(path)
        document = json.loads(raw.decode("utf-8-sig"))
        if category_paths and (not isinstance(document, dict) or "category_code" not in document):
            continue
        if _is_aggregate(document) or (
            isinstance(document, dict) and document.get("format") == "archirag-evidence-crosswalk-v1"
        ):
            continue
        examples = _examples_from_document(document, path.name)
        count_errors = _count_metadata_errors(document, examples)
        if count_errors:
            raise ValueError(f"{path.name}: " + "; ".join(count_errors))
        selected = examples
        if pdf_only or mapped_records is not None:
            selected = []
            for row in examples:
                meta = row.get("meta_info") if isinstance(row, dict) else None
                filename = meta.get("file_name") if isinstance(meta, dict) else None
                if not isinstance(filename, str) or not filename.strip():
                    raise ValueError(f"{path.name} contains a record without meta_info.file_name")
                if Path(filename).suffix.casefold() != ".pdf":
                    if pdf_only:
                        continue
                    uid = row.get("uid")
                    if isinstance(uid, str) and uid.strip() and uid not in mapped_records:
                        continue
                selected.append(row)
        records.extend(selected)
        sources.append({"file": path.name, "sha256": hashlib.sha256(raw).hexdigest(), "records": len(selected)})
    if not records:
        raise ValueError("No annotation records were found")
    payload = {"format": "archinstruct-qa", "qa_count": len(records), "prepared_from": sources, "examples": records}
    if source_map_path is not None:
        payload["dataset_name"] = "ArchInstruct-QA"
    categories = [row.get("category_code") for row in records if isinstance(row, dict)]
    if len(categories) == len(records) and None not in categories:
        payload["category_counts"] = dict(sorted(Counter(str(category).zfill(2) for category in categories).items()))
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".queries-", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        report = validate_dataset(
            temporary,
            source_map_path=source_map_path,
            allow_source_map_superset=True,
        )
        if not report["passed"]:
            raise ValueError("Annotation validation failed: " + "; ".join(report["errors"][:10]))
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return {"output": str(destination), "records": len(records), "source_files": len(sources), "schema_valid": True}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Combine category annotation files into one validated evaluation query file.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--pdf-only", action="store_true", help="Include annotations whose source files are PDFs.")
    args = parser.parse_args(argv)
    try:
        result = prepare_queries(args.input_dir, args.output, overwrite=args.overwrite, pdf_only=args.pdf_only)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
