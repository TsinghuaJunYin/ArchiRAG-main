import argparse
import json
import re
import sys
from functools import cache
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.pdf2images import valid_render_manifest
from scripts.validate_dataset import _load_source_map, validate_dataset
from utils.evidence_ids import gold_page_ids
from utils.run_metadata import sha256_file


VARIANTS = ("full", "no_visual", "no_gmm", "no_multi_hop", "no_agent_roles", "no_retrieval")


def _validate_variant(variant):
    if variant not in VARIANTS:
        raise ValueError(f"Unsupported ArchiRAG variant {variant!r}")


def _dataset_path(root_path, dataset):
    relative = Path(dataset)
    windows = PureWindowsPath(dataset)
    if relative.anchor or windows.anchor or len(relative.parts) != 1 or len(windows.parts) != 1 or dataset in {".", ".."}:
        raise ValueError("--dataset must be a single directory name under --root_path")
    return Path(root_path) / relative


def _query_path(dataset_path, query_file):
    relative = Path(query_file)
    windows_relative = PureWindowsPath(query_file)
    if (
        not relative.parts or relative.anchor or windows_relative.anchor
        or ".." in relative.parts or ".." in windows_relative.parts
    ):
        raise ValueError("--query_file must stay inside the selected dataset directory")
    path = dataset_path / relative
    if not path.resolve().is_relative_to(dataset_path.resolve()):
        raise ValueError("--query_file must stay inside the selected dataset directory")
    return path


def _records_from_json(path):
    with path.open("r", encoding="utf-8-sig") as stream:
        document = json.load(stream)
    records = document.get("examples") if isinstance(document, dict) else document
    if not isinstance(records, list) or not records:
        raise ValueError("The query file must contain a non-empty list or an object with a non-empty 'examples' list")
    return document, records


def _expected_page_stems(record):
    return gold_page_ids(record) or None


def _available_stems(directory, suffixes):
    if not directory.is_dir():
        return set()
    return {
        path.stem
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in suffixes
    }


def _read_render_manifests(image_dir):
    manifests = {}
    errors = []
    for path in sorted(image_dir.glob("*.render.json")):
        try:
            state = json.loads(path.read_bytes())
            if not valid_render_manifest(state):
                raise ValueError
        except (OSError, ValueError):
            errors.append(f"Invalid render manifest: {path.name}; restore it with its page files or rerender the PDF")
            continue
        manifests[path.name.removesuffix(".render.json")] = state
    return manifests, errors


def _unchanged_evidence(stem, kind, path, rendered_evidence, file_sha256):
    signature = rendered_evidence.get(stem, {}).get(kind)
    if not isinstance(signature, dict) or not signature.get("sha256"):
        return False
    try:
        return signature["sha256"].lower() == file_sha256(path)
    except OSError:
        return True


def _inspect_ocr_alignment(images, page_text, rendered_evidence, file_sha256):
    errors = []
    checked = 0
    for stem in sorted(images.keys() & page_text.keys()):
        image, aligned_text = images[stem], page_text[stem]
        manifest_path = aligned_text.with_name(aligned_text.name + ".json")
        if not manifest_path.is_file():
            if _unchanged_evidence(stem, "text", aligned_text, rendered_evidence, file_sha256):
                errors.append(stem)
            continue
        checked += 1
        try:
            with manifest_path.open(encoding="utf-8") as stream:
                manifest = json.load(stream)
            if (
                isinstance(manifest, dict)
                and manifest.get("input_sha256") == file_sha256(image)
                and manifest.get("output_sha256") == file_sha256(aligned_text)
            ):
                continue
        except (OSError, ValueError):
            pass
        errors.append(stem)
    return checked, errors


def _inspect_index_inputs(index_files, source_files, file_sha256):
    stale = []
    for stem in sorted(index_files.keys() & source_files.keys()):
        node = index_files[stem]
        manifest = node.with_name(node.name + ".manifest.json")
        if not manifest.is_file():
            continue
        try:
            record = json.loads(manifest.read_bytes())
            if isinstance(record, dict) and record.get("input_sha256") == file_sha256(source_files[stem]):
                continue
        except (OSError, ValueError):
            pass
        stale.append(stem)
    return stale


def _inspect_local_render_sources(dataset_path, manifests=None):
    images = dataset_path / "img"
    pending = sorted(path.name.removesuffix(".render.json.pending") for path in images.glob("*.render.json.pending"))
    if pending:
        return 0, ["A PDF render was interrupted or is still running. Finish rendering: " + ", ".join(pending[:10])]
    errors = []
    if manifests is None:
        manifests, errors = _read_render_manifests(images)
    pdf_dir = dataset_path / "pdf"
    if not pdf_dir.is_dir():
        return 0, errors
    by_stem = {name.casefold(): entry for name, entry in manifests.items()}
    checked = 0
    for pdf in sorted(pdf_dir.iterdir()):
        if pdf.suffix.lower() != ".pdf" or not pdf.is_file():
            continue
        entry = by_stem.get(pdf.stem.casefold())
        if entry is None:
            continue
        try:
            matches = entry["input_sha256"].lower() == sha256_file(pdf)
        except OSError:
            errors.append(f"Cannot verify the rendered PDF source: {pdf.name}; rerun scripts.pdf2images")
            continue
        checked += 1
        if not matches:
            errors.append(f"The current PDF differs from the rendered pages: {pdf.name}; verify the edition and render it again")
    return checked, errors


def _inspect_pdf_editions(dataset_path, source_map, query_uids=()):
    image_dir = dataset_path / "img"
    rendered_by_source = {}
    if image_dir.is_dir():
        for path in image_dir.iterdir():
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                source, separator, _ = path.stem.rpartition("_")
                if separator:
                    rendered_by_source.setdefault(source.casefold(), set()).add(path.name)
    pages_by_pdf = {}
    editions = {}
    for uid, row in source_map.items():
        filename = row.get("pdf_file") or row.get("file_name")
        if not isinstance(filename, str) or Path(filename).suffix.lower() != ".pdf":
            continue
        selected = uid in query_uids
        if not selected and Path(filename).stem.casefold() not in rendered_by_source:
            continue
        checksum = row.get("pdf_sha256")
        page_count, pages = row.get("pdf_physical_pages"), row.get("pdf_physical_page")
        if (
            Path(filename).name != filename or PureWindowsPath(filename).name != filename
            or not isinstance(checksum, str) or re.fullmatch(r"[0-9a-fA-F]{64}", checksum) is None
            or type(page_count) is not int or not isinstance(pages, list) or not pages
            or any(type(page) is not int or not 1 <= page <= page_count for page in pages)
        ):
            raise ValueError("Each benchmark source-map row must identify the PDF, its edition checksum and its physical pages")
        edition = (checksum.lower(), page_count)
        if editions.setdefault(filename, edition) != edition:
            raise ValueError(f"Source map contains conflicting PDF editions for {filename}")
        gold_pages = pages_by_pdf.setdefault(filename, set())
        if selected:
            gold_pages.update(pages)
    checked = 0
    gold_checked = 0
    errors = []
    for filename, pages in sorted(pages_by_pdf.items()):
        stem = Path(filename).stem
        checksum, page_count = editions[filename]
        expected_images = [f"{stem}_{page}.jpg" for page in range(1, page_count + 1)]
        unexpected = sorted(rendered_by_source.get(stem.casefold(), set()).difference(expected_images))
        if unexpected:
            errors.append(f"Unexpected rendered pages for {filename}: {', '.join(unexpected[:10])}. Use only the pages from the mapped PDF.")
        try:
            with (image_dir / f"{stem}.render.json").open(encoding="utf-8") as stream:
                manifest = json.load(stream)
            if not isinstance(manifest, dict):
                raise ValueError
        except (OSError, ValueError):
            errors.append(f"Missing or invalid render manifest for {filename}; render the mapped PDF with scripts.pdf2images")
            continue
        if manifest.get("input_sha256") != checksum or manifest.get("page_count") != page_count:
            errors.append(f"Rendered source does not match the mapped PDF edition: {filename}; verify the PDF and render it again")
            continue
        hashes = manifest.get("output_sha256")
        if not isinstance(hashes, list) or len(hashes) != page_count:
            errors.append(f"Invalid rendered page checksums for {filename}; rerun scripts.pdf2images")
            continue
        for page, name in enumerate(expected_images, start=1):
            image = image_dir / name
            try:
                if sha256_file(image) == hashes[page - 1]:
                    checked += 1
                    gold_checked += page in pages
                    continue
            except OSError:
                pass
            errors.append(f"Rendered page differs from its manifest: {image.name}; rerun scripts.pdf2images")
    return checked, gold_checked, errors


def inspect_assets(root_path, dataset, variant="full", *, verify_mapped_pdfs=False):
    _validate_variant(variant)
    dataset_path = _dataset_path(root_path, dataset)
    errors = []
    checks = {}
    if not dataset_path.is_dir():
        return {"passed": False, "checks": checks, "errors": [f"Dataset directory does not exist: {dataset_path}"]}
    if variant == "no_retrieval":
        return {"passed": True, "checks": checks, "errors": errors}
    directories = {"images": ("img", {".jpg", ".jpeg", ".png"}), "page_text": ("ppocr", {".txt"}), "text_index": ("bge_ingestion", {".node"})}
    if variant != "no_visual":
        directories["visual_index"] = ("colqwen_ingestion", {".node"})
    stems = {}
    files_by_kind = {}
    for key, (folder, suffixes) in directories.items():
        directory = dataset_path / folder
        files = sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in suffixes) if directory.is_dir() else []
        identifiers = [path.stem for path in files]
        files_by_kind[key] = dict(zip(identifiers, files))
        stems[key] = set(identifiers)
        checks[key] = len(files)
        if not files:
            errors.append(f"No files found for {key.replace('_', ' ')} in {directory}")
        if len(identifiers) != len({identifier.casefold() for identifier in identifiers}):
            errors.append(f"Ambiguous page basenames in {directory}")
    indexed = stems["text_index"] | stems.get("visual_index", set())
    for kind in ("images", "page_text"):
        absent = sorted(indexed - stems[kind])
        if absent:
            errors.append(f"Missing {kind} for {len(absent)} indexed page(s): {', '.join(absent[:10])}")
    for kind in ("text_index", "visual_index"):
        if kind not in stems:
            continue
        absent = sorted(stems["images"] - stems[kind])
        if absent:
            errors.append(f"Missing {kind} for {len(absent)} source page(s): {', '.join(absent[:10])}")
    orphaned_text = sorted(stems["page_text"] - stems["images"])
    if orphaned_text:
        errors.append(f"Page text has no matching image for {len(orphaned_text)} page(s): {', '.join(orphaned_text[:10])}")
    file_sha256 = cache(sha256_file)
    manifests, render_errors = _read_render_manifests(dataset_path / "img")
    errors.extend(render_errors)
    rendered_evidence = {
        f"{source}_{page}": evidence
        for source, manifest in manifests.items()
        for page, evidence in manifest.get("unrefreshed_evidence", {}).items()
    }
    checked, stale_text = _inspect_ocr_alignment(
        files_by_kind["images"], files_by_kind["page_text"], rendered_evidence, file_sha256,
    )
    checks["ocr_pairs_checked"] = checked
    if stale_text:
        errors.append(f"OCR provenance differs from the current image or text for {len(stale_text)} page(s): {', '.join(stale_text[:10])}. Rerun OCR and rebuild the text index.")
    if variant != "no_agent_roles":
        regions = dataset_path / "vlmocr"
        stale_regions = sorted(
            path.stem for path in regions.glob("*.json")
            if path.is_file() and path.stem in stems["images"]
            and _unchanged_evidence(path.stem, "regions", path, rendered_evidence, file_sha256)
        )
        if stale_regions:
            errors.append("Region annotations predate the current page images. Refresh these annotations: " + ", ".join(stale_regions[:10]))
    for channel, source in (("text_index", "page_text"), ("visual_index", "images")):
        if channel not in files_by_kind:
            continue
        stale = _inspect_index_inputs(files_by_kind[channel], files_by_kind[source], file_sha256)
        if stale:
            label = channel.replace("_", " ")
            errors.append(f"The {label} differs from its current inputs. Rebuild it for: {', '.join(stale[:10])}")
    source_count, source_errors = _inspect_local_render_sources(dataset_path, manifests)
    checks["local_render_sources_checked"] = source_count
    errors.extend(source_errors)
    map_path = dataset_path / "record_source_map.json"
    if verify_mapped_pdfs and not errors and (map_path.is_file() or dataset == "archinstruct_qa"):
        checked, _, edition_errors = _inspect_pdf_editions(dataset_path, _load_source_map(map_path))
        checks["rendered_pages_checked"] = checked
        errors.extend(edition_errors)
    return {"passed": not errors, "checks": checks, "errors": errors}


def build_report(root_path, dataset, query_file, variant="full"):
    _validate_variant(variant)
    dataset_path = _dataset_path(root_path, dataset)
    query_path = _query_path(dataset_path, query_file)
    errors = []
    warnings = []
    report = {
        "dataset": str(dataset_path),
        "query_file": str(query_path),
        "variant": variant,
        "checks": {},
        "errors": errors,
        "warnings": warnings,
    }
    if not dataset_path.is_dir():
        errors.append(f"Dataset directory does not exist: {dataset_path}")
        report["passed"] = False
        return report
    if not query_path.is_file():
        errors.append(f"Query file does not exist: {query_path}")
        report["passed"] = False
        return report
    try:
        query_hash = sha256_file(query_path)
        document, records = _records_from_json(query_path)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        errors.append(f"Cannot read query file: {error}")
        report["passed"] = False
        return report

    report["checks"]["query_records"] = len(records)
    try:
        map_path = dataset_path / "record_source_map.json"
        benchmark_queries = isinstance(document, dict) and document.get("dataset_name") == "ArchInstruct-QA"
        source_map_path = map_path if benchmark_queries or dataset == "archinstruct_qa" or map_path.is_file() else None
        map_hash = sha256_file(source_map_path) if source_map_path is not None else None
        validation = validate_dataset(
            query_path,
            source_map_path=source_map_path,
            allow_source_map_superset=query_path != dataset_path / "rag_dataset.json",
        )
        if sha256_file(query_path) != query_hash:
            raise ValueError("The query file changed during preflight")
        report["checks"]["query_file_sha256"] = query_hash
        report["checks"]["query_schema"] = {
            "passed": validation["passed"],
            "error_count": validation["error_count"],
            "errors": validation["errors"][:20],
        }
        if not validation["passed"]:
            errors.append(f"Query schema validation failed: {validation['errors'][0]}")
        elif source_map_path is not None:
            source_map = _load_source_map(source_map_path)
            if sha256_file(source_map_path) != map_hash:
                raise ValueError("The source map changed during preflight")
            report["checks"]["source_map_sha256"] = map_hash
            if variant != "no_retrieval":
                query_uids = {record["uid"] for record in records}
                checked, gold_checked, edition_errors = _inspect_pdf_editions(dataset_path, source_map, query_uids)
                report["checks"]["rendered_pages_checked"] = checked
                report["checks"]["gold_rendered_pages_checked"] = gold_checked
                errors.extend(edition_errors)
    except (OSError, ValueError) as error:
        errors.append(f"Query schema validation could not run: {error}")
    if errors:
        report["passed"] = False
        return report

    if variant != "no_retrieval":
        assets = inspect_assets(root_path, dataset, variant=variant)
        report["checks"]["corpus_assets"] = assets["checks"]
        errors.extend(assets["errors"])
        image_dir = dataset_path / "img"
        image_stems = _available_stems(image_dir, {".jpg", ".jpeg", ".png"})
        required_dirs = {}
        if variant != "no_visual":
            required_dirs["visual_index"] = dataset_path / "colqwen_ingestion"
        required_dirs["text_index"] = dataset_path / "bge_ingestion"
        index_stems = {
            key: _available_stems(path, {".node"})
            for key, path in required_dirs.items()
        }
        report["checks"]["page_images"] = len(image_stems)
        report["checks"]["text_index_nodes"] = len(index_stems["text_index"]) if "text_index" in index_stems else None
        report["checks"]["visual_index_nodes"] = len(index_stems["visual_index"]) if "visual_index" in index_stems else None
        missing_images = []
        missing_text = []
        missing_visual = []
        checked_pages = 0
        for record in records:
            stems = _expected_page_stems(record)
            if stems is None:
                continue
            checked_pages += 1
            if not any(stem in image_stems for stem in stems):
                missing_images.append(stems[0])
            if "text_index" in index_stems and not any(stem in index_stems["text_index"] for stem in stems):
                missing_text.append(stems[0])
            if "visual_index" in index_stems and not any(stem in index_stems["visual_index"] for stem in stems):
                missing_visual.append(stems[0])
        report["checks"]["gold_page_coverage"] = {
            "checked": checked_pages,
            "missing_images": len(set(missing_images)),
            "missing_text_nodes": len(set(missing_text)) if "text_index" in index_stems else None,
            "missing_visual_nodes": len(set(missing_visual)) if "visual_index" in index_stems else None,
        }
        missing_sets = [("page images", missing_images)]
        if "text_index" in index_stems:
            missing_sets.append(("text index nodes", missing_text))
        if "visual_index" in index_stems:
            missing_sets.append(("visual index nodes", missing_visual))
        for label, missing in missing_sets:
            unique_missing = sorted(set(missing))
            if unique_missing:
                errors.append(f"Missing {label} for {len(unique_missing)} referenced page(s): {', '.join(unique_missing[:10])}")

    report["passed"] = not errors
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check dataset schema and required page/index assets before model inference.")
    parser.add_argument("--root_path", default="./data")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--query_file", default="rag_dataset.json")
    parser.add_argument("--variant", choices=VARIANTS, default="full")
    args = parser.parse_args(argv)
    try:
        report = build_report(args.root_path, args.dataset, args.query_file, variant=args.variant)
    except ValueError as error:
        print(json.dumps({"passed": False, "errors": [str(error)]}, ensure_ascii=False, indent=2))
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
