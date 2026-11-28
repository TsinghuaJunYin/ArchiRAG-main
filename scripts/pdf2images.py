import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from filelock import FileLock, Timeout as FileLockTimeout
from pdf2image import convert_from_path, pdfinfo_from_path
from pdf2image.exceptions import PDFPageCountError, PDFSyntaxError, PopplerNotInstalledError
from PIL import Image
from tqdm import tqdm


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stable_sha256_file(path, attempts=3):
    for _ in range(attempts):
        before = os.stat(path)
        digest = _sha256_file(path)
        after = os.stat(path)
        if (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns):
            return digest
    raise RuntimeError(f"Input changed while being read: {path}")


def _atomic_write(path, payload):
    directory = os.path.dirname(path) or "."
    descriptor, temporary_path = tempfile.mkstemp(prefix=".render-manifest-", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
        raise


def _render_cache_is_valid(pdf_path, manifest_path, expected_images, page_count, dpi, *, input_sha256=None):
    if not os.path.isfile(manifest_path) or not all(os.path.isfile(path) for path in expected_images):
        return False
    try:
        with open(manifest_path, "r", encoding="utf-8") as stream:
            manifest = json.load(stream)
        if not valid_render_manifest(manifest):
            return False
        if manifest.get("input_sha256") != (input_sha256 or _sha256_file(pdf_path)):
            return False
        if manifest.get("page_count") != page_count or manifest.get("dpi") != dpi or manifest.get("format") != "JPEG":
            return False
        outputs = manifest.get("output_sha256")
        return isinstance(outputs, list) and len(outputs) == len(expected_images) and all(
            _sha256_file(path) == expected for path, expected in zip(expected_images, outputs)
        )
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False


def _remove_stale_page_images(img_path, imgname, page_count):
    prefix = f"{imgname}_".casefold()
    for filename in os.listdir(img_path):
        folded = filename.casefold()
        if not folded.startswith(prefix) or not folded.endswith(".jpg"):
            continue
        page = folded[len(prefix):-4]
        path = os.path.join(img_path, filename)
        if page.isascii() and page.isdigit() and not page.startswith("0") and int(page) > page_count and os.path.isfile(path):
            os.remove(path)


def parse_args():
    parser = argparse.ArgumentParser(description="Convert a dataset PDF directory to page images")
    parser.add_argument("--dataset", nargs="+", required=True,
                        help="One or more dataset names under ./data/")
    parser.add_argument("--root_path", default="./data")
    parser.add_argument("--thread_count", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-render pages even if the .jpg already exists.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.thread_count < 1 or args.batch_size < 1 or args.dpi < 1:
        raise ValueError("--thread_count, --batch_size, and --dpi must be positive")
    for dataset in args.dataset:
        root_path = os.path.join(args.root_path, dataset)
        pdf_path = os.path.join(root_path, "pdf")
        img_path = os.path.join(root_path, "img")
        if not os.path.isdir(pdf_path):
            raise FileNotFoundError(f"PDF input directory does not exist: {pdf_path}")
        pdf_files = sorted(f for f in os.listdir(pdf_path) if f.lower().endswith(".pdf") and os.path.isfile(os.path.join(pdf_path, f)))
        if not pdf_files:
            raise FileNotFoundError(f"No PDF files found in {pdf_path}")
        if len({os.path.splitext(name)[0].casefold() for name in pdf_files}) != len(pdf_files):
            raise ValueError(f"PDF filenames must have unique stems in {pdf_path}")
        os.makedirs(img_path, exist_ok=True)
        try:
            with FileLock(os.path.join(img_path, ".render.lock"), timeout=0):
                _render_collection(args, dataset, pdf_path, img_path, pdf_files)
        except FileLockTimeout:
            raise RuntimeError(f"Another process is rendering pages in {img_path}. Wait for it to finish.") from None


def _read_render_state(path):
    try:
        state = json.loads(Path(path).read_bytes())
        return state if isinstance(state, dict) else {}
    except (OSError, ValueError):
        return {}


def _is_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None


def _valid_page_evidence(evidence):
    if not isinstance(evidence, dict):
        return False
    for number, row in evidence.items():
        if re.fullmatch(r"[1-9][0-9]*", number) is None or not isinstance(row, dict):
            return False
        for kind, signature in row.items():
            if kind not in {"text", "regions"} or not isinstance(signature, dict) or not _is_digest(signature.get("sha256")):
                return False
            if "image_sha256" not in signature:
                return False
            previous_image = signature["image_sha256"]
            if previous_image is not None and not _is_digest(previous_image):
                return False
    return True


def valid_render_manifest(state):
    if not isinstance(state, dict) or not _is_digest(state.get("input_sha256")):
        return False
    page_count = state.get("page_count")
    hashes = state.get("output_sha256")
    if type(page_count) is not int or page_count < 1 or not isinstance(hashes, list) or len(hashes) != page_count:
        return False
    evidence = state.get("unrefreshed_evidence", {})
    return (
        all(_is_digest(digest) for digest in hashes)
        and _valid_page_evidence(evidence)
        and all(len(number) <= len(str(page_count)) and int(number) <= page_count for number in evidence)
    )


def _capture_page_evidence(expected_images, manifest_path, pending_path):
    if os.path.isfile(pending_path) and os.path.getsize(pending_path):
        pending = _read_render_state(pending_path).get("page_evidence")
        if not _valid_page_evidence(pending):
            raise ValueError(f"Cannot verify the interrupted render state. Render into a clean collection: {pending_path}")
        return pending
    previous_state = _read_render_state(manifest_path)
    if not valid_render_manifest(previous_state):
        previous_state = {}
    previous = previous_state.get("unrefreshed_evidence", {})
    image_hashes = previous_state.get("output_sha256", [])
    evidence = {}
    for number, image in enumerate(map(Path, expected_images), start=1):
        page = str(number)
        corpus = image.parent.parent
        paths = {
            "text": corpus / "ppocr" / (image.stem + ".txt"),
            "regions": corpus / "vlmocr" / (image.stem + ".json"),
        }
        page_state = {}
        image_digest = image_hashes[number - 1] if number <= len(image_hashes) else None
        if not isinstance(image_digest, str):
            image_digest = None
        for kind, path in paths.items():
            if not path.is_file():
                continue
            digest = _sha256_file(path)
            saved = previous.get(page, {}).get(kind, {})
            if saved and saved["sha256"].lower() == digest:
                page_state[kind] = saved
            else:
                page_state[kind] = {"sha256": digest, "image_sha256": image_digest}
        if page_state:
            evidence[page] = page_state
    return evidence


def _render_collection(args, dataset, pdf_path, img_path, pdf_files):
    expected_manifests = {os.path.splitext(name)[0] + ".render.json" for name in pdf_files}
    orphaned = sorted(name for name in os.listdir(img_path) if name.endswith(".render.json") and name not in expected_manifests)
    if orphaned:
        raise ValueError(
            "The image directory contains rendered sources absent from the PDF directory. "
            "Restore the source PDFs or render the current collection in a clean dataset directory. "
            f"Unmatched manifests: {', '.join(orphaned[:10])}"
        )
    for filename in tqdm(pdf_files, desc=f"[{dataset}] pdf->img"):
        filepath = os.path.join(pdf_path, filename)
        imgname = os.path.splitext(filename)[0]
        input_hash = _stable_sha256_file(filepath)
        page_count = int(pdfinfo_from_path(filepath)["Pages"])
        expected_images = [
            os.path.join(img_path, f"{imgname}_{page}.jpg")
            for page in range(1, page_count + 1)
        ]
        manifest_path = os.path.join(img_path, f"{imgname}.render.json")
        pending_path = manifest_path + ".pending"
        if not args.overwrite and _render_cache_is_valid(
            filepath, manifest_path, expected_images, page_count, args.dpi, input_sha256=input_hash,
        ):
            _remove_stale_page_images(img_path, imgname, page_count)
            if os.path.isfile(pending_path):
                os.unlink(pending_path)
            continue
        evidence = _capture_page_evidence(expected_images, manifest_path, pending_path)
        _atomic_write(pending_path, json.dumps({"page_evidence": evidence}).encode("utf-8"))
        if os.path.isfile(manifest_path):
            os.unlink(manifest_path)
        for first_page in range(1, page_count + 1, args.batch_size):
            last_page = min(page_count, first_page + args.batch_size - 1)
            with tempfile.TemporaryDirectory(prefix=".render-pages-", dir=img_path) as batch_dir:
                images = convert_from_path(
                    filepath,
                    first_page=first_page,
                    last_page=last_page,
                    thread_count=args.thread_count,
                    dpi=args.dpi,
                    output_folder=batch_dir,
                    paths_only=True,
                )
                expected_count = last_page - first_page + 1
                if len(images) != expected_count:
                    raise RuntimeError(
                        f"Rendered {len(images)} pages from {filename} for pages {first_page}-{last_page}, expected {expected_count}"
                    )
                for page, image_path in enumerate(images, start=first_page):
                    jpeg_path = os.path.join(batch_dir, f"{page}.jpg")
                    with Image.open(image_path) as image:
                        image.save(jpeg_path, "JPEG")
                    os.replace(jpeg_path, expected_images[page - 1])
                    os.unlink(image_path)
        _remove_stale_page_images(img_path, imgname, page_count)
        if _stable_sha256_file(filepath) != input_hash:
            raise RuntimeError(f"PDF changed during rendering; retry with a stable source file: {filepath}")
        manifest = {
            "input_sha256": input_hash,
            "page_count": page_count,
            "dpi": args.dpi,
            "format": "JPEG",
            "output_sha256": [_sha256_file(path) for path in expected_images],
        }
        unrefreshed = {}
        for page, image_digest in enumerate(manifest["output_sha256"], start=1):
            stale = {
                kind: signature for kind, signature in evidence.get(str(page), {}).items()
                if (signature["image_sha256"] or "").lower() != image_digest
            }
            if stale:
                unrefreshed[str(page)] = stale
        if unrefreshed:
            manifest["unrefreshed_evidence"] = unrefreshed
        _atomic_write(
            manifest_path,
            json.dumps(manifest, ensure_ascii=False, sort_keys=True).encode("utf-8"),
        )
        os.unlink(pending_path)


if __name__ == "__main__":
    try:
        main()
    except PopplerNotInstalledError:
        raise SystemExit("Install Poppler and make pdfinfo and pdftoppm available on PATH.") from None
    except (OSError, ValueError, RuntimeError, PDFPageCountError, PDFSyntaxError) as error:
        raise SystemExit(str(error)) from None
