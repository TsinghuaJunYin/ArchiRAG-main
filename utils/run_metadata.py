import hashlib
import importlib.metadata
import ipaddress
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def canonical_hash(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256_text(payload)


def decode_jsonl(content, path):
    decoder = json.JSONDecoder()
    records = []
    cursor = 0
    while cursor < len(content):
        while cursor < len(content) and content[cursor].isspace():
            cursor += 1
        if cursor == len(content):
            break
        record, cursor = decoder.raw_decode(content, cursor)
        if not isinstance(record, dict):
            raise ValueError(f"JSONL entries must be objects in {path}")
        records.append(record)
    return records


def _is_incomplete_jsonl_record(record):
    try:
        text = record.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        if error.reason != "unexpected end of data" or error.end != len(record):
            return False
        text = record[:error.start].decode("utf-8-sig")
    text = text.lstrip()
    if not text.startswith("{"):
        return False
    try:
        json.loads(text)
    except json.JSONDecodeError as error:
        if error.pos == len(text) or error.msg == "Unterminated string starting at":
            return True
        suffix = text[error.pos:]
        if error.msg == "Expecting value":
            return any(token.startswith(suffix) for token in ("true", "false", "null", "-", "NaN", "Infinity", "-Infinity"))
        if error.msg == r"Invalid \uXXXX escape":
            return len(suffix) <= 5 and all(digit in "0123456789abcdefABCDEF" for digit in suffix[1:])
        if error.msg == "Expecting ',' delimiter" and suffix in {".", "e", "E", "e+", "e-", "E+", "E-"}:
            return text[error.pos - 1] in "0123456789"
    return False


def read_resumable_jsonl(path):
    content = Path(path).read_bytes()
    try:
        return decode_jsonl(content.decode("utf-8-sig"), path), None
    except (UnicodeDecodeError, json.JSONDecodeError):
        prefix, newline, tail = content.rpartition(b"\n")
        if not _is_incomplete_jsonl_record(tail):
            raise
        records = decode_jsonl(prefix.decode("utf-8-sig"), path)
        return records, len(prefix) + len(newline)


def write_json_artifact(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, staging = tempfile.mkstemp(prefix=".artifact-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staging, path)
    finally:
        Path(staging).unlink(missing_ok=True)


def loopback_http_host(value):
    try:
        endpoint = urlsplit(value)
    except ValueError:
        return None
    host = endpoint.hostname
    if endpoint.scheme != "http" or not host:
        return None
    if host.rstrip(".") == "localhost":
        return host
    try:
        return host if ipaddress.ip_address(host).is_loopback else None
    except ValueError:
        return None


def safe_endpoint_url(value):
    if not isinstance(value, str) or not value:
        return None
    try:
        endpoint = urlsplit(value)
        if endpoint.scheme not in {"http", "https"} or not endpoint.hostname:
            return None
    except ValueError:
        return None
    authority = endpoint.netloc.rsplit("@", 1)[-1]
    return urlunsplit((endpoint.scheme, authority, endpoint.path.rstrip("/"), "", ""))


def safe_request_error(error):
    status_code = getattr(error, "status_code", None)
    if status_code is None:
        status_code = getattr(getattr(error, "response", None), "status_code", None)
    error_name = type(error).__name__
    if type(status_code) is int and 100 <= status_code <= 599:
        return f"{error_name} (HTTP {status_code})"
    return error_name


def _version(package_name):
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_revision(project_root):
    if not (project_root / ".git").exists():
        return None
    try:
        completed = subprocess.run(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
        return completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _source_tree_sha256(project_root):
    root = Path(project_root).resolve()
    source_modules = ("archirag_agents.py", "eval.py", "ingestion.py", "search_engine.py")
    source_folders = {"agent", "llms", "scripts", "utils"}
    source_suffixes = {".py", ".sh"}
    digest = hashlib.sha256()
    paths = [root / name for name in source_modules if (root / name).is_file()]
    for folder in sorted(source_folders):
        for directory, subdirectories, files in os.walk(root / folder):
            subdirectories[:] = sorted(name for name in subdirectories if name != "__pycache__" and not name.startswith("."))
            paths.extend(Path(directory) / name for name in files if Path(name).suffix in source_suffixes)
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        digest.update(b"\0")
    return digest.hexdigest()


def _hardware_metadata():
    result = {"cuda_available": None, "cuda_version": None, "gpus": []}
    try:
        import torch

        result["cuda_available"] = bool(torch.cuda.is_available())
        result["cuda_version"] = torch.version.cuda
        if result["cuda_available"]:
            result["gpus"] = [
                torch.cuda.get_device_name(index)
                for index in range(torch.cuda.device_count())
            ]
    except Exception:
        pass
    return result


def build_runtime_metadata(project_root):
    project_root = Path(project_root).resolve()
    package_names = {
        "torch": "torch",
        "transformers": "transformers",
        "colpali_engine": "colpali-engine",
        "peft": "peft",
        "sentence_transformers": "sentence-transformers",
        "llama_index": "llama-index",
        "scikit_learn": "scikit-learn",
        "openai": "openai",
        "httpx": "httpx",
        "httpcore": "httpcore",
        "h11": "h11",
        "requests": "requests",
        "vllm": "vllm",
        "paddleocr": "paddleocr",
        "paddlepaddle": "paddlepaddle",
        "numpy": "numpy",
        "pillow": "Pillow",
        "opencv": "opencv-python-headless",
        "pdf2image": "pdf2image",
        "fastdeploy": "fastdeploy-python",
    }
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "code_revision": _git_revision(project_root),
        "code_tree_sha256": _source_tree_sha256(project_root),
        "packages": {key: _version(package) for key, package in package_names.items()},
        "hardware": _hardware_metadata(),
        "inference_endpoint": safe_endpoint_url(
            os.getenv("ARCHIRAG_OPENAI_BASE_URL") or "http://127.0.0.1:8000/v1"
        ),
        "inference_model": os.getenv("ARCHIRAG_SERVED_MODEL", "Qwen3.5-9B"),
        "declared_generation_model_revision": os.getenv("ARCHIRAG_GENERATION_MODEL_REVISION"),
        "vllm_server_requirement": "vllm==0.17.0",
    }
