import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path


JINA_V3_MODEL_REVISION = "ab036b023d30b4d1138c4c3bfa9f0c445ab455d6"
JINA_V3_CODE_REVISION = "845308d0fd72a8406a3e378450e1a09522790419"
JINA_V3_QUERY_TASK = "retrieval.query"
JINA_V3_PASSAGE_TASK = "retrieval.passage"


def is_jina_v3(model_name):
    root = Path(str(model_name)).expanduser()
    if root.name.casefold() == "jina-embeddings-v3":
        return True
    config_path = root / "config.json"
    if not config_path.is_file():
        return False
    with config_path.open(encoding="utf-8") as stream:
        config = json.load(stream)
    return isinstance(config, dict) and config.get("_name_or_path") == "jinaai/jina-embeddings-v3"


def _sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def embedding_revision(channel):
    return (
        os.getenv(f"ARCHIRAG_{channel.upper()}_EMBED_REVISION")
        or os.getenv("ARCHIRAG_MODEL_REVISION")
    )


def visual_base_revision():
    revision = os.getenv("ARCHIRAG_VISUAL_BASE_REVISION")
    if revision is not None and (len(revision) != 40 or any(character not in "0123456789abcdefABCDEF" for character in revision)):
        raise ValueError("ARCHIRAG_VISUAL_BASE_REVISION must be a 40-character checkpoint revision")
    return revision


def embedding_backend_identity(channel, *, model_name=None, allow_remote=True):
    if channel == "visual":
        return {"type": "local", "colpali_engine_version": version("colpali-engine")}
    endpoint = os.getenv("ARCHIRAG_EMBED_OPENAI_BASE_URL")
    if allow_remote and endpoint:
        digest = hashlib.sha256(endpoint.rstrip("/").encode("utf-8")).hexdigest()
        return {"type": "openai_compatible", "endpoint_sha256": digest}
    if model_name is not None and is_jina_v3(model_name):
        return {
            "type": "local",
            "model_code_revision": JINA_V3_CODE_REVISION,
            "query_task": JINA_V3_QUERY_TASK,
            "passage_task": JINA_V3_PASSAGE_TASK,
            "use_flash_attn": False,
        }
    return {"type": "local"}


def require_bge_m3_cls_pooling(model_name, embedder):
    if Path(str(model_name)).name.casefold() != "bge-m3":
        return
    from sentence_transformers.models import Pooling

    pooling = [module.get_pooling_mode_str() for module in embedder._model if isinstance(module, Pooling)]
    if pooling != ["cls"]:
        raise ValueError("BGE-M3 requires its CLS pooling configuration. Use a complete checkpoint with modules.json and 1_Pooling/config.json.")


def model_identity(model_name, channel, *, allow_remote=True):
    name = str(model_name)
    root = Path(name).expanduser()
    base_revision = visual_base_revision() if channel == "visual" else None
    base_identity = {"base_revision": base_revision} if base_revision else {}
    if not root.is_dir():
        revision = embedding_revision(channel)
        if channel == "text" and embedding_backend_identity(channel, model_name=name, allow_remote=allow_remote).get("query_task"):
            revision = revision or JINA_V3_MODEL_REVISION
            if len(revision) != 40 or any(character not in "0123456789abcdefABCDEF" for character in revision):
                raise ValueError("Jina v3 requires a 40-character checkpoint revision")
        return {"model": name, "revision": revision, "local_tree_sha256": None, **base_identity}
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(_sha256_file(path).encode("ascii"))
        digest.update(b"\0")
    return {"model": name, "revision": None, "local_tree_sha256": digest.hexdigest(), **base_identity}
