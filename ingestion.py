import argparse
import hashlib
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from filelock import FileLock, Timeout as FileLockTimeout
from tqdm import tqdm
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SimpleFileNodeParser, SentenceSplitter
from llama_index.readers.file import FlatReader
from llama_index.core import SimpleDirectoryReader
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from llms.openai_embedding import maybe_build_openai_embedding
from llms.vl_embedding import VL_Embedding, detect_vl_embedding_kind, resolve_torch_device
from utils.model_identity import embedding_backend_identity, model_identity, require_bge_m3_cls_pooling


def _env_int(name, default):
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _text_chunk_id(index, document):
    return f"{document.node_id}:{index}"


def _stable_sha256_file(path, attempts=3):
    for _ in range(attempts):
        before = os.stat(path)
        digest = _sha256_file(path)
        after = os.stat(path)
        if (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns):
            return digest
    raise RuntimeError(f"Input changed while being read: {path}")


def _atomic_write(path, payload):
    destination = os.fspath(path)
    parent = os.path.dirname(destination) or "."
    os.makedirs(parent, exist_ok=True)
    descriptor, staging = tempfile.mkstemp(prefix=".node-write-", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staging, destination)
    except BaseException:
        try:
            os.unlink(staging)
        except FileNotFoundError:
            pass
        raise


class Ingestion:
    def __init__(
        self,
        dataset_dir,
        input_prefix="ppocr",
        output_prefix="bge_ingestion",
        embed_model_name="BAAI/bge-m3",
        workers=None,
        device=None,
        max_files=None,
        force=False,
        *,
        source_directory=None,
    ):
        self.dataset_dir = os.fspath(dataset_dir)
        if not isinstance(input_prefix, str) or input_prefix in {"", ".", ".."} or any(character in input_prefix for character in ("/", "\\", ":")):
            raise ValueError(
                "input_prefix must name one directory directly under dataset_dir; "
                "text and image inputs must use separate ingestion directories"
            )
        if source_directory is not None and input_prefix != "txt":
            raise ValueError("source_directory requires input_prefix='txt'")
        if not isinstance(output_prefix, str) or output_prefix in {"", ".", ".."} or any(character in output_prefix for character in ("/", "\\", ":")):
            raise ValueError("output_prefix must name one directory directly under dataset_dir")
        self.input_prefix = input_prefix
        self.input_dir = (
            os.path.abspath(os.path.expanduser(os.fspath(source_directory)))
            if source_directory is not None else os.path.join(self.dataset_dir, input_prefix)
        )
        self.output_dir = os.path.join(self.dataset_dir, output_prefix)
        if Path(self.input_dir).resolve() == Path(self.output_dir).resolve():
            raise ValueError("The ingestion source and index directories must be distinct")
        if not os.path.isdir(self.input_dir):
            raise FileNotFoundError(f"Ingestion input directory does not exist: {self.input_dir}")
        self.input_suffixes = {".txt"} if source_directory is not None else {".txt", ".jpg", ".jpeg", ".png"}
        suffixes = {path.suffix.lower() for path in Path(self.input_dir).iterdir() if path.is_file() and path.suffix.lower() in self.input_suffixes}
        if not suffixes:
            raise ValueError(f"No supported text or page-image inputs were found in {self.input_dir}")
        if ".txt" in suffixes and len(suffixes) > 1:
            raise ValueError("Text and image inputs must use separate ingestion directories")
        self.image_input = ".txt" not in suffixes
        self.output_file_format = "document"
        self.chunk_size = 1024
        self.overlap_size = 0
        if workers is None:
            workers = _env_int("ARCHIRAG_INGESTION_WORKERS", 1)
        self.workers = workers
        if type(self.workers) is not int or self.workers < 1:
            raise ValueError("workers must be a positive integer")
        if max_files is not None and (type(max_files) is not int or max_files < 1):
            raise ValueError("max_files must be a positive integer when supplied")
        self.device = device or os.getenv("ARCHIRAG_DEVICE") or "auto"
        self.max_files = max_files
        self.force = bool(force)
        self.embed_model_name = embed_model_name
        channel = "visual" if self.image_input else "text"
        allow_remote = input_prefix != "ppocr"
        self.model_identity = model_identity(embed_model_name, channel, allow_remote=allow_remote)
        self.embedding_backend = embedding_backend_identity(
            channel, model_name=embed_model_name, allow_remote=allow_remote,
        )
        self.reader = FlatReader()
        self.pipeline = self._create_pipeline()
        self.pipeline.disable_cache = True

    def _text_splitter(self):
        return SentenceSplitter(
            id_func=_text_chunk_id,
            include_metadata=True,
            include_prev_next_rel=True,
            chunk_size=self.chunk_size,
            chunk_overlap=self.overlap_size,
            separator=" ",
            paragraph_separator="\n\n\n",
            secondary_chunking_regex="[^,.;。？！]+[,.;。？！]?",
        )

    def _create_pipeline(self):
        family = detect_vl_embedding_kind(self.embed_model_name)
        if self.image_input and not family:
            raise ValueError("Page-image indexing requires a supported visual retrieval encoder")
        if family and self.image_input:
            self.reader = SimpleDirectoryReader(input_dir=self.input_dir, exclude_hidden=False)
            return IngestionPipeline(
                transformations=[
                    SimpleFileNodeParser(),
                    VL_Embedding(model=self.embed_model_name, mode="image", device=self.device, revision=self.model_identity["revision"]),
                ]
            )
        if family:
            raise ValueError("Text indexing requires a text embedding model such as BAAI/bge-m3")
        if self.embedding_backend["type"] == "openai_compatible":
            remote = maybe_build_openai_embedding(self.embed_model_name)
            return IngestionPipeline(transformations=[self._text_splitter(), remote])
        selected = resolve_torch_device(self.device, min_cuda_free_gb=8.0)
        if self.embedding_backend.get("passage_task"):
            from llms.jina_embedding import JinaV3Embedding

            encoder = JinaV3Embedding(
                self.embed_model_name, device=selected, revision=self.model_identity["revision"], embed_batch_size=1,
            )
            return IngestionPipeline(transformations=[self._text_splitter(), encoder])
        model_kwargs = {}
        revision = self.model_identity["revision"]
        if revision:
            model_kwargs["revision"] = revision
        encoder = HuggingFaceEmbedding(
            model_name=self.embed_model_name,
            embed_batch_size=1,
            trust_remote_code=False,
            device=selected,
            **model_kwargs,
        )
        require_bge_m3_cls_pooling(self.embed_model_name, encoder)
        return IngestionPipeline(transformations=[self._text_splitter(), encoder])

    def _configuration(self, input_file):
        config_digest = None
        model_directory = Path(self.embed_model_name).expanduser()
        config_file = model_directory / "config.json"
        if config_file.is_file():
            config_digest = _sha256_file(config_file)
        image_input = self.image_input
        return {
            "embedding_model": self.embed_model_name,
            "model_identity": self.model_identity,
            "embedding_backend": self.embedding_backend,
            "model_config_sha256": config_digest,
            "input_prefix": self.input_prefix,
            "input_file": Path(input_file).name,
            "output_prefix": os.path.basename(self.output_dir),
            "chunk_size": None if image_input else self.chunk_size,
            "chunk_overlap": None if image_input else self.overlap_size,
            **({} if image_input else {"chunk_identity": "source_filename_and_chunk_index"}),
            "embedding_input": "page_image" if image_input else "text_content",
            "input_suffix": Path(input_file).suffix.lower(),
        }

    def _cache_valid(self, input_file, output_file):
        source = os.fspath(input_file)
        target = os.fspath(output_file)
        manifest_file = target + ".manifest.json"
        if self.force:
            return False
        if not all(os.path.isfile(path) for path in (source, target, manifest_file)):
            valid = False
        else:
            try:
                with open(manifest_file, "r", encoding="utf-8") as stream:
                    manifest = json.load(stream)
                if not isinstance(manifest, dict):
                    return False
                source_hash = _stable_sha256_file(source)
                valid = (
                    manifest.get("input_sha256") == source_hash
                    and manifest.get("output_sha256") == _sha256_file(target)
                    and manifest.get("configuration") == self._configuration(source)
                )
            except (OSError, json.JSONDecodeError, UnicodeDecodeError, TypeError):
                valid = False
        return valid

    def _read_documents(self, input_file):
        path = Path(input_file)
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            return self.reader.load_file(path, self.reader.file_metadata, self.reader.file_extractor, raise_on_error=True)
        documents = self.reader.load_data(path)
        for document in documents:
            document.id_ = hashlib.sha256(path.name.encode("utf-8")).hexdigest()
            document.set_content(document.text.lstrip("\ufeff"))
            document.excluded_embed_metadata_keys = list(document.metadata)
            document.excluded_llm_metadata_keys = list(document.metadata)
        return [document for document in documents if document.text.strip()]

    def ingestion_example(self, input_file, output_file):
        if self._cache_valid(input_file, output_file):
            return False
        source_hash = _stable_sha256_file(input_file)
        documents = self._read_documents(input_file)
        options = {"documents": documents, "show_progress": False}
        if Path(input_file).suffix.lower() in {".jpg", ".jpeg", ".png"}:
            options["num_workers"] = 1
        nodes = self.pipeline.run(**options) if documents else []
        if self.image_input and not nodes:
            raise ValueError(f"No visual retrieval node was produced for {input_file}")
        if _stable_sha256_file(input_file) != source_hash:
            raise RuntimeError(f"Input changed while indexing; retry with a stable source file: {input_file}")
        serialized = json.dumps([node.to_dict() for node in nodes], ensure_ascii=False, indent=2).encode("utf-8")
        _atomic_write(output_file, serialized)
        manifest = {
            "input_sha256": source_hash,
            "output_sha256": hashlib.sha256(serialized).hexdigest(),
            "configuration": self._configuration(input_file),
        }
        if _stable_sha256_file(input_file) != source_hash:
            try:
                os.unlink(output_file)
            except FileNotFoundError:
                pass
            raise RuntimeError(f"Input changed while committing the index; retry with a stable source file: {input_file}")
        _atomic_write(
            os.fspath(output_file) + ".manifest.json",
            json.dumps(manifest, ensure_ascii=False, sort_keys=True).encode("utf-8"),
        )
        return True

    def ingestion_multi_session(self):
        os.makedirs(self.output_dir, exist_ok=True)
        try:
            with FileLock(os.path.join(self.output_dir, ".index.lock"), timeout=0):
                self._ingest_files()
        except FileLockTimeout:
            raise RuntimeError(f"Another ingestion process is writing {self.output_dir}. Wait for it to finish.") from None

    def _ingest_files(self):
        input_files = [
            name for name in sorted(os.listdir(self.input_dir))
            if os.path.isfile(os.path.join(self.input_dir, name)) and Path(name).suffix.lower() in self.input_suffixes
        ]
        if not input_files:
            raise ValueError(f"No supported text or page-image inputs were found in {self.input_dir}")
        stems = {Path(name).stem for name in input_files}
        if len(input_files) != len({stem.casefold() for stem in stems}):
            raise ValueError("Input files share an output node filename; make their base names unique before indexing")
        orphaned = [
            path.name for path in Path(self.output_dir).iterdir()
            if path.is_file() and path.suffix.lower() == ".node" and path.stem not in stems
        ]
        if orphaned:
            raise ValueError("The index contains nodes for absent source files; use an empty output directory or remove stale nodes: " + ", ".join(sorted(orphaned)[:10]))
        queue = []
        for filename in input_files:
            source = os.path.join(self.input_dir, filename)
            output = os.path.join(self.output_dir, Path(filename).stem + ".node")
            if not self._cache_valid(source, output):
                queue.append((source, output))
        if self.max_files is not None:
            queue = queue[:self.max_files]
        if self.workers == 1:
            for source, output in tqdm(queue):
                self.ingestion_example(source, output)
            return
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            tasks = {pool.submit(self.ingestion_example, source, output): source for source, output in queue}
            for future in tqdm(as_completed(tasks), total=len(tasks), desc="Indexing pages"):
                future.result()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build page-level text or visual retrieval nodes.")
    parser.add_argument("--root_path", default=os.getenv("ARCHIRAG_ROOT_PATH", "./data"))
    configured = os.getenv("ARCHIRAG_DATASETS")
    parser.add_argument("--datasets", nargs="+", default=configured.split(",") if configured else None)
    parser.add_argument("--input_prefix", default=os.getenv("ARCHIRAG_INPUT_PREFIX", "img"))
    parser.add_argument("--output_prefix", default=os.getenv("ARCHIRAG_OUTPUT_PREFIX", "colqwen_ingestion"))
    parser.add_argument("--embed_model_name", default=os.getenv("ARCHIRAG_EMBED_MODEL", "vidore/colqwen2-v1.0"))
    parser.add_argument("--workers", type=int, default=_env_int("ARCHIRAG_INGESTION_WORKERS", 1))
    parser.add_argument("--device", default=os.getenv("ARCHIRAG_DEVICE", "auto"))
    parser.add_argument("--max_files", type=int)
    parser.add_argument("--force", action="store_true")
    options = parser.parse_args(argv)
    if not options.datasets:
        parser.error("provide --datasets or set ARCHIRAG_DATASETS")
    try:
        for name in options.datasets:
            task = Ingestion(
                os.path.join(options.root_path, name),
                input_prefix=options.input_prefix,
                output_prefix=options.output_prefix,
                embed_model_name=options.embed_model_name,
                workers=options.workers,
                device=options.device,
                max_files=options.max_files,
                force=options.force,
            )
            task.ingestion_multi_session()
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
