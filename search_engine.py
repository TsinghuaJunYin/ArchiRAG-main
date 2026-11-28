import json
import hashlib
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.mixture import GaussianMixture
from tqdm import tqdm
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.indices.query.schema import QueryBundle
from llama_index.core.llms import MockLLM
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.schema import ImageNode, NodeWithScore, TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from llms.openai_embedding import maybe_build_openai_embedding
from llms.vl_embedding import VL_Embedding, detect_vl_embedding_kind, resolve_torch_device
from utils.format_converter import nodefile2node, nodes2dict
from utils.page_paths import index_page_images, resolve_page_image
from utils.model_identity import embedding_backend_identity, is_jina_v3, model_identity, require_bge_m3_cls_pooling
from utils.run_metadata import canonical_hash


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _path_and_page(item):
    node = item.node if hasattr(item, "node") else item
    metadata = getattr(node, "metadata", None) or {}
    path = (
        getattr(node, "image_path", None)
        or metadata.get("file_name")
        or metadata.get("filename")
        or metadata.get("file_path")
        or ""
    )
    normalized = str(path).replace("\\", "/")
    page = os.path.splitext(os.path.basename(normalized))[0]
    return str(path), str(page or getattr(node, "node_id", ""))


def _collapse_nodes_to_pages(records: List[NodeWithScore]) -> Tuple[List[NodeWithScore], Dict[str, Any]]:
    chosen = {}
    for position, record in enumerate(records):
        _, page_id = _path_and_page(record)
        if not page_id:
            continue
        score = float(record.score if record.score is not None else 0.0)
        if not np.isfinite(score):
            raise ValueError("Retrieval scores must be finite")
        previous = chosen.get(page_id)
        if previous is None or score > previous[0]:
            chosen[page_id] = (score, position, record)
    ordered = sorted(chosen.values(), key=lambda value: (-value[0], value[1]))
    return [value[2] for value in ordered], {
        "retrieved_index_nodes": len(records),
        "unique_pages": len(chosen),
    }


def _gmm_filter(
    recall_result: List[NodeWithScore],
    input_length: int = 20,
    max_valid_length: int = 10,
    min_valid_length: int = 5,
    posterior_threshold: float = 0.5,
) -> Tuple[List[NodeWithScore], Dict[str, Any]]:
    if type(input_length) is not int or type(min_valid_length) is not int or type(max_valid_length) is not int:
        raise ValueError("GMM candidate counts must be integers")
    if not 1 <= min_valid_length <= max_valid_length <= input_length:
        raise ValueError("GMM candidate bounds must satisfy 1 <= minimum <= maximum <= input size")
    if not np.isfinite(posterior_threshold) or not 0 <= posterior_threshold <= 1:
        raise ValueError("GMM posterior threshold must lie in [0, 1]")
    ordered = list(recall_result)
    all_scores = [float(item.score if item.score is not None else 0.0) for item in ordered]
    if not np.isfinite(all_scores).all():
        raise ValueError("Retrieval scores must be finite")
    ordered = [item for _, item in sorted(enumerate(ordered), key=lambda pair: (-all_scores[pair[0]], pair[0]))]
    candidates = ordered[:input_length]
    options = {
        "input_candidates": len(candidates),
        "n_components": 2,
        "n_init": 1,
        "random_state": 0,
        "posterior_threshold": posterior_threshold,
        "minimum_retained": min_valid_length,
        "maximum_retained": max_valid_length,
    }
    if not candidates:
        return [], {**options, "posterior_selected": 0, "fallback": "empty_input", "retained": 0}
    scores = np.asarray([float(item.score if item.score is not None else 0.0) for item in candidates])
    if not np.isfinite(scores).all():
        raise ValueError("Retrieval scores must be finite")
    fallback = None
    posterior_count = 0
    if len(candidates) == 1 or np.allclose(scores, scores[0]):
        indices = list(range(min(len(candidates), min_valid_length)))
        fallback = "constant_or_single_score_list"
    else:
        try:
            model = GaussianMixture(n_components=2, n_init=1, random_state=0)
            matrix = scores.reshape(-1, 1)
            model.fit(matrix)
            upper = int(np.argmax(model.means_.reshape(-1)))
            posteriors = model.predict_proba(matrix)
            indices = np.flatnonzero(
                (posteriors.argmax(axis=1) == upper) & (posteriors[:, upper] > posterior_threshold)
            ).tolist()
            posterior_count = len(indices)
            indices.sort(key=lambda index: (-scores[index], index))
            if len(indices) < min_valid_length:
                indices = sorted(range(len(candidates)), key=lambda index: (-scores[index], index))[:min(min_valid_length, len(candidates))]
                fallback = "posterior_selection_below_minimum"
            else:
                indices = indices[:max_valid_length]
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            indices = sorted(range(len(candidates)), key=lambda index: (-scores[index], index))[:min(min_valid_length, len(candidates))]
            fallback = "gmm_fit_failed"
    kept = [candidates[index] for index in indices]
    return kept, {**options, "posterior_selected": posterior_count, "fallback": fallback, "retained": len(kept)}


def gmm(
    recall_result: list[NodeWithScore],
    input_length: int = 20,
    max_valid_length: int = 10,
    min_valid_length: int = 5,
    posterior_threshold: float = 0.5,
) -> List[NodeWithScore]:
    return _gmm_filter(recall_result, input_length, max_valid_length, min_valid_length, posterior_threshold)[0]


class SearchEngine:
    def __init__(self, dataset, node_dir_prefix=None, embed_model_name="BAAI/bge-m3", index_kind=None, *, device=None, source_directory=None, page_aligned=False):
        self.dataset = dataset
        self.dataset_dir = os.path.join("./data", dataset)
        self.embed_model_name = embed_model_name
        self.device = device
        self.source_directory = (
            os.path.abspath(os.path.expanduser(os.fspath(source_directory)))
            if source_directory is not None else None
        )
        if index_kind is not None and index_kind not in {"text", "visual"}:
            raise ValueError("index_kind must be text or visual")
        inferred_kind = "visual" if detect_vl_embedding_kind(embed_model_name) else "text"
        self.index_kind = index_kind or inferred_kind
        self.page_aligned = page_aligned
        self._retrieval_lock = Lock()
        if self.index_kind == "visual" and inferred_kind != "visual":
            raise ValueError("A visual index requires a supported ColQwen2 or ColPali checkpoint")
        if self.index_kind == "text" and inferred_kind == "visual":
            raise ValueError("A text index requires a text embedding model such as BAAI/bge-m3")
        if self.index_kind == "visual" and self.source_directory is not None:
            raise ValueError("source_directory is available for text indexes only")
        self.model_identity = model_identity(embed_model_name, self.index_kind, allow_remote=not page_aligned)
        self.embedding_backend = embedding_backend_identity(
            self.index_kind, model_name=embed_model_name, allow_remote=not page_aligned,
        )
        self.node_dir_prefix = node_dir_prefix or self._infer_node_directory(embed_model_name, allow_remote=not page_aligned)
        self.node_dir = os.path.join(self.dataset_dir, self.node_dir_prefix)
        self.vl_ret = self.index_kind == "visual"
        self.recall_num = 100
        self.gmm = False
        self.return_raw = False
        self.input_gmm = 20
        self.max_output_gmm = 10
        self.min_output_gmm = 5
        self.vector_index = None
        self.query_engine = None
        self.embedding_img = []
        self.nodes = self.load_nodes()
        self.vector_embed_model = None
        if self.nodes:
            self.vector_embed_model = self._make_embedder()
            self._prepare_retriever()

    @staticmethod
    def _infer_node_directory(name, *, allow_remote=True):
        normalized = str(name).casefold()
        kind = detect_vl_embedding_kind(name)
        if kind is not None:
            return f"{kind}_ingestion"
        if is_jina_v3(name):
            backend = embedding_backend_identity("text", model_name=name, allow_remote=allow_remote)
            return "openai_jina_ingestion" if backend["type"] == "openai_compatible" else "jina_local_ingestion"
        choices = (
            ("bge", "bge_ingestion"),
            ("nv-embed", "nv_ingestion"),
            ("jina", "openai_jina_ingestion"),
        )
        for fragment, directory in choices:
            if fragment in normalized:
                return directory
        raise ValueError("node_dir_prefix is required when the model family does not select an index directory")

    def _make_embedder(self):
        requested_device = getattr(self, "device", None) or os.getenv("ARCHIRAG_DEVICE", "auto")
        if self.vl_ret:
            return VL_Embedding(
                model=self.embed_model_name,
                mode="image",
                device=requested_device,
                revision=self.model_identity["revision"],
            )
        if self.embedding_backend["type"] == "openai_compatible":
            return maybe_build_openai_embedding(self.embed_model_name)
        device = resolve_torch_device(
            requested_device,
            min_cuda_free_gb=8.0,
        )
        if self.embedding_backend.get("query_task"):
            from llms.jina_embedding import JinaV3Embedding

            return JinaV3Embedding(
                self.embed_model_name, device=device, revision=self.model_identity["revision"], embed_batch_size=10,
            )
        model_kwargs = {}
        revision = self.model_identity["revision"]
        if revision:
            model_kwargs["revision"] = revision
        encoder = HuggingFaceEmbedding(
            model_name=self.embed_model_name,
            embed_batch_size=10,
            trust_remote_code=False,
            device=device,
            **model_kwargs,
        )
        require_bge_m3_cls_pooling(self.embed_model_name, encoder)
        return encoder

    def load_nodes(self):
        if not os.path.isdir(self.node_dir):
            raise FileNotFoundError(f"Retrieval index directory does not exist: {self.node_dir}")
        paths = sorted(path for path in Path(self.node_dir).iterdir() if path.is_file() and path.suffix.lower() == ".node")
        if not paths:
            raise ValueError(f"No retrieval nodes were found in {self.node_dir}")
        if len({path.stem.casefold() for path in paths}) != len(paths):
            raise ValueError(f"Multiple index files share a page identifier: {self.node_dir}")
        source_names = {}
        provenance = [self._validate_index_file(path, source_names=source_names) for path in paths]
        nodes = []
        if getattr(self, "vl_ret", False):
            vectors = []
            for path, entry in tqdm(zip(paths, provenance), total=len(paths), disable=len(paths) < 2, desc="Loading visual index"):
                page_nodes = nodefile2node(path, expected_sha256=entry["sha256"])
                if len(page_nodes) != 1 or not isinstance(page_nodes[0], ImageNode):
                    raise ValueError(f"A visual index file must contain exactly one image node: {path}")
                node = page_nodes[0]
                if _path_and_page(node)[1] != path.stem:
                    raise ValueError(f"Visual node page identifier does not match its index filename: {path}")
                vectors.append(self._visual_index_vector(node.embedding))
                node.embedding = None
                nodes.append(node)
            self.embedding_img = vectors
        else:
            embedding_size = None
            page_aligned = getattr(self, "page_aligned", False)
            with ThreadPoolExecutor(max_workers=min(10, len(paths))) as pool:
                batches = pool.map(lambda path, entry: nodefile2node(path, expected_sha256=entry["sha256"]), paths, provenance)
                for path, batch in tqdm(zip(paths, batches), total=len(paths), disable=len(paths) < 2):
                    for node in batch:
                        if page_aligned:
                            if not isinstance(node, TextNode) or isinstance(node, ImageNode) or _path_and_page(node)[1] != path.stem:
                                raise ValueError(f"Text node page identifier does not match its index filename: {path}")
                            if not node.embedding:
                                raise ValueError(f"Text index node is missing its stored embedding: {path}. Rebuild the index.")
                        if node.embedding:
                            vector = np.asarray(node.embedding)
                            if vector.ndim != 1 or not np.isfinite(vector).all():
                                raise ValueError(f"Text index embeddings must be finite vectors: {path}. Rebuild the index.")
                            if embedding_size is None:
                                embedding_size = vector.size
                            if embedding_size != vector.size:
                                raise ValueError(f"Text index embedding dimensions are inconsistent: {path}. Rebuild the index.")
                    nodes.extend(batch)
        if not nodes and not (getattr(self, "page_aligned", False) and not self.vl_ret):
            raise ValueError(f"Retrieval files in {self.node_dir} contain no nodes")
        files_verified = all(item["verified"] for item in provenance)
        checkpoint_verified = all(item["checkpoint_verified"] for item in provenance)
        self.index_provenance = {
            "model": self.embed_model_name,
            "model_identity": self.model_identity,
            "embedding_backend": self.embedding_backend,
            "node_count": len(nodes),
            "file_count": len(provenance),
            "files_sha256": canonical_hash(provenance),
            "verification": ("verified" if checkpoint_verified else "checkpoint_unverified") if files_verified else "legacy_unverified",
        }
        return nodes

    def _validate_index_file(self, path, *, source_names=None):
        output_hash = _sha256_file(path)
        result = {"name": os.path.basename(path), "sha256": output_hash, "manifest_sha256": None, "source_sha256": None, "verified": False, "checkpoint_verified": False}
        manifest_path = os.fspath(path) + ".manifest.json"
        if not os.path.isfile(manifest_path):
            if getattr(self, "page_aligned", False):
                source_stem, separator, page = Path(path).stem.rpartition("_")
                if separator and page.isascii() and page.isdigit():
                    render_manifest = Path(self.dataset_dir) / "img" / (source_stem + ".render.json")
                    if render_manifest.is_file():
                        raise ValueError(f"Missing index manifest for a rendered page; rebuild the index: {path}")
            return result
        manifest_bytes = Path(manifest_path).read_bytes()
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        if not isinstance(manifest, dict) or not isinstance(manifest.get("configuration"), dict):
            raise ValueError(f"Invalid index manifest: {manifest_path}")
        config = manifest["configuration"]
        indexed_model = config.get("embedding_model")
        identity = config.get("model_identity")
        if indexed_model != self.embed_model_name:
            indexed_path = Path(indexed_model).expanduser() if isinstance(indexed_model, str) and indexed_model else None
            requested_path = Path(self.embed_model_name).expanduser()
            if (
                indexed_path is None or not indexed_path.is_dir() or not requested_path.is_dir()
                or indexed_path.resolve() != requested_path.resolve()
            ):
                raise ValueError(f"Index embedding model does not match the requested model: {path}")
            if isinstance(identity, dict) and identity.get("model") == indexed_model:
                identity = {**identity, "model": self.embed_model_name}
        if "model_identity" in config and identity != self.model_identity:
            raise ValueError(f"Index model identity does not match the requested checkpoint: {path}")
        backend = config.get("embedding_backend")
        if backend is not None and backend != self.embedding_backend:
            raise ValueError(f"Index embedding backend does not match the requested backend. Rebuild the index: {path}")
        if manifest.get("output_sha256") != output_hash:
            raise ValueError(f"Index content no longer matches its manifest: {path}")
        prefix = config.get("input_prefix")
        suffix = config.get("input_suffix")
        if not isinstance(prefix, str) or not prefix or os.path.basename(prefix) != prefix or any(character in prefix for character in ("/", "\\", ":")) or prefix in {".", ".."}:
            raise ValueError(f"Invalid source directory in index manifest: {path}")
        if suffix not in {".txt", ".jpg", ".jpeg", ".png"}:
            raise ValueError(f"Invalid source suffix in index manifest: {path}")
        index_kind = getattr(self, "index_kind", None)
        if (index_kind == "text" and suffix != ".txt") or (index_kind == "visual" and suffix == ".txt"):
            raise ValueError(f"Index source format does not match the requested retrieval channel: {path}")
        if getattr(self, "page_aligned", False):
            expected_prefix = "img" if index_kind == "visual" else "ppocr"
            if prefix != expected_prefix:
                raise ValueError(f"Rebuild the page index from {expected_prefix}/. Its manifest names a different source: {path}")
            if index_kind == "text" and (
                config.get("chunk_size", 1024) != 1024 or config.get("chunk_overlap", 0) != 0
            ):
                raise ValueError(f"Rebuild the text index with 1,024-token chunks and zero overlap: {path}")
        source_name = config.get("input_file", os.path.splitext(os.path.basename(path))[0] + suffix)
        if not isinstance(source_name, str) or os.path.basename(source_name) != source_name or any(character in source_name for character in ("/", "\\", ":")) or os.path.splitext(source_name)[0] != os.path.splitext(os.path.basename(path))[0] or os.path.splitext(source_name)[1].lower() != suffix:
            raise ValueError(f"Invalid source filename in index manifest: {path}")
        source_directory = getattr(self, "source_directory", None) if prefix == "txt" else None
        source_directory = Path(source_directory or os.path.join(self.dataset_dir, prefix))
        source = source_directory / source_name
        if source_names is None:
            source_names = {}
        if source_directory not in source_names:
            source_names[source_directory] = {item.name for item in source_directory.iterdir() if item.is_file()} if source_directory.is_dir() else set()
        if source_name not in source_names[source_directory]:
            raise FileNotFoundError(f"Indexed source is missing; rebuild the index from the current corpus: {source}")
        source_hash = _sha256_file(source)
        if manifest.get("input_sha256") != source_hash:
            raise ValueError(f"Indexed source has changed; rebuild its retrieval nodes: {source}")
        local_config = os.path.join(os.path.expanduser(self.embed_model_name), "config.json")
        if os.path.isfile(local_config) and config.get("model_config_sha256") != _sha256_file(local_config):
            raise ValueError(f"The model configuration has changed since indexing: {path}")
        identity = identity or {}
        revision = identity.get("revision") or ""
        pinned = len(revision) == 40 and all(character in "0123456789abcdefABCDEF" for character in revision)
        checkpoint_pinned = bool(identity.get("local_tree_sha256") or pinned)
        if index_kind == "visual":
            local_model = Path(self.embed_model_name).expanduser()
            base_is_separate = not local_model.is_dir() or (local_model / "adapter_config.json").is_file()
            checkpoint_pinned = checkpoint_pinned and (not base_is_separate or bool(identity.get("base_revision")))
        result.update({
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "source_sha256": source_hash,
            "verified": True,
            "checkpoint_verified": bool(checkpoint_pinned and backend and backend.get("type") == "local"),
        })
        return result

    @staticmethod
    def _visual_index_vector(embedding):
        if embedding is None:
            raise ValueError("Visual index nodes must have embeddings")
        vector = np.asarray(embedding, dtype=np.float32)
        if vector.ndim != 1 or not vector.size or vector.size % 128 or not np.isfinite(vector).all():
            raise ValueError("Visual index vectors must be finite flattened sequences with dimension 128")
        return torch.from_numpy(vector.reshape(-1, 128))

    def _prepare_retriever(self):
        if self.vl_ret:
            if not getattr(self, "embedding_img", None):
                self.embedding_img = [self._visual_index_vector(node.embedding) for node in self.nodes]
            dtype = self.vector_embed_model.embed_model.dtype
            for index, vector in enumerate(self.embedding_img):
                self.embedding_img[index] = vector.to(device="cpu", dtype=dtype)
            return
        index = VectorStoreIndex(
            self.nodes,
            storage_context=StorageContext.from_defaults(),
            embed_model=self.vector_embed_model,
            show_progress=True,
            use_async=False,
            insert_batch_size=2048,
        )
        self.vector_index = index
        retriever = index.as_retriever(similarity_top_k=self.recall_num)
        self.query_engine = RetrieverQueryEngine.from_args(retriever, llm=MockLLM())

    def _retrieve_text_nodes(self, query_bundle, top_k):
        return self.vector_index.as_retriever(similarity_top_k=top_k).retrieve(query_bundle)

    def _retrieve_candidates(self, query, candidate_limit, collapse_to_pages):
        if candidate_limit is not None and (type(candidate_limit) is not int or candidate_limit < 1):
            raise ValueError("candidate_limit must be a positive integer")
        metadata = {
            "embed_model": self.embed_model_name,
            "requested_candidate_limit": candidate_limit,
            "retrieved_index_nodes": None,
            "unique_pages": None,
            "candidate_unit": "page" if collapse_to_pages else "index_node",
        }
        if not self.nodes:
            metadata.update(retrieved_index_nodes=0, unique_pages=0 if collapse_to_pages else None)
            return [], metadata
        if self.vl_ret:
            query_vector = self.vector_embed_model.embed_text(query)
            values = self.vector_embed_model.score(query_vector, self.embedding_img)
            if tuple(values.shape) != (1, len(self.nodes)):
                raise ValueError("Visual retrieval scores must match one query and all indexed pages")
            count = min(int(candidate_limit or self.recall_num), values.shape[1])
            indices = torch.argsort(values[0], descending=True, stable=True)
            indices = indices[:count]
            scores = values[0, indices]
            hits = []
            for index, score in zip(indices.tolist(), scores.tolist()):
                node = self.nodes[index].model_copy(update={"embedding": None})
                hits.append(NodeWithScore(node=node, score=float(score)))
            metadata.update({"retrieved_index_nodes": len(hits), "unique_pages": len(hits), "candidate_unit": "page"})
            return hits, metadata
        query_bundle = QueryBundle(query_str=query)
        if collapse_to_pages and candidate_limit is not None:
            target = max(1, int(candidate_limit))
            size = len(self.nodes)
            requested = min(size, max(self.recall_num, target))
            while True:
                raw = self._retrieve_text_nodes(query_bundle, requested)
                pages, summary = _collapse_nodes_to_pages(raw)
                if len(pages) >= target or requested >= size:
                    metadata.update(summary)
                    metadata["retrieval_nodes_requested"] = requested
                    metadata["candidate_unit"] = "unique_page"
                    return pages[:target], metadata
                requested = min(size, max(requested + 1, requested * 2))
        if candidate_limit is not None:
            raw = self._retrieve_text_nodes(query_bundle, candidate_limit)
        else:
            if self.query_engine is None:
                raise RuntimeError("Text query engine was not initialized")
            raw = self.query_engine.retrieve(query_bundle)
        if collapse_to_pages:
            pages, summary = _collapse_nodes_to_pages(raw)
            metadata.update(summary)
            metadata["candidate_unit"] = "unique_page"
            return pages, metadata
        metadata.update({"retrieved_index_nodes": len(raw), "unique_pages": None})
        return raw, metadata

    def search(
        self,
        query,
        return_ranked=False,
        *,
        candidate_limit=None,
        collapse_to_pages=False,
        return_raw=None,
        return_metadata=False,
    ):
        with self._retrieval_lock:
            hits, metadata = self._retrieve_candidates(query, candidate_limit, collapse_to_pages)
        ranked = list(hits)
        if self.gmm:
            hits = _gmm_filter(hits, self.input_gmm, self.max_output_gmm, self.min_output_gmm)[0]
        if self.return_raw if return_raw is None else return_raw:
            if return_metadata:
                return {"source_nodes": hits, "ranked_source_nodes": ranked, "metadata": metadata}
            return hits
        output = nodes2dict(hits)
        if return_metadata:
            output["metadata"] = metadata
        if return_ranked:
            output["ranked_source_nodes"] = nodes2dict(ranked)["source_nodes"]
        return output

class HybridSearchEngine:
    def __init__(
        self,
        dataset,
        node_dir_prefix_vl=None,
        node_dir_prefix_text=None,
        embed_model_name_vl="vidore/colqwen2-v1.0",
        embed_model_name_text="BAAI/bge-m3",
        topk=10,
        gmm=True,
        fusion_alpha=0.5,
        use_visual=True,
        use_text=True,
    ):
        if not use_visual and not use_text:
            raise ValueError("At least one retrieval channel must be enabled")
        if type(topk) is not int or topk < 1 or type(fusion_alpha) not in {int, float} or not math.isfinite(float(fusion_alpha)) or not 0 <= fusion_alpha <= 1:
            raise ValueError("topk must be positive and fusion_alpha must lie in [0, 1]")
        self.dataset = dataset
        self.dataset_dir = os.path.join("./data", dataset)
        self.img_dir = os.path.join(self.dataset_dir, "img")
        self.page_image_index = index_page_images(self.img_dir)
        self.ppocr_dir = os.path.join(self.dataset_dir, "ppocr")
        self.page_text_index = self._index_page_text(self.ppocr_dir)
        self.use_visual = use_visual
        self.use_text = use_text
        self.engine_vl = SearchEngine(
            dataset, node_dir_prefix_vl, embed_model_name_vl, index_kind="visual", page_aligned=True,
        ) if use_visual else None
        self.engine_text = SearchEngine(
            dataset, node_dir_prefix_text, embed_model_name_text, index_kind="text", page_aligned=True,
        ) if use_text else None
        self.index_provenance = {name: engine.index_provenance for name, engine in (("visual", self.engine_vl), ("text", self.engine_text)) if engine is not None}
        self.topk = topk
        self.gmm = gmm
        self.fusion_alpha = fusion_alpha
        self.initial_recall_pages = 100
        self.gmm_input_pages = 20
        self.gmm_min_pages = 5
        self.gmm_max_pages = 10

    @staticmethod
    def _node_fields(item):
        if hasattr(item, "node"):
            node = item.node
            score = item.score
            metadata = node.metadata or {}
            text = getattr(node, "text", "") or ""
            file_name = getattr(node, "image_path", None) or metadata.get("file_name") or metadata.get("filename") or metadata.get("file_path") or ""
        else:
            node = item.get("node", item)
            score = item.get("score")
            metadata = node.get("metadata", {})
            text = node.get("text", "") or ""
            file_name = node.get("image_path") or metadata.get("file_name") or metadata.get("filename") or metadata.get("file_path") or ""
        page_id = os.path.splitext(os.path.basename(str(file_name).replace("\\", "/")))[0]
        return page_id, file_name, float(score if score is not None else 0.0), text, metadata

    @staticmethod
    def _minmax(scores):
        if not scores:
            return {}
        values = np.asarray(list(scores.values()), dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Fusion scores must be finite")
        low, high = float(values.min()), float(values.max())
        if low == high:
            return {key: 1.0 for key in scores}
        return {key: (float(value) - low) / (high - low) for key, value in scores.items()}

    def _channel_outputs(self, query):
        output = {}
        details = {}
        for key, engine in (("visual", self.engine_vl), ("text", self.engine_text)):
            if engine is None:
                continue
            results = engine.search(
                query,
                candidate_limit=self.initial_recall_pages,
                collapse_to_pages=True,
                return_raw=True,
                return_metadata=True,
            )
            output[key] = results["source_nodes"]
            details[key] = results.get("metadata", {})
        return output, details

    def _filter_channels(self, output):
        filtered, details = {}, {}
        for key, records in output.items():
            if self.gmm:
                filtered[key], details[key] = _gmm_filter(
                    records,
                    self.gmm_input_pages,
                    self.gmm_max_pages,
                    self.gmm_min_pages,
                    0.5,
                )
            else:
                filtered[key], details[key] = list(records), None
        return filtered, details

    @staticmethod
    def _index_page_text(corpus_directory):
        directory = Path(corpus_directory)
        paths = {}
        for path in directory.iterdir() if directory.is_dir() else ():
            if path.suffix.lower() == ".txt" and path.is_file():
                if path.stem in paths:
                    raise ValueError(f"Multiple page text files share the identifier {path.stem!r} in {directory}")
                paths[path.stem] = path
        return paths

    def _page_text(self, page_id, retrieved_text, metadata):
        paths = getattr(self, "page_text_index", None)
        if paths is None:
            corpus_directory = getattr(self, "ppocr_dir", Path(self.img_dir).parent / "ppocr")
            paths = self._index_page_text(corpus_directory)
        path = paths.get(page_id)
        if path is not None and path.is_file():
            return path.read_text(encoding="utf-8-sig"), "page", path.name
        return retrieved_text, "retrieved_chunk" if retrieved_text else "unavailable", None

    def _gmm_summary(self, channels, details):
        return {
            "enabled": self.gmm,
            "input_pages_per_channel": self.gmm_input_pages if self.gmm else None,
            "n_components": 2 if self.gmm else None,
            "n_init": 1 if self.gmm else None,
            "random_state": 0 if self.gmm else None,
            "posterior_threshold": 0.5 if self.gmm else None,
            "minimum_retained": self.gmm_min_pages if self.gmm else None,
            "maximum_retained": self.gmm_max_pages if self.gmm else None,
            "channels": details,
        }

    def _weighted_result(self, filtered, channel_output, channel_metadata, filter_metadata, return_ranked):
        page_data = {}
        channel_scores = {"visual": {}, "text": {}}
        for channel, records in filtered.items():
            for record in records:
                page_id, filename, score, text, metadata = self._node_fields(record)
                if not page_id:
                    continue
                page = page_data.setdefault(page_id, {"image": "", "text": "", "matched_text_chunk": "", "metadata": {}})
                if channel == "visual" and str(filename).lower().endswith((".jpg", ".jpeg", ".png")):
                    page["image"] = filename
                if channel == "text":
                    page["matched_text_chunk"] = text
                page["text"] = page["text"] or text
                page["metadata"].update(metadata)
                channel_scores[channel][page_id] = max(channel_scores[channel].get(page_id, float("-inf")), score)
        scaled = {channel: self._minmax(scores) for channel, scores in channel_scores.items()}
        complete = []
        for page_id, page in page_data.items():
            image = resolve_page_image(page_id, self.img_dir, page["image"], page_index=getattr(self, "page_image_index", None))
            visual = scaled["visual"].get(page_id, 0.0)
            text = scaled["text"].get(page_id, 0.0)
            if self.use_visual and self.use_text:
                fused = self.fusion_alpha * text + (1 - self.fusion_alpha) * visual
            elif self.use_text:
                fused = text
            else:
                fused = visual
            metadata = dict(page["metadata"])
            metadata.update({
                "file_name": image,
                "page_id": page_id,
                "visual_score": channel_scores["visual"].get(page_id),
                "text_score": channel_scores["text"].get(page_id),
                "visual_score_normalized": visual,
                "text_score_normalized": text,
                "fusion_score": fused,
                "matched_text_chunk": page["matched_text_chunk"],
            })
            text, text_scope, text_source = self._page_text(page_id, page["text"], metadata)
            metadata.update({"text_scope": text_scope, "text_source": text_source})
            complete.append(NodeWithScore(node=ImageNode(image_path=image, text=text, metadata=metadata), score=fused))
        complete.sort(key=lambda item: (-float(item.score or 0), item.node.metadata.get("page_id", "")))
        retained = complete[:self.topk]
        result = nodes2dict(retained)
        result["metadata"] = {
            "hybrid_mode": "minmax_weighted_fusion",
            "active_channels": [name for name in ("visual", "text") if name in channel_output],
            "candidate_unit": "unique_page",
            "initial_recall_pages_per_channel": self.initial_recall_pages,
            "channel_retrieval": channel_metadata,
            "gmm": self._gmm_summary(filtered, filter_metadata),
            "gmm_retained_visual": len(filtered.get("visual", [])),
            "gmm_retained_text": len(filtered.get("text", [])),
            "fusion_alpha": self.fusion_alpha,
            "fused_candidates_before_topk": len(complete),
            "top_k": self.topk,
            "fusion_score_semantics": "single-channel normalized score" if len(channel_output) == 1 else "alpha*text+(1-alpha)*visual",
            "visual_score_function": "ColQwen2 native multi-vector MaxSim score" if self.use_visual else None,
        }
        if return_ranked:
            result["ranked_source_nodes"] = nodes2dict(complete)["source_nodes"]
        return result

    def search(self, query, return_ranked=False):
        raw, channel_metadata = self._channel_outputs(query)
        filtered, filter_metadata = self._filter_channels(raw)
        return self._weighted_result(filtered, raw, channel_metadata, filter_metadata, return_ranked)
