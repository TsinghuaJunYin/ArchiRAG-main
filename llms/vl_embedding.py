import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any, List, Optional

import torch
from llama_index.core.base.embeddings.base import Embedding
from llama_index.core.bridge.pydantic import Field
from llama_index.core.callbacks import CallbackManager
from llama_index.core.embeddings import MultiModalEmbedding
from PIL import Image

from utils.model_identity import embedding_revision, visual_base_revision


def _query_nvidia_smi_free_memory(device_count: int) -> Optional[List[int]]:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            text=True,
            timeout=3,
        )
        values = [int(row.split()[0]) * 1024**2 for row in completed.stdout.splitlines() if row.strip()]
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None
    return values if len(values) == device_count else None


def resolve_torch_device(device: Optional[str], *, min_cuda_free_gb: float) -> str:
    if min_cuda_free_gb < 0:
        raise ValueError("min_cuda_free_gb must be nonnegative")
    requested = str(device or os.getenv("ARCHIRAG_DEVICE") or "auto").strip().lower()
    if requested == "auto":
        if not torch.cuda.is_available():
            return "cpu"
        device_count = torch.cuda.device_count()
        memory = []
        for index in range(device_count):
            try:
                free, _ = torch.cuda.mem_get_info(index)
            except (RuntimeError, AssertionError):
                continue
            memory.append((int(free), index))
        if (
            device_count > 1
            and len(memory) == device_count
            and len({free for free, _ in memory}) == 1
            and not os.getenv("CUDA_VISIBLE_DEVICES")
        ):
            queried = _query_nvidia_smi_free_memory(device_count)
            if queried is not None:
                memory = [(free, index) for index, free in enumerate(queried)]
        if memory:
            free, index = max(memory, key=lambda pair: (pair[0], -pair[1]))
            if free >= min_cuda_free_gb * 1024**3:
                return f"cuda:{index}"
            print(
                f"[ArchiRAG] CUDA free memory is {free / 1024**3:.1f} GB, below the "
                f"{min_cuda_free_gb:.1f} GB model-load threshold; using CPU. "
                "Set ARCHIRAG_DEVICE=cuda to override."
            )
        return "cpu"
    try:
        parsed = torch.device(requested)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"Invalid Torch device: {requested!r}") from exc
    if parsed.type == "cuda":
        if not torch.cuda.is_available():
            print("[ArchiRAG] CUDA was requested but is unavailable; using CPU.")
            return "cpu"
        if parsed.index is not None and parsed.index >= torch.cuda.device_count():
            print(f"[ArchiRAG] Requested device {requested} is unavailable; using CPU.")
            return "cpu"
    return str(parsed)


def _single_device_map(device: str) -> dict:
    return {"": device}


def detect_vl_embedding_kind(model: str) -> Optional[str]:
    directory = Path(model).expanduser()
    if directory.is_dir():
        config = _read_local_model_config(directory) or {}
        for architecture in config.get("architectures") or []:
            if isinstance(architecture, str):
                kind = _visual_kind_from_name(architecture)
                if kind is not None:
                    return kind
        adapter_path = directory / "adapter_config.json"
        if adapter_path.is_file():
            with adapter_path.open(encoding="utf-8") as stream:
                adapter = json.load(stream)
            if not isinstance(adapter, dict):
                raise ValueError(f"Adapter configuration at {adapter_path} must be a JSON object")
            base = adapter.get("base_model_name_or_path")
            if isinstance(base, str):
                kind = _visual_kind_from_name(base)
                if kind is not None:
                    return kind
        return _visual_kind_from_name(directory.name)
    return _visual_kind_from_name(str(model))


def _visual_kind_from_name(name: str) -> Optional[str]:
    normalized = name.casefold()
    if "colqwen" in normalized:
        return "colqwen"
    if "colpali" in normalized:
        return "colpali"
    return None


def _read_local_model_config(model: str) -> Optional[dict]:
    path = Path(model).expanduser() / "config.json"
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Model configuration at {path} must be a JSON object")
    return config


class VL_Embedding(MultiModalEmbedding):
    model: str = Field(description="Local or hub identifier for a multi-vector retrieval model")
    api_key: Optional[str] = Field(default=None)
    dimensions: Optional[int] = Field(default=1024)
    timeout: Optional[float] = Field(default=None)
    mode: str = Field(default="text")
    device: str = Field(default="auto")
    show_progress: bool = Field(default=False)
    embed_model: Any = Field(default=None)
    processor: Any = Field(default=None)

    def __init__(
        self,
        model: str = "vidore/colqwen2-v1.0",
        dimensions: Optional[int] = 1024,
        timeout: Optional[int] = None,
        callback_manager: Optional[CallbackManager] = None,
        mode: str = "text",
        device: Optional[str] = None,
        min_cuda_free_gb: float = 16.0,
        revision: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        if mode not in {"text", "image"}:
            raise ValueError("mode must be 'text' or 'image'")
        super().__init__(
            model=model,
            dimensions=dimensions,
            timeout=timeout,
            callback_manager=callback_manager,
            **kwargs,
        )
        self.mode = mode
        self.device = resolve_torch_device(device, min_cuda_free_gb=min_cuda_free_gb)
        if revision is None and not Path(model).expanduser().is_dir():
            revision = embedding_revision("visual")
        kind = detect_vl_embedding_kind(model)
        if kind is None:
            raise ValueError(f"Unsupported visual retrieval model: {model}")
        local_config = _read_local_model_config(model) or {}
        if str(model).rstrip("/\\").casefold().endswith("-hf") or local_config.get("model_type") in {"colqwen2", "colpali"}:
            raise ValueError("Use the native colpali-engine checkpoint format, such as vidore/colqwen2-v1.0")
        from colpali_engine.models import ColPali, ColPaliProcessor, ColQwen2, ColQwen2Processor
        from transformers.utils import cached_file

        model_class, processor_class = (
            (ColQwen2, ColQwen2Processor) if kind == "colqwen" else (ColPali, ColPaliProcessor)
        )
        pretrained_kwargs = {}
        if revision:
            pretrained_kwargs["revision"] = revision
        model_kwargs = dict(
            torch_dtype=torch.float32 if torch.device(self.device).type == "cpu" else torch.bfloat16,
            device_map=_single_device_map(self.device),
        )
        base_revision = visual_base_revision()
        adapter_path = cached_file(model, "adapter_config.json", revision=revision, _raise_exceptions_for_missing_entries=False)
        if adapter_path is None:
            if base_revision:
                raise ValueError("ARCHIRAG_VISUAL_BASE_REVISION is only used with a visual adapter checkpoint")
            self.embed_model = model_class.from_pretrained(model, **model_kwargs, **pretrained_kwargs)
        else:
            with open(adapter_path, encoding="utf-8") as stream:
                adapter_config = json.load(stream)
            base = adapter_config.get("base_model_name_or_path") if isinstance(adapter_config, dict) else None
            if not isinstance(base, str) or not base.strip():
                raise ValueError("The visual adapter configuration must identify its base checkpoint")
            self.embed_model = model_class.from_pretrained(
                base, revision=base_revision or adapter_config.get("revision"), **model_kwargs
            )
            self.embed_model.load_adapter(model, device_map=model_kwargs["device_map"], **pretrained_kwargs)
        self.embed_model.eval()
        self.processor = processor_class.from_pretrained(model, **pretrained_kwargs)

    @classmethod
    def class_name(cls) -> str:
        return "VL_Embedding"

    @staticmethod
    def _batch(values):
        return [values] if isinstance(values, (str, os.PathLike, Image.Image)) else list(values)

    @staticmethod
    def _output_tensor(output):
        tensor = getattr(output, "embeddings", output)
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3:
            raise ValueError("Retrieval encoders must return a [batch, vectors, dimensions] tensor")
        if not torch.isfinite(tensor).all():
            raise ValueError("Retrieval embeddings contain non-finite values")
        return tensor

    def embed_img(self, img_path):
        images = []
        for item in self._batch(img_path):
            if isinstance(item, (str, os.PathLike)):
                with Image.open(item) as opened:
                    images.append(opened.convert("RGB"))
            else:
                images.append(item.convert("RGB"))
        if not images:
            return torch.empty((0, 0, 0), device=self.embed_model.device)
        batch = self.processor.process_images(images).to(self.embed_model.device)
        with torch.inference_mode():
            encoded = self._output_tensor(self.embed_model(**batch))
        if encoded.shape[0] != len(images):
            raise ValueError("Image encoder returned a different number of rows than its input batch")
        return encoded

    def embed_text(self, text):
        queries = self._batch(text)
        if not queries:
            return torch.empty((0, 0, 0), device=self.embed_model.device)
        batch = self.processor.process_queries(queries).to(self.embed_model.device)
        with torch.inference_mode():
            encoded = self._output_tensor(self.embed_model(**batch))
        if encoded.shape[0] != len(queries):
            raise ValueError("Query encoder returned a different number of rows than its input batch")
        return encoded

    def _get_query_embedding(self, query: str) -> Embedding:
        return self.embed_text(query)[0]

    def _get_text_embedding(self, text: str) -> Embedding:
        return self.embed_text(text)[0]

    def _get_text_embeddings(self, texts: List[str]) -> List[Embedding]:
        return list(self.embed_text(texts))

    async def _aget_query_embedding(self, query: str) -> Embedding:
        return self._get_query_embedding(query)

    async def _aget_text_embedding(self, text: str) -> Embedding:
        return self._get_text_embedding(text)

    def _get_image_embedding(self, img_file_path) -> Embedding:
        return self.embed_img(img_file_path)[0]

    async def _aget_image_embedding(self, img_file_path) -> Embedding:
        return self._get_image_embedding(img_file_path)

    def __call__(self, nodes, **kwargs):
        if not nodes:
            return nodes
        if self.mode == "image":
            vectors = self.embed_img([node.metadata["file_path"] for node in nodes])
        else:
            vectors = self.embed_text([node.text for node in nodes])
        if vectors.shape[0] != len(nodes):
            raise ValueError("Embedding batch size does not match node count")
        stored = vectors.detach().float().cpu().flatten(start_dim=1).tolist()
        for node, vector in zip(nodes, stored):
            node.embedding = vector
        return nodes

    def score(self, query_embeddings, page_embeddings):
        if detect_vl_embedding_kind(self.model) is None:
            raise ValueError(f"Unsupported visual retrieval model: {self.model}")
        if len(query_embeddings) == 0 or len(page_embeddings) == 0:
            raise ValueError("MaxSim requires at least one query and one page embedding")
        pages_by_length = defaultdict(list)
        for index, page in enumerate(page_embeddings):
            pages_by_length[len(page)].append(index)
        native_score = self.processor.score_multi_vector
        with torch.inference_mode():
            scores = torch.empty((len(query_embeddings), len(page_embeddings)), dtype=torch.float32)
            for indices in pages_by_length.values():
                pages = page_embeddings if len(pages_by_length) == 1 else [page_embeddings[index] for index in indices]
                batch = native_score(query_embeddings, pages, device=self.embed_model.device)
                if not isinstance(batch, torch.Tensor) or batch.ndim != 2 or not torch.isfinite(batch).all():
                    raise ValueError("Multi-vector scorer must return a finite two-dimensional score matrix")
                if tuple(batch.shape) != (len(query_embeddings), len(indices)):
                    raise ValueError("Multi-vector scores must preserve query and page batch dimensions")
                scores[:, indices] = batch.cpu()
        return scores
