from __future__ import annotations

import math
from numbers import Real
from typing import Any, List, Optional

import requests
from llama_index.core.base.embeddings.base import BaseEmbedding, Embedding
from llama_index.core.bridge.pydantic import Field
from llama_index.core.callbacks import CallbackManager

from utils.run_metadata import loopback_http_host, safe_request_error


class OpenAICompatEmbedding(BaseEmbedding):
    base_url: str = Field(
        default="http://127.0.0.1:9997/v1",
        description="OpenAI-compatible base URL ending in /v1.",
        exclude=True,
        repr=False,
    )
    api_key: str = Field(
        default="EMPTY",
        description="Bearer token for the endpoint; many self-hosted servers ignore it.",
        exclude=True,
        repr=False,
    )
    model: str = Field(
        default="jina-embeddings-v3",
        description="Model name to send in the JSON payload.",
    )
    timeout: float = Field(default=120.0)
    batch_size: int = Field(
        default=16,
        description="Maximum number of inputs per HTTP call.",
    )

    @classmethod
    def class_name(cls) -> str:
        return "OpenAICompatEmbedding"

    def __init__(
        self,
        model: str = "jina-embeddings-v3",
        base_url: str = "http://127.0.0.1:9997/v1",
        api_key: str = "EMPTY",
        timeout: float = 120.0,
        batch_size: int = 16,
        embed_batch_size: int = 10,
        callback_manager: Optional[CallbackManager] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model_name=model,
            embed_batch_size=embed_batch_size,
            callback_manager=callback_manager,
            **kwargs,
        )
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.timeout = timeout
        self.batch_size = batch_size
        if batch_size < 1 or timeout <= 0:
            raise ValueError("Embedding batch_size and timeout must be positive")


    def _post(self, inputs: List[str]) -> List[List[float]]:
        url = f"{self.base_url.rstrip('/')}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": self.model, "input": inputs}
        loopback_host = loopback_http_host(url)
        options = {"proxies": {"no_proxy": loopback_host}} if loopback_host else {}
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout, **options)
            resp.raise_for_status()
            payload = resp.json()
        except requests.RequestException as error:
            raise ValueError(f"Embedding request failed ({safe_request_error(error)}). Check the endpoint and credentials.") from None
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list):
            raise ValueError("Embedding response must contain a data list")
        if any(not isinstance(item, dict) or type(item.get("index")) is not int for item in data):
            raise ValueError("Embedding response data entries must be objects with integer indices")
        data = sorted(data, key=lambda item: item["index"])
        if len(data) != len(inputs) or [item.get("index") for item in data] != list(range(len(inputs))):
            raise ValueError("Embedding response indices must match every input exactly once")
        embeddings = []
        dimensions = set()
        for item in data:
            vector = item.get("embedding")
            if not isinstance(vector, (list, tuple)) or not vector:
                raise ValueError("Embedding vectors must be non-empty lists")
            if any(isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) for value in vector):
                raise ValueError("Embedding vectors must contain only finite numbers")
            dimensions.add(len(vector))
            embeddings.append([float(value) for value in vector])
        if len(dimensions) > 1:
            raise ValueError("Embedding response vectors must have a consistent dimension")
        return embeddings

    def _embed_batched(self, inputs: List[str]) -> List[List[float]]:
        out: List[List[float]] = []
        for i in range(0, len(inputs), self.batch_size):
            chunk = inputs[i : i + self.batch_size]
            out.extend(self._post(chunk))
        return out


    def _get_query_embedding(self, query: str) -> Embedding:
        return self._post([query])[0]

    def _get_text_embedding(self, text: str) -> Embedding:
        return self._post([text])[0]

    def _get_text_embeddings(self, texts: List[str]) -> List[Embedding]:
        return self._embed_batched(texts)

    async def _aget_query_embedding(self, query: str) -> Embedding:
        return self._get_query_embedding(query)

    async def _aget_text_embedding(self, text: str) -> Embedding:
        return self._get_text_embedding(text)


def maybe_build_openai_embedding(
    embed_model_name: str,
    *,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Optional[OpenAICompatEmbedding]:
    import os as _os

    url = base_url or _os.getenv("ARCHIRAG_EMBED_OPENAI_BASE_URL")
    if not url:
        return None
    key = api_key or _os.getenv("ARCHIRAG_EMBED_OPENAI_API_KEY", "EMPTY")
    return OpenAICompatEmbedding(model=embed_model_name, base_url=url, api_key=key)
