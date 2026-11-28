from pathlib import Path

from huggingface_hub import snapshot_download
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.bridge.pydantic import PrivateAttr
from transformers import AutoModel

from utils.model_identity import JINA_V3_CODE_REVISION, JINA_V3_PASSAGE_TASK, JINA_V3_QUERY_TASK


class JinaV3Embedding(BaseEmbedding):
    _model = PrivateAttr()

    def __init__(self, model_name, *, device, revision, embed_batch_size):
        super().__init__(model_name=model_name, embed_batch_size=embed_batch_size)
        checkpoint = Path(model_name).expanduser()
        if not checkpoint.is_dir():
            checkpoint = snapshot_download(
                repo_id=model_name,
                revision=revision,
                allow_patterns=["config.json", "*.safetensors", "model.safetensors.index.json", "tokenizer*.json",
                                "special_tokens_map.json", "sentencepiece.bpe.model"],
            )
        self._model = AutoModel.from_pretrained(
            str(checkpoint), trust_remote_code=True, code_revision=JINA_V3_CODE_REVISION, use_safetensors=True,
            use_flash_attn=False,
        ).to(device).eval()

    def _encode(self, texts, task):
        return self._model.encode(
            texts, task=task, batch_size=self.embed_batch_size, normalize_embeddings=True, show_progress_bar=False,
        ).tolist()

    def _get_query_embedding(self, query):
        return self._encode([query], JINA_V3_QUERY_TASK)[0]

    async def _aget_query_embedding(self, query):
        return self._get_query_embedding(query)

    def _get_text_embedding(self, text):
        return self._get_text_embeddings([text])[0]

    def _get_text_embeddings(self, texts):
        return self._encode(texts, JINA_V3_PASSAGE_TASK)
