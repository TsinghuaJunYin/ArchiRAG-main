# Third-party provenance and terms

## ArchiRAG code

Original code owned by the ArchiRAG authors is distributed under the [MIT License](LICENSE). The third-party components below remain subject to their applicable terms.

## ViDoRAG

ArchiRAG includes components adapted from ViDoRAG. The adaptations span `search_engine.py`, `ingestion.py`, `eval.py`, `llms/llm.py`, `llms/vl_embedding.py`, `scripts/ocr_triditional.py`, and `utils/overall_evaluator.py`, as well as supporting retrieval, prompt, and utility code. [Alibaba-NLP/ViDoRAG](https://github.com/Alibaba-NLP/ViDoRAG)

The adaptations are based on ViDoRAG revision [`2c1ec39`](https://github.com/Alibaba-NLP/ViDoRAG/tree/2c1ec39c5e3a04daa01f91545feaaa79512134bf).

## Model weights

Obtain model weights from their publishers under the applicable terms.

| Model | Publisher's stated license | Official source |
|---|---|---|
| BGE-M3 | MIT | [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) |
| Jina Embeddings v3 | CC BY-NC 4.0 | [jinaai/jina-embeddings-v3](https://huggingface.co/jinaai/jina-embeddings-v3) |
| ColQwen2-v1.0 | Qwen2-VL backbone Apache License 2.0; attached adapters MIT | [vidore/colqwen2-v1.0](https://huggingface.co/vidore/colqwen2-v1.0) |
| Qwen3.5-9B | Apache License 2.0 | [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) |

Model, tokenizer, processor, and dependency distributions retain their own license texts and notices. Preserve those materials when redistributing their files.

## Documents and annotations

The ArchInstruct-QA annotations are distributed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Architectural books, standards, codes, webpages, and their rendered images remain subject to their respective rights. Annotation records and source metadata do not grant redistribution rights for those source materials. Source documents, model weights, and generated retrieval indexes are separate from the application's source code.
