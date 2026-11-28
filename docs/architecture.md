# Page-centered evidence workflow

ArchiRAG links each source page to a rendered image, aligned OCR or PDF text, and source metadata. Text chunks are retrieval-index entries linked to their parent page. Page identity remains the unit for candidate aggregation, agent selection, and citation. Optional region annotations describe content within a page; they do not create independently retrieved corpus units.

## Retrieval and planning

The first retrieval round uses the original question. The text channel uses BGE-M3 cosine similarity. The visual channel uses ColQwen2-v1.0 with native multi-vector MaxSim scoring. Text ingestion uses a `SentenceSplitter` token budget of 1,024 with zero overlap. The text encoder receives the aligned page text. Filenames and source metadata are stored for attribution. An empty text file produces no retrieval chunks, and the corresponding page remains eligible for visual retrieval. Text results are aggregated by parent page using the highest chunk score. The text channel can request additional chunks to obtain up to 100 distinct pages. Both channels apply the same 100-page recall limit.

The visual index stores one multi-vector embedding per page. The scorer groups pages by vector count for native MaxSim, so the maximum for each query vector is taken over actual page vectors. It streams batches from host memory to the scoring device and ranks all pages before applying the recall limit.

Each channel fits a two-component GMM to its top 20 scores with `n_init=1` and `random_state=0`. Candidates are selected from the higher-mean component when their posterior probability is greater than 0.5. The retained range is 5–10 pages per channel when enough pages are available. If fewer than five pages pass the threshold, fitting fails, or scores are degenerate, the fallback keeps the five highest-ranked available pages. Lists with fewer than five pages retain only the available pages.

Retained text and visual scores are independently min–max normalized for the current query and fused with equal weights. A constant retained score list maps to 1; a page absent from a channel contributes 0 for that channel. The fusion coefficient multiplies the text score. The fused list contributes up to 10 pages per round. The accumulated pool deduplicates page IDs and holds at most 12 pages, ordered by the highest observed fused score, then the first retrieval round and page ID to break ties. Adjacent pages are not automatically appended.

After retrieval, the Planner sees the original question, candidate evidence, and previous retrieval events. A page excerpt comes from its matched text chunk when available and otherwise from its aligned page text. The Planner returns `reason`, `decision`, `search_query`, and `missing_information`. A continuation requires a non-empty refined query. A stop decision has an empty search query. Retrieval ends on a stop decision, the third retrieval round, or a full 12-page pool. The initial question counts as the first round, leaving up to two additional retrieval rounds at the default budget. The Planner accepts one JSON object and can retry up to three times after the first request. Exhausted attempts follow the bounded original-query fallback while retrieval budget remains.

The Planner receives excerpts for all pages in the current pool and the latest Top-K results. Each trajectory summary contains up to six candidate pages and uses the same excerpt length as the Planner. Each round also records the full fused ranking as page IDs and scores, alongside the IDs retained in the accumulated reading pool.

## Fixed-pool evidence reading

The candidate pool is fixed before evidence reading starts. The Surveyor and Inspector handle evidence within this pool, followed by one final Reviewer synthesis. For each selected page, the Inspector receives the complete page image and any valid annotated regions as additional views.

| Role | Input | Structured output |
|---|---|---|
| Surveyor | Original question and the fixed pool of numbered page images | `reason`, `summary`, and `choice` |
| Inspector | Original question and Surveyor-selected pages | `reason`, `answer`, and `reference` when sufficient; otherwise `reason`, `information`, and `choice` |
| Reviewer | Original question, Inspector assessment, and verified evidence blocks or retained reference images | `reason`, `answer`, and `reference` |

The Surveyor scans the fixed final pool once and selects a set of pages for inspection. It favors recall and may include partially relevant pages. The Inspector verifies the selected pages and their local evidence blocks. It can retain or reorder evidence within that selection when information is missing. The Reviewer receives only the evidence retained by the Inspector and its candidate answer or insufficiency assessment. If no evidence is retained, ArchiRAG returns a no-evidence response. Retries address invalid structured responses within a stage.

Image indices are zero-based within each stage's displayed image set. A numbered header above each montage tile identifies its contents. Tiles follow left-to-right, top-to-bottom order. Explicit mappings translate these local indices back to source-page identities after selection or reordering. Invalid JSON, fields, or image indices are retried with a finite limit. The evidence trace records the Inspector's retained pages and the Reviewer's numbered evidence views, including their source pages and region coordinates. The Reviewer prompt requests an empty citation list when the available pages cannot support an answer.

Place optional corpus-level region data in `data/<dataset>/vlmocr/<page_stem>.json`. Each entry in `objects` can provide a `type`, extracted `content`, and a `bounding_box` in `[y_min, x_min, y_max, x_max]` order on a 0–1000 scale. Prepare this data independently of the evaluation questions and their gold evidence. The basic OCR command produces page text only. The complete page is available when region data is absent or invalid. Montages preserve aspect ratio with padding, and every region keeps its parent page identity.

```json
{"objects":[{"type":"table","content":"Extracted table text","bounding_box":[100,120,520,900]}]}
```

## Model configuration

The default generation model is Qwen3.5-9B served through a local OpenAI-compatible vLLM endpoint. The reported server profile uses tensor parallelism 2, maximum model length 131,072, and maximum concurrent sequences 20. The context limit describes server capacity, not the number of tokens used by every request.

| Stage | Temperature | top-p | top-k | min-p | Presence penalty | Repetition penalty | Output limit | Thinking |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Planner | 0.7 | 0.8 | 20 | 0 | 1.5 | 1.0 | 2,048 | Off |
| Surveyor, Inspector, Reviewer | 1.0 | 0.95 | 20 | 0 | 1.5 | 1.0 | 32,768 | On |

Each stage sends its explicit decoding settings. A first request uses the configured seed, and each retry increments it to allow a new completion for that stage. Generation uses pretrained encoders and language models in inference mode, without task-specific training or fine-tuning.

## Records and evaluation

Results retain the original query ID, final answer, references, ranked retrieval page identifiers and scores, final candidate pool, planning history, and agent selections. The planning history records the evidence excerpts used to summarize candidate pages. Generation and judge timing are recorded separately. Request metadata preserves stage, decoding settings, generation seed, image hashes, reported token usage, and failures. Missing token usage remains unknown. Run manifests record inputs, prompts, configuration, package versions, and hardware metadata. Resume requires compatible configuration and dataset identity.

The automatic judge receives the question, reference answer, and generated answer. It returns an integer score from 1 to 10 followed by a brief justification. Scores of at least 8 count as passing. The GPT-5.4 Chat Completions profile sets temperature 0 and reasoning effort to `none`. Invalid outputs and failed calls are retried up to four times after the initial call. Terminal failures retain a missing score.

Lexical F1 applies the same deterministic normalization to prediction and reference. Chinese characters form individual units, while supported Latin, numerical, and unit-bearing spans remain intact. Precision and recall use multiset overlap. This computation does not perform synonym expansion, unit conversion, or numerical-equivalence mapping.

Evidence metrics use the annotated primary source page. Recall@K applies to the combined ranked retrieval list before reading-context selection; repeated pages retain their highest observed fused score, with the first retrieval round and page ID breaking ties. Final-pool Recall checks the pool actually passed to evidence reading. Citation metrics compare unique emitted page references with the primary annotation and average query-level precision and recall; an empty citation list has zero precision and recall. Additional valid but unannotated pages are non-matches under that annotation-relative metric. These quantities are separate from judge scores and lexical F1.

The batch summary records scoring coverage for each evidence metric in `evidence_scored`. A recorded empty ranking, pool, or citation list scores zero. The query-level mean is available when every query has a primary evidence page and the required metric input.

## Execution and data

Render the documents, extract text, and build the indexes before running queries. Local processing requires the dependencies, model weights, and tokenizer resources to be available. Query-time execution loads the prepared collection and runs retrieval, planning, and evidence reading. The single-question interface needs no reference answer or judge service. Batch evaluation additionally needs aligned QA records and an independently configured judge endpoint.

The annotations contain questions, reference answers, and evidence metadata. Source documents and derived page images must be obtained and processed under their applicable terms. Matching document editions, physical page positions, and source identifiers is necessary for citation resolution.

