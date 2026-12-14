# ArchiRAG

ArchiRAG answers questions over architectural documents using page-level text and image retrieval, bounded retrieval planning, and evidence reading with page citations.
 
## ArchInstruct-QA data release

The ArchInstruct-QA benchmark contains 9,654 question–answer pairs. We provide some selected Chinese-language annotations in the [PDF evaluation query file](data/archinstruct_qa/rag_dataset.json) and the [category 08 housing and real-estate webpage annotations](data/archinstruct_qa/08_housing_price_real_estate_market.json). The [dataset guide](data/archinstruct_qa/README.md) describes the record format and how to identify the supporting sources.

See [third-party provenance and terms](NOTICE.md) for code attribution and the applicable terms for models and data.

The [architecture guide](docs/architecture.md) describes the retrieval workflow, model settings, and evaluation outputs.


![Research challenge](assets/01.png)
*Research challenge of evidence-grounded architectural question answering over visually rich document collections.*

![Research workflow](assets/02.png)
*Overview of ArchInstruct-QA construction, ArchiRAG retrieval and reasoning, and experimental evaluation.*

![Dataset construction](assets/03.png)
*Construction pipeline of the ArchInstruct-QA dataset.*

![Question counts by knowledge category](assets/04.png)
*Question distribution by knowledge category in the full ArchInstruct-QA benchmark.*

![ArchiRAG framework](assets/05.png)
*The ArchiRAG framework.*

![Role-specific reasoning workflow](assets/06.png)
*Role-specific multi-agent reasoning workflow in ArchiRAG.*

## Install

Run the setup commands from a repository checkout or an extracted source distribution. The source distribution includes the guides, setup files, and annotations. For a wheel installation, install the wheel with pip and use the source distribution from the same release for these files.

Use Python 3.10–3.12. From this directory, run `uv sync --locked`. In the examples, use `uv run --locked python` for commands in that environment. You can also run `python -m pip install -e .` in an active virtual environment and use its `python`. OCR and model serving use separate environments.

To check the annotation files before preparing a collection, run the schema and source-map validation in the [dataset guide](data/archinstruct_qa/README.md#verify-source-files).

For a CUDA 11.8 retrieval environment installed with pip, install `requirements-gpu-cu118.txt` after installing the project. Run `python -c "import torch; print(torch.cuda.is_available())"` to check device access. The reported generation server used two A100 80 GB GPUs. The retrieval and generation processes can run on separate hosts.

Set `LLAMA_INDEX_CACHE_DIR` to a writable directory if your environment restricts access to the default model cache.

Install Poppler and make `pdfinfo` and `pdftoppm` available on `PATH` to render PDFs.

## Prepare a collection

Use `my_corpus` as the directory name in these examples. Put PDFs you have access to in `data/my_corpus/pdf/`. Each input filename must have a unique stem. PDF rendering creates `img/<source_stem>_<physical_page>.jpg` with one-based physical page numbers.

```bash
python -m scripts.pdf2images --dataset my_corpus
```

If you already have aligned PDF text, place one UTF-8 file per image under `ppocr/` with the same exact stem. To extract text with PaddleOCR, create a separate environment. For a CUDA 11.8 setup, install the GPU dependencies and select the GPU backend. Use `--device_id` to select a GPU visible to PaddlePaddle.

```bash
python -m venv .venv-ocr
.venv-ocr/bin/python -m pip install -r requirements-ocr-gpu-cu118.txt
.venv-ocr/bin/python -m scripts.ocr_triditional --dataset my_corpus --backend gpu
```

For CPU OCR, install `requirements-ocr.txt` in its own environment and pass `--backend cpu`. On Windows, use `.venv-ocr\Scripts\python.exe` in place of `.venv-ocr/bin/python`.

PaddleOCR downloads its default model weights on first use. Use `--lang en` for an English collection. For a mixed collection, save a JSON file with one language entry per source, such as `{"manual.pdf":"en","design-guide.pdf":"ch"}`, and pass `--language_map languages.json`. For local PaddleOCR 3 weights, supply the detection and recognition model directories, each containing `inference.yml`. Add `--cls_model_dir` to use a local text-line orientation model. For different local weights per language, pass `--model_profiles` with a JSON file containing the per-language paths.

For an environment with a read-only home directory, set `PADDLE_PDX_CACHE_HOME` to a writable location before running OCR. 

Build both indexes in the project environment. The native `vidore/colqwen2-v1.0` adapter loads the base checkpoint specified in its configuration. To pin a run, set `ARCHIRAG_TEXT_EMBED_REVISION`, `ARCHIRAG_VISUAL_EMBED_REVISION`, and `ARCHIRAG_VISUAL_BASE_REVISION` to the respective Hub commit IDs before both indexing and inference. The two visual variables select the adapter and its base independently. Rebuild an index after changing its encoder or checkpoint.

Keep the case of each page stem consistent across images, text, indexes, and annotations. For a page with no OCR text, create an empty `.txt` file with the matching stem so the page remains searchable by image. Pages with usable text also contribute to text retrieval. See the [region annotation format](docs/architecture.md#fixed-pool-evidence-reading).

```bash
python -m ingestion --datasets my_corpus --input_prefix ppocr --output_prefix bge_ingestion --embed_model_name BAAI/bge-m3
python -m ingestion --datasets my_corpus --input_prefix img --output_prefix colqwen_ingestion --embed_model_name vidore/colqwen2-v1.0
```

For the bundled PDF annotations, [verify the mapped PDF editions](data/archinstruct_qa/README.md#verify-source-files) and use `archinstruct_qa` as the dataset name throughout. Keep the render manifests with the page images. Preflight checks rendered pages against the mapped editions and checks image–text alignment when OCR sidecars are present.

Build the indexes from the same collection used for retrieval. Keep the render, OCR, and index manifests with their outputs. After replacing a PDF, verify the edition, render it again, refresh the aligned text and any region annotations, and rerun both indexing commands. Both indexing and multimodal retrieval load their encoders locally.

When building indexes with local checkpoints, reuse the same model paths at inference. The ColQwen2 checkpoint directory must include the native configuration and processor files. `scripts.ask` accepts `--embed-model-name-text` and `--embed-model-name-vl`. The batch evaluator and experiment suite accept `--embed_model_name_text` and `--embed_model_name_vl`.

## Ask a question

To serve Qwen3.5-9B locally, run `python -m pip install -r requirements-vllm.txt` in a separate Linux environment and start `bash scripts/serve_archirag_qwen.sh`. The launcher uses two GPUs and serves `Qwen3.5-9B` at `http://127.0.0.1:8000/v1` by default. Each evidence-reading request sends one montage image. For access from another host, use a tunnel to the loopback address or an authenticated TLS proxy on a trusted network. vLLM reads `VLLM_API_KEY` on the server. Set `ARCHIRAG_OPENAI_BASE_URL` and `ARCHIRAG_OPENAI_API_KEY` on the client. Use `EMPTY` for the default unauthenticated loopback endpoint.

```bash
python -m scripts.ask --dataset my_corpus --question "Which page states the design requirement?"
```

Use `--model` for a different served alias. The default Qwen request profile sends the paper's stage-specific settings. The `--request-profile openai` option sends standard completion fields for other compatible endpoints. Use the Qwen profile for the reported decoding settings. Set `ARCHIRAG_GENERATION_MODEL_REVISION` before launching vLLM to select a specific checkpoint and tokenizer revision. For a separate client environment, set the same revision there to include it in the run manifest.

## Evaluate a query file

Place the query JSON inside the dataset directory. Run the schema and asset check before inference.

For a subset of the bundled annotations, save the selected records under a separate query filename in the same dataset directory. Keep their UIDs and physical page positions. Preflight uses the dataset's source map to check those records and their rendered pages.

For a new collection, the query file can be a JSON list. A minimal record for a rendered page named `manual_1.jpg` looks like this.

```json
[{"uid":"q1","query":"What does the manual specify?","reference_answer":"The reference answer.","meta_info":{"file_name":"manual.pdf","reference_page":[1]}}]
```

```bash
python -m scripts.preflight --dataset my_corpus --query_file rag_dataset.json
```

Set the judge endpoint and credentials separately from the generation endpoint. The commands below use a generation server on port `8000` and an already configured judge service on port `8001`. Set `ARCHIRAG_JUDGE_BASE_URL` and `ARCHIRAG_JUDGE_API_KEY` for the judge provider in use. Use `EMPTY` for an unauthenticated endpoint. In PowerShell, set the same variables with `$env:VARIABLE_NAME = "value"`.

```bash
export ARCHIRAG_OPENAI_BASE_URL="http://127.0.0.1:8000/v1"
export ARCHIRAG_OPENAI_API_KEY="EMPTY"
export ARCHIRAG_JUDGE_BASE_URL="http://127.0.0.1:8001/v1"
export ARCHIRAG_JUDGE_API_KEY="EMPTY"
python -m eval --dataset my_corpus --query_file rag_dataset.json --experiment_type archirag --run_id run1
```

Results, the run manifest, and the retrieval and evidence traces are written under `data/my_corpus/results/`. Resume a compatible run using the same run ID. Use a new ID when changing the code, environment, settings, or inputs. The judge defaults to `gpt-5.4` at temperature 0, with scores from 1 to 10 and a passing threshold of 8. Use a Chat Completions endpoint that supports the requested model and temperature. After a judge endpoint error is resolved, resume to score the saved answers. Set `--judge_request_profile` to override the inferred request profile.

For failed answer generation, check the run's `*_failures.json` for the affected query IDs, stages, and any available model-call metadata. Completed answers are retained when the same run resumes.

To run the full method, four ablations, and the no-retrieval control on one prepared query file, use `python -m scripts.run_archirag_suite --dataset my_corpus --query_file rag_dataset.json`. The suite increments the base `--seed` by one for each run ID. The `no_visual` ablation removes the visual retrieval channel and still reads the selected page images. The `no_retrieval` control supplies no document evidence to the generator.

`no_gmm` fuses the initial channel lists without adaptive filtering. `no_multi_hop` runs one retrieval round. `no_agent_roles` makes one role-neutral generation call over the final page pool. Response time measures query-time retrieval and answer generation. Evaluation records judge time separately.

## Run text-only question answering

Supply a directory of UTF-8 `.txt` files and a CSV with a `question` column. For evaluation, prepare a reference CSV with `question` and `answer` columns. Include a unique `uid` in both inputs when a question appears more than once. Set the generation and judge endpoint variables as above. The text CLI carries query IDs into its predictions and records generation time in seconds. It builds a separate text index under `data/text_corpus/` by default.

```bash
python -m scripts.text_rag_cli --txt_dir ./text_corpus --question_csv questions.csv --output_csv predictions.csv --generate_llm Qwen3.5-9B --request_profile qwen
python -m scripts.text_rag_eval --pred_csv predictions.csv --gold_csv references.csv --out_json scores.json --summary_json summary.json
```

The text workflow uses BGE-M3 by default. Use `--embed_model_name jinaai/jina-embeddings-v3` for Jina Embeddings v3. A local Jina run uses the model's retrieval query and passage tasks with its standard PyTorch attention implementation. The resulting CSV has a run manifest alongside it.

The text workflow ranks chunks by retrieval score. It considers up to 10 per iterative round, keeps up to 12 distinct chunks, and supplies up to 12,000 characters to the final answer prompt. It can refine the query while room remains in the pool, up to three rounds including the initial search. Use `--max_hops 1` to select chunks for the pool from a single search. After correcting a judge endpoint error, rerun the text evaluator with `--overwrite`.

For repeated text evaluations, use a separate prediction CSV and score JSON for each run. Pass `--seed 0`, `--seed 1`, and `--seed 2` to the three prediction runs while keeping query IDs, reference answers, source collections, and encoder revisions fixed. A local Jina v3 checkpoint also uses Jina's revision-pinned model implementation. An offline environment needs both the checkpoint and the corresponding implementation in its Hugging Face cache.



