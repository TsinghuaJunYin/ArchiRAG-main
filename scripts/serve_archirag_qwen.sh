set -euo pipefail
MODEL_PATH="${ARCHIRAG_MODEL_PATH:-Qwen/Qwen3.5-9B}"
SERVED_MODEL="${ARCHIRAG_SERVED_MODEL:-Qwen3.5-9B}"
HOST="${ARCHIRAG_HOST:-127.0.0.1}"
PORT="${ARCHIRAG_PORT:-8000}"
VLLM_VERSION="$(python -c 'from importlib.metadata import version; print(version("vllm"))' 2>/dev/null || true)"
if [[ "$VLLM_VERSION" != "0.17.0" ]]; then
  echo "Expected vLLM 0.17.0; found ${VLLM_VERSION:-not installed}. Install requirements-vllm.txt in the serving environment." >&2
  exit 1
fi
revision_args=()
if [[ -n "${ARCHIRAG_GENERATION_MODEL_REVISION:-}" ]]; then
  revision_args=(--revision "$ARCHIRAG_GENERATION_MODEL_REVISION" --tokenizer-revision "$ARCHIRAG_GENERATION_MODEL_REVISION")
fi
exec vllm serve "$MODEL_PATH" --served-model-name "$SERVED_MODEL" \
  --tensor-parallel-size 2 --max-model-len 131072 --max-num-seqs 20 \
  --limit-mm-per-prompt '{"image":1,"video":0}' --reasoning-parser qwen3 \
  --generation-config vllm --host "$HOST" --port "$PORT" "${revision_args[@]}"
