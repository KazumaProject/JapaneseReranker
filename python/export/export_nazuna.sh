#!/usr/bin/env bash
# Export a trained Nazuna (なずな) HF checkpoint to GGUF (f16, Q8_0, Q4_K_M).
#
# Usage:
#   ./python/export/export_nazuna.sh artifacts/hf_models/v6_xsmall artifacts/gguf xsmall
#   ./python/export/export_nazuna.sh artifacts/hf_models/v6_small artifacts/gguf small
#
# Produces:
#   <output_dir>/nazuna-<tier>-q8_0.gguf
#   <output_dir>/nazuna-<tier>-q4_k_m.gguf
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <hf_model_dir> <output_dir> [xsmall|small] [f16|f32]" >&2
  exit 1
fi

HF_MODEL_DIR="$1"
OUTPUT_DIR="$2"
TIER="${3:-xsmall}"
OUTTYPE="${4:-f16}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-${REPO_ROOT}/third_party/llama.cpp}"
LLAMA_CPP_BUILD_DIR="${LLAMA_CPP_BUILD_DIR:-${LLAMA_CPP_DIR}/build}"
CONVERT_SCRIPT="${LLAMA_CPP_DIR}/convert_hf_to_gguf.py"
QUANTIZE_BIN="${LLAMA_CPP_BUILD_DIR}/bin/llama-quantize"
[[ -x "${QUANTIZE_BIN}" ]] || QUANTIZE_BIN="${LLAMA_CPP_BUILD_DIR}/llama-quantize"
PY="${PYTHON_BIN:-${REPO_ROOT}/.venv/bin/python}"
[[ -x "${PY}" ]] || PY="python3"

MODEL_NAME="nazuna-${TIER}"
OUTTYPE_LOWER="$(echo "${OUTTYPE}" | tr '[:upper:]' '[:lower:]')"
mkdir -p "${OUTPUT_DIR}"
BASE_GGUF="${OUTPUT_DIR}/${MODEL_NAME}-${OUTTYPE_LOWER}.gguf"
Q8_GGUF="${OUTPUT_DIR}/${MODEL_NAME}-q8_0.gguf"
Q4_GGUF="${OUTPUT_DIR}/${MODEL_NAME}-q4_k_m.gguf"

echo "[1/3] Converting Nazuna (${TIER}) HF checkpoint -> ${BASE_GGUF}"
"${PY}" "${CONVERT_SCRIPT}" "${HF_MODEL_DIR}" --outfile "${BASE_GGUF}" --outtype "${OUTTYPE}" --model-name "Nazuna-${TIER}"

echo "[2/3] Patching SentencePiece Unigram (t5) tokenizer metadata (exact HF parity)"
PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" "${PY}" -c \
  "from python.export.verify_gguf import patch_gguf_tokenizer_metadata; patch_gguf_tokenizer_metadata('${BASE_GGUF}', special_tokens=None)"

echo "[3/3] Quantizing Nazuna (${TIER}) -> Q8_0 and Q4_K_M"
"${QUANTIZE_BIN}" "${BASE_GGUF}" "${Q8_GGUF}" Q8_0
"${QUANTIZE_BIN}" "${BASE_GGUF}" "${Q4_GGUF}" Q4_K_M
ls -lh "${BASE_GGUF}" "${Q8_GGUF}" "${Q4_GGUF}"
