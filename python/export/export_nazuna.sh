#!/usr/bin/env bash
# Export a trained Nazuna (なずな) HF checkpoint to GGUF (f16, Q8_0, Q4_K_M).
#
# Usage:
#   ./python/export/export_nazuna.sh artifacts/hf_models/v6_xsmall artifacts/gguf xsmall
#   ./python/export/export_nazuna.sh artifacts/hf_models/v6_small artifacts/gguf small
#
# Optional: IMATRIX_CORPUS=<txt> to generate an importance matrix or
# IMATRIX_FILE=<file> to reuse one.
# USE_V3_MIXED_Q6=1 selects Nazuna v3 QAT-matched Q4_K_M + Q6_K overrides
# (ffn_down, attn_v, output, token_embd). USE_MIXED_HEAD_Q8=0 restores legacy Q4.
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

IMATRIX_BIN="${LLAMA_CPP_BUILD_DIR}/bin/llama-imatrix"
[[ -x "${IMATRIX_BIN}" ]] || IMATRIX_BIN="${LLAMA_CPP_BUILD_DIR}/llama-imatrix"
USE_MIXED_HEAD_Q8="${USE_MIXED_HEAD_Q8:-1}"
USE_V3_MIXED_Q6="${USE_V3_MIXED_Q6:-0}"
EXPORT_Q4_0="${EXPORT_Q4_0:-0}"
EXPORT_Q6_K="${EXPORT_Q6_K:-0}"
if [[ -n "${IMATRIX_CORPUS:-}" && -n "${IMATRIX_FILE:-}" ]]; then
  echo "Specify either IMATRIX_CORPUS or IMATRIX_FILE" >&2
  exit 1
fi

echo "[1/3] Converting Nazuna (${TIER}) HF checkpoint -> ${BASE_GGUF}"
"${PY}" "${CONVERT_SCRIPT}" "${HF_MODEL_DIR}" --outfile "${BASE_GGUF}" --outtype "${OUTTYPE}" --model-name "Nazuna-${TIER}"

echo "[2/3] Patching SentencePiece Unigram (t5) tokenizer metadata (exact HF parity)"
PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" "${PY}" -c \
  'import sys; from python.export.verify_gguf import patch_gguf_tokenizer_metadata; patch_gguf_tokenizer_metadata(sys.argv[1], special_tokens=None)' "${BASE_GGUF}"

echo "[3/3] Quantizing Nazuna (${TIER}) -> Q8_0 and Q4_K_M"
"${QUANTIZE_BIN}" "${BASE_GGUF}" "${Q8_GGUF}" Q8_0
if [[ -n "${IMATRIX_CORPUS:-}" ]]; then
  IMATRIX_FILE="${OUTPUT_DIR}/${MODEL_NAME}.imatrix"
  "${IMATRIX_BIN}" -m "${BASE_GGUF}" -f "${IMATRIX_CORPUS}" -o "${IMATRIX_FILE}" --chunks 64 -c 192
fi
q4_cmd=("${QUANTIZE_BIN}")
if [[ -n "${IMATRIX_FILE:-}" ]]; then
  [[ -s "${IMATRIX_FILE}" ]] || { echo "Missing imatrix: ${IMATRIX_FILE}" >&2; exit 1; }
  q4_cmd+=(--imatrix "${IMATRIX_FILE}")
fi
if [[ "${USE_V3_MIXED_Q6}" == 1 ]]; then
  q4_cmd+=(
    --tensor-type '\.ffn_down\.weight=q6_k'
    --tensor-type '\.attn_v\.weight=q6_k'
    --output-tensor-type Q6_K
    --token-embedding-type Q6_K
  )
elif [[ "${USE_MIXED_HEAD_Q8}" == 1 ]]; then
  q4_cmd+=(--output-tensor-type Q8_0 --token-embedding-type Q8_0)
fi
"${q4_cmd[@]}" "${BASE_GGUF}" "${Q4_GGUF}" Q4_K_M
OUT_LIST=("${BASE_GGUF}" "${Q8_GGUF}" "${Q4_GGUF}")
if [[ "${EXPORT_Q4_0}" == 1 ]]; then
  Q4_0_GGUF="${OUTPUT_DIR}/${MODEL_NAME}-q4_0.gguf"
  q40_cmd=("${QUANTIZE_BIN}")
  [[ -n "${IMATRIX_FILE:-}" ]] && q40_cmd+=(--imatrix "${IMATRIX_FILE}")
  "${q40_cmd[@]}" "${BASE_GGUF}" "${Q4_0_GGUF}" Q4_0
  OUT_LIST+=("${Q4_0_GGUF}")
fi
if [[ "${EXPORT_Q6_K}" == 1 ]]; then
  Q6_K_GGUF="${OUTPUT_DIR}/${MODEL_NAME}-q6_k.gguf"
  q6k_cmd=("${QUANTIZE_BIN}")
  [[ -n "${IMATRIX_FILE:-}" ]] && q6k_cmd+=(--imatrix "${IMATRIX_FILE}")
  "${q6k_cmd[@]}" "${BASE_GGUF}" "${Q6_K_GGUF}" Q6_K
  OUT_LIST+=("${Q6_K_GGUF}")
fi
ls -lh "${OUT_LIST[@]}"
