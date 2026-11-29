#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <hf_model_dir> <output_dir> [model_name] [f16|f32]" >&2
  exit 1
fi

HF_MODEL_DIR="$1"
OUTPUT_DIR="$2"
MODEL_NAME="${3:-$(basename "${HF_MODEL_DIR}")}"
OUTTYPE="${4:-f16}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-${REPO_ROOT}/third_party/llama.cpp}"
LLAMA_CPP_BUILD_DIR="${LLAMA_CPP_BUILD_DIR:-${LLAMA_CPP_DIR}/build}"
CONVERT_SCRIPT="${LLAMA_CPP_DIR}/convert_hf_to_gguf.py"

if [[ -x "${LLAMA_CPP_BUILD_DIR}/bin/llama-quantize" ]]; then
  QUANTIZE_BIN="${LLAMA_CPP_BUILD_DIR}/bin/llama-quantize"
elif [[ -x "${LLAMA_CPP_BUILD_DIR}/llama-quantize" ]]; then
  QUANTIZE_BIN="${LLAMA_CPP_BUILD_DIR}/llama-quantize"
else
  QUANTIZE_BIN="${LLAMA_CPP_BUILD_DIR}/bin/llama-quantize"
fi

if [[ -x "${LLAMA_CPP_BUILD_DIR}/bin/llama-tokenize" ]]; then
  TOKENIZE_BIN="${LLAMA_CPP_BUILD_DIR}/bin/llama-tokenize"
elif [[ -x "${LLAMA_CPP_BUILD_DIR}/llama-tokenize" ]]; then
  TOKENIZE_BIN="${LLAMA_CPP_BUILD_DIR}/llama-tokenize"
else
  TOKENIZE_BIN=""
fi

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PY="${PYTHON_BIN}"
elif [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  PY="${REPO_ROOT}/.venv/bin/python"
else
  PY="python3"
fi

if [[ ! -d "${HF_MODEL_DIR}" ]]; then
  echo "[convert_to_gguf] ERROR: HF model directory not found: ${HF_MODEL_DIR}" >&2
  exit 1
fi

if [[ ! -f "${CONVERT_SCRIPT}" ]]; then
  echo "[convert_to_gguf] ERROR: convert_hf_to_gguf.py not found at ${CONVERT_SCRIPT}" >&2
  echo "  Run ./python/export/setup_llama_cpp.sh or set LLAMA_CPP_DIR." >&2
  exit 1
fi

if [[ ! -x "${QUANTIZE_BIN}" ]]; then
  echo "[convert_to_gguf] ERROR: llama-quantize not found at ${QUANTIZE_BIN}" >&2
  echo "  Run ./python/export/setup_llama_cpp.sh or set LLAMA_CPP_DIR." >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"

OUTTYPE_LOWER="$(echo "${OUTTYPE}" | tr '[:upper:]' '[:lower:]')"
BASE_GGUF="${OUTPUT_DIR}/${MODEL_NAME}-${OUTTYPE_LOWER}.gguf"
Q8_GGUF="${OUTPUT_DIR}/${MODEL_NAME}-q8_0.gguf"
Q4_GGUF="${OUTPUT_DIR}/${MODEL_NAME}-q4_k_m.gguf"

echo "[1/4] Converting HF checkpoint -> ${BASE_GGUF} (outtype=${OUTTYPE})"
"${PY}" "${CONVERT_SCRIPT}" "${HF_MODEL_DIR}" --outfile "${BASE_GGUF}" --outtype "${OUTTYPE}"

echo "[2/4] Patching FIM special token types & SentencePiece metadata"
PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" "${PY}" -m python.export.verify_gguf --patch "${BASE_GGUF}"

echo "[3/4] Quantizing -> Q8_0 and Q4_K_M"
"${QUANTIZE_BIN}" "${BASE_GGUF}" "${Q8_GGUF}" Q8_0
"${QUANTIZE_BIN}" "${BASE_GGUF}" "${Q4_GGUF}" Q4_K_M

echo "[4/4] Verifying GGUF metadata and special tokens"
VERIFY_ARGS=(--hf-dir "${HF_MODEL_DIR}" --gguf "${BASE_GGUF}" "${Q8_GGUF}" "${Q4_GGUF}")
if [[ -n "${TOKENIZE_BIN}" ]]; then
  VERIFY_ARGS+=(--check-tokenize --llama-cpp-dir "${LLAMA_CPP_DIR}")
fi
PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" "${PY}" -m python.export.verify_gguf "${VERIFY_ARGS[@]}"

echo ""
echo "=== GGUF Size Report ==="
"${PY}" - "${BASE_GGUF}" "${Q8_GGUF}" "${Q4_GGUF}" <<'PYEOF'
import sys
from pathlib import Path

paths = [Path(p) for p in sys.argv[1:]]
base_size = paths[0].stat().st_size
print(f"{'File':<36} {'Size (MiB)':>12} {'Bytes':>14} {'Ratio':>8}")
print("-" * 74)
for p in paths:
    sz = p.stat().st_size
    mib = sz / (1024 * 1024)
    ratio = (sz / base_size) * 100.0 if base_size > 0 else 0.0
    print(f"{p.name:<36} {mib:>12.2f} {sz:>14,d} {ratio:>7.1f}%")
PYEOF
