#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# shellcheck source=../../configs/llama_cpp.env
source "${REPO_ROOT}/configs/llama_cpp.env"

LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-${REPO_ROOT}/third_party/llama.cpp}"
LLAMA_CPP_BUILD_DIR="${LLAMA_CPP_BUILD_DIR:-${LLAMA_CPP_DIR}/build}"
LLAMA_CPP_METAL="${LLAMA_CPP_METAL:-OFF}"

if [[ ! -d "${LLAMA_CPP_DIR}/.git" ]]; then
  echo "[setup_llama_cpp] Cloning ${LLAMA_CPP_REPO} (${LLAMA_CPP_TAG} @ ${LLAMA_CPP_COMMIT}) -> ${LLAMA_CPP_DIR}"
  mkdir -p "$(dirname "${LLAMA_CPP_DIR}")"
  git init "${LLAMA_CPP_DIR}"
  git -C "${LLAMA_CPP_DIR}" remote add origin "${LLAMA_CPP_REPO}"
  git -C "${LLAMA_CPP_DIR}" fetch --depth 1 origin "${LLAMA_CPP_COMMIT}"
  git -C "${LLAMA_CPP_DIR}" checkout --detach FETCH_HEAD
else
  CURRENT_COMMIT="$(git -C "${LLAMA_CPP_DIR}" rev-parse HEAD)"
  echo "[setup_llama_cpp] Using existing llama.cpp at ${LLAMA_CPP_DIR} (HEAD=${CURRENT_COMMIT})"
fi

GENERATOR_ARGS=()
if command -v ninja >/dev/null 2>&1; then
  GENERATOR_ARGS=(-G Ninja)
fi

echo "[setup_llama_cpp] Configuring CMake (GGML_METAL=${LLAMA_CPP_METAL}) -> ${LLAMA_CPP_BUILD_DIR}"
cmake -S "${LLAMA_CPP_DIR}" -B "${LLAMA_CPP_BUILD_DIR}" \
  "${GENERATOR_ARGS[@]}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL="${LLAMA_CPP_METAL}" \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=OFF \
  -DLLAMA_CURL=OFF

NPROC="$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)"
echo "[setup_llama_cpp] Building llama-quantize, llama-tokenize and llama-imatrix with ${NPROC} jobs..."
cmake --build "${LLAMA_CPP_BUILD_DIR}" --target llama-quantize llama-tokenize llama-imatrix -j "${NPROC}"

echo "[setup_llama_cpp] Done:"
echo "  convert_hf_to_gguf.py : ${LLAMA_CPP_DIR}/convert_hf_to_gguf.py"
echo "  llama-quantize        : ${LLAMA_CPP_BUILD_DIR}/bin/llama-quantize"
echo "  llama-tokenize        : ${LLAMA_CPP_BUILD_DIR}/bin/llama-tokenize"
echo "  llama-imatrix         : ${LLAMA_CPP_BUILD_DIR}/bin/llama-imatrix"
