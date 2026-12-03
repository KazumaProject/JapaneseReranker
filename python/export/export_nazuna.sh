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
MODEL_NAME="nazuna-${TIER}"

exec "${SCRIPT_DIR}/convert_to_gguf.sh" "${HF_MODEL_DIR}" "${OUTPUT_DIR}" "${MODEL_NAME}" "${OUTTYPE}"
