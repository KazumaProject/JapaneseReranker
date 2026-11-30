#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

KOTLIN_REPO="${KOTLIN_CONVERTER_DIR:-${ROOT_DIR}/third_party/kotlin-kana-kanji-converter}"
LIB_DIR="${KOTLIN_REPO}/build/install/kana-kanji-converter/lib"
ARCHIVE_PATH="${KOTLIN_DICT_ARCHIVE:-${KOTLIN_REPO}/release_zips/japanese_keyboard_dictionary_assets.zip}"
CATEGORY="${KOTLIN_DICT_CATEGORY:-all}"
THREADS="${KOTLIN_BATCH_THREADS:-6}"
CLASSES_DIR="${ROOT_DIR}/artifacts/kotlin_batch_classes"
JAVA_SRC="${SCRIPT_DIR}/KotlinBatchConverter.java"

if [ ! -d "${LIB_DIR}" ]; then
  echo "ERROR: Built kotlin-kana-kanji-converter lib dir not found: ${LIB_DIR}" >&2
  echo "Run: (cd ${KOTLIN_REPO} && ./gradlew --no-daemon installDist)" >&2
  exit 1
fi

if [ ! -f "${ARCHIVE_PATH}" ]; then
  echo "ERROR: Dictionary archive ZIP not found: ${ARCHIVE_PATH}" >&2
  exit 1
fi

mkdir -p "${CLASSES_DIR}"
if [ ! -f "${CLASSES_DIR}/KotlinBatchConverter.class" ] || [ "${JAVA_SRC}" -nt "${CLASSES_DIR}/KotlinBatchConverter.class" ]; then
  javac -cp "${LIB_DIR}/*" -d "${CLASSES_DIR}" "${JAVA_SRC}"
fi

exec java -Xmx4g -cp "${CLASSES_DIR}:${LIB_DIR}/*" KotlinBatchConverter \
  --archive "${ARCHIVE_PATH}" \
  --category "${CATEGORY}" \
  --threads "${THREADS}" \
  "$@"
