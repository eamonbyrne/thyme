#!/usr/bin/env bash
set -euo pipefail

MANUSCRIPT_DIR="${1:-manuscript}"
OUT_DIR="${2:-dist}"
PDF_PATH="${3:-}"

PDF_ASSET="thyme-manuscript.pdf"
ARCHIVE_ASSET="thyme-manuscript-assets.zip"

if [[ ! -d "${MANUSCRIPT_DIR}" ]]; then
  echo "Manuscript directory not found: ${MANUSCRIPT_DIR}" >&2
  exit 1
fi

if ! command -v zip >/dev/null 2>&1; then
  echo "zip is required to package manuscript release assets." >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"
OUT_DIR_ABS="$(cd "${OUT_DIR}" && pwd)"

if [[ -z "${PDF_PATH}" ]]; then
  if [[ -f "${MANUSCRIPT_DIR}/${PDF_ASSET}" ]]; then
    PDF_PATH="${MANUSCRIPT_DIR}/${PDF_ASSET}"
  else
    PDF_PATH="$(find "${MANUSCRIPT_DIR}" -maxdepth 2 -type f -name '*.pdf' | sort | head -n 1)"
  fi
fi

if [[ -n "${PDF_PATH}" && -f "${PDF_PATH}" ]]; then
  cp "${PDF_PATH}" "${OUT_DIR}/${PDF_ASSET}"
  echo "Wrote ${OUT_DIR}/${PDF_ASSET}"
else
  echo "No manuscript PDF found. Pass it as the third argument to create ${PDF_ASSET}." >&2
fi

(
  cd "${MANUSCRIPT_DIR}/.."
  zip -qr "${OUT_DIR_ABS}/${ARCHIVE_ASSET}" "$(basename "${MANUSCRIPT_DIR}")" \
    -x '*/.DS_Store' \
    -x '*/__pycache__/*' \
    -x '*/.ipynb_checkpoints/*'
)

echo "Wrote ${OUT_DIR}/${ARCHIVE_ASSET}"
