#!/usr/bin/env bash
# scripts/build_remote_bundle.sh
# Creates an uploadable bundle for Kaggle / Lightning AI / Colab without huge datasets or old artifacts.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT_DIR="${REPO_DIR}/dist"
ARCHIVE_NAME="mammoth_continual_learning_bundle_$(date +%Y%m%d_%H%M%S).tar.gz"

mkdir -p "${OUTPUT_DIR}"

echo "================================================================="
echo "Building Remote Compute Execution Bundle"
echo "Source: ${REPO_DIR}"
echo "Target: ${OUTPUT_DIR}/${ARCHIVE_NAME}"
echo "================================================================="

tar --exclude='.git' \
    --exclude='data' \
    --exclude='artifacts' \
    --exclude='*.pyc' \
    --exclude='__pycache__' \
    --exclude='.pytest_cache' \
    --exclude='*.pt' \
    --exclude='*.pth' \
    --exclude='dist' \
    --exclude='checkpoints' \
    -czf "${OUTPUT_DIR}/${ARCHIVE_NAME}" \
    -C "${REPO_DIR}" .

BUNDLE_SIZE=$(du -h "${OUTPUT_DIR}/${ARCHIVE_NAME}" | cut -f1)
echo "Bundle created successfully: ${OUTPUT_DIR}/${ARCHIVE_NAME}"
echo "Total Archive Size: ${BUNDLE_SIZE}"
echo "================================================================="
echo "Upload this archive to Kaggle, Lightning AI, or Google Colab."
