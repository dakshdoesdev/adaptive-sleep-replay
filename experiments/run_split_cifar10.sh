#!/usr/bin/env bash
# run_split_cifar10.sh: Standalone runner for Split-CIFAR-10 CL benchmark on RTX 3050 (4GB VRAM)
set -euo pipefail

WORKSPACE="/home/dux/Work/tries/adaptive-sleep-replay"
cd "$WORKSPACE"

# Configurable parameters (can be overridden via CLI args)
EPOCHS="${1:-3}"
BATCH_SIZE="${2:-128}"
SEEDS="${3:-42 43 44 45 46}"
OUT="${4:-artifacts/phase_05_split_cifar10.json}"

echo "=========================================================="
echo "Split-CIFAR-10 Continual Learning Benchmark Runner"
echo "Architecture: ResNet-18 (conv1 kernel=3, maxpool=Identity)"
echo "Dataset     : CIFAR-10 (pre-cached in ./data)"
echo "Epochs      : ${EPOCHS} per task"
echo "Batch Size  : ${BATCH_SIZE}"
echo "Seeds       : ${SEEDS}"
echo "Output JSON : ${OUT}"
echo "Start Time  : $(date -u '+%Y-%m-%d %H:%M:%SZ')"
echo "=========================================================="

# Ensure output directory exists
mkdir -p "$(dirname "$OUT")"

# Execute benchmark
python experiments/compare_two_stage_consolidation.py \
    --dataset cifar10 \
    --arch resnet18 \
    --data-dir ./data \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" \
    --replay-batch-size 32 \
    --buffer-size 500 \
    --lr 0.05 \
    --derpp-alpha 0.5 \
    --derpp-beta 0.5 \
    --gate-interval 10 \
    --probe-delta 0.05 \
    --grad-conflict-thresh -0.05 \
    --max-burst-steps 12 \
    --flat-eps 0.01 \
    --seeds ${SEEDS} \
    --out "${OUT}"

echo "=========================================================="
echo "Split-CIFAR-10 Benchmark Finished Successfully!"
echo "End Time    : $(date -u '+%Y-%m-%d %H:%M:%SZ')"
echo "Output JSON : ${OUT}"
echo "Output Plot : ${OUT%.json}.png"
echo "=========================================================="
