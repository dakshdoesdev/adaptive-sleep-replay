#!/usr/bin/env bash
# scripts/lightning_setup.sh
# Setup and execution script for Lightning AI Studio / Colab / Kaggle.

set -euo pipefail

echo "================================================================="
echo "Initializing Continual Learning Environment for Mammoth Phase 8"
echo "================================================================="

# 1. Check Python and GPU
python3 --version
nvidia-smi

# 2. Install dependencies
pip install --upgrade pip
pip install \
    torchvision \
    kornia>=0.7.0 \
    timm==0.9.8 \
    onedrivedownloader \
    ftfy \
    open_clip_torch \
    pyyaml \
    tqdm \
    pandas \
    scipy

# 3. Verify PyTorch CUDA
python3 -c "import torch; print(f'PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()} | Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"

# 4. Run the grid runner
echo "Starting grid execution across 10 seeds..."
python3 scripts/run_remote_grid.py \
    --seeds 42 43 44 45 46 47 48 49 50 51 \
    --methods er er_ace derpp gdumb sgd two_stage_pud two_stage_cld two_stage_joint two_stage_mem \
    --epochs 50 \
    --buffer_size 500 \
    --output_json artifacts/phase_08_results.json

# 5. Zip results for download
echo "Zipping results artifacts..."
tar -czf phase_08_results_bundle.tar.gz artifacts/phase_08*
echo "All runs completed successfully! Download phase_08_results_bundle.tar.gz"
