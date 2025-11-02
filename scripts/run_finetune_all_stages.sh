#!/bin/bash

# InfoMAE Fine-tuning: All Stages
# Runs Stage 0 → Stage 1 → Stage 2 → Stage 3

set -e

echo "=================================================="
echo "InfoMAE Fine-tuning - All Stages"
echo "=================================================="

# Configuration
CONFIG="config/finetune_config.yaml"
DATA_PATH="./data/ucf101"
OUTPUT_DIR="./output/finetune_$(date +%Y%m%d_%H%M%S)"
GPU_ID=0

# Check data
if [ ! -d "$DATA_PATH" ]; then
    echo "❌ Data not found: $DATA_PATH"
    echo "Please download UCF-101 first:"
    echo "  bash scripts/download_ucf101.sh"
    exit 1
fi

echo "Configuration: $CONFIG"
echo "Data: $DATA_PATH"
echo "Output: $OUTPUT_DIR"
echo "GPU: $GPU_ID"
echo ""

# Create output directory
mkdir -p $OUTPUT_DIR

# Run all stages
echo "Starting Stage-wise Fine-tuning..."
echo "=================================================="

python train_finetune.py \
    --config $CONFIG \
    --data_path $DATA_PATH \
    --output_dir $OUTPUT_DIR \
    --gpu_id $GPU_ID \
    --stage 0 \
    2>&1 | tee $OUTPUT_DIR/train_all_stages.log

echo ""
echo "=================================================="
echo "✅ All stages completed!"
echo "=================================================="
echo ""
echo "Results saved in: $OUTPUT_DIR"
echo ""
echo "Next steps:"
echo "1. Check logs: cat $OUTPUT_DIR/train_all_stages.log"
echo "2. View TensorBoard: tensorboard --logdir=$OUTPUT_DIR/tensorboard"
echo "3. Run evaluation: bash scripts/run_evaluation.sh $OUTPUT_DIR/stage3/best_model.pth"
echo ""

