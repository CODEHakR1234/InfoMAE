#!/bin/bash

# Run a single stage of fine-tuning

if [ $# -lt 1 ]; then
    echo "Usage: bash scripts/run_single_stage.sh <stage_number> [options]"
    echo "Example: bash scripts/run_single_stage.sh 1"
    exit 1
fi

STAGE=$1
CONFIG="config/finetune_config.yaml"
DATA_PATH="./data/ucf101"
OUTPUT_DIR="./output/finetune_stage${STAGE}_$(date +%Y%m%d)"
GPU_ID=0

echo "=================================================="
echo "InfoMAE Fine-tuning - Stage $STAGE Only"
echo "=================================================="
echo ""

python train_finetune.py \
    --config $CONFIG \
    --stage $STAGE \
    --data_path $DATA_PATH \
    --output_dir $OUTPUT_DIR \
    --gpu_id $GPU_ID

echo ""
echo "Stage $STAGE completed!"

