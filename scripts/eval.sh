#!/bin/bash

# Evaluation script for instrument separator
# Usage: ./scripts/eval.sh [checkpoint_path] [config_path] [dataset] [output_dir]

set -e

# Default values
CHECKPOINT_PATH=""
CONFIG_PATH="configs/exp.yaml"
DATASET="test"
OUTPUT_DIR="evaluations"

# Parse arguments
if [ $# -ge 1 ]; then
    CHECKPOINT_PATH="$1"
fi

if [ $# -ge 2 ]; then
    CONFIG_PATH="$2"
fi

if [ $# -ge 3 ]; then
    DATASET="$3"
fi

if [ $# -ge 4 ]; then
    OUTPUT_DIR="$4"
fi

# Check if checkpoint exists
if [ ! -f "$CHECKPOINT_PATH" ]; then
    echo "Error: Checkpoint file $CHECKPOINT_PATH not found!"
    echo "Usage: $0 <checkpoint_path> [config_path] [dataset] [output_dir]"
    exit 1
fi

# Check if config file exists
if [ ! -f "$CONFIG_PATH" ]; then
    echo "Error: Config file $CONFIG_PATH not found!"
    exit 1
fi

echo "Starting evaluation..."
echo "Checkpoint: $CHECKPOINT_PATH"
echo "Config: $CONFIG_PATH"
echo "Dataset: $DATASET"
echo "Output: $OUTPUT_DIR"

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Run evaluation
python -m src.eval \
    --checkpoint "$CHECKPOINT_PATH" \
    --config "$CONFIG_PATH" \
    --dataset "$DATASET" \
    --output_dir "$OUTPUT_DIR" \
    --baselines spleeter open_unmix

echo "Evaluation completed!"
echo "Results saved to: $OUTPUT_DIR"
