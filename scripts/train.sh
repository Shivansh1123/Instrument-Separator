#!/bin/bash

# Training script for instrument separator
# Usage: ./scripts/train.sh [config_path] [gpu_id]

set -e

# Default values
CONFIG_PATH="configs/exp.yaml"
GPU_ID=""

# Parse arguments
if [ $# -ge 1 ]; then
    CONFIG_PATH="$1"
fi

if [ $# -ge 2 ]; then
    GPU_ID="$2"
fi

# Check if config file exists
if [ ! -f "$CONFIG_PATH" ]; then
    echo "Error: Config file $CONFIG_PATH not found!"
    exit 1
fi

# Create necessary directories
mkdir -p runs
mkdir -p logs
mkdir -p data

echo "Starting training with config: $CONFIG_PATH"

# Set GPU if specified
if [ -n "$GPU_ID" ]; then
    export CUDA_VISIBLE_DEVICES="$GPU_ID"
    echo "Using GPU: $GPU_ID"
fi

# Run training
python -m src.train \
    --config "$CONFIG_PATH" \
    --gpu "$GPU_ID"

echo "Training completed!"
