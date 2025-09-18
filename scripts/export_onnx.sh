#!/bin/bash

# ONNX export script for instrument separator
# Usage: ./scripts/export_onnx.sh [checkpoint_path] [config_path] [output_path]

set -e

# Default values
CHECKPOINT_PATH=""
CONFIG_PATH="configs/exp.yaml"
OUTPUT_PATH="model.onnx"

# Parse arguments
if [ $# -ge 1 ]; then
    CHECKPOINT_PATH="$1"
fi

if [ $# -ge 2 ]; then
    CONFIG_PATH="$2"
fi

if [ $# -ge 3 ]; then
    OUTPUT_PATH="$3"
fi

# Check if checkpoint exists
if [ ! -f "$CHECKPOINT_PATH" ]; then
    echo "Error: Checkpoint file $CHECKPOINT_PATH not found!"
    echo "Usage: $0 <checkpoint_path> [config_path] [output_path]"
    exit 1
fi

# Check if config file exists
if [ ! -f "$CONFIG_PATH" ]; then
    echo "Error: Config file $CONFIG_PATH not found!"
    exit 1
fi

echo "Starting ONNX export..."
echo "Checkpoint: $CHECKPOINT_PATH"
echo "Config: $CONFIG_PATH"
echo "Output: $OUTPUT_PATH"

# Create output directory
mkdir -p "$(dirname "$OUTPUT_PATH")"

# Run ONNX export
python -c "
import torch
import sys
import os
sys.path.append('src')

from models import create_unet_from_config, create_waveunet_from_config
from utils import load_config, load_checkpoint, get_device

# Load config
config = load_config('$CONFIG_PATH')

# Load model
if config['model']['name'] == 'unet':
    model = create_unet_from_config(config['model'])
elif config['model']['name'] == 'waveunet':
    model = create_waveunet_from_config(config['model'])
else:
    raise ValueError(f'Unknown model: {config[\"model\"][\"name\"]}')

# Load checkpoint
device = get_device()
checkpoint = load_checkpoint(model, None, '$CHECKPOINT_PATH', device)
model.to(device)
model.eval()

# Create dummy input
if config['model']['name'] == 'unet':
    # For U-Net, input is magnitude spectrogram
    dummy_input = torch.randn(1, 2, 1025, 129)  # (batch, channels, freq, time)
else:
    # For Wave-U-Net, input is raw audio
    dummy_input = torch.randn(1, 2, 44100)  # (batch, channels, samples)

# Export to ONNX
torch.onnx.export(
    model,
    dummy_input,
    '$OUTPUT_PATH',
    export_params=True,
    opset_version=11,
    do_constant_folding=True,
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={
        'input': {0: 'batch_size'},
        'output': {0: 'batch_size'}
    }
)

print('ONNX export completed successfully!')
print(f'Model saved to: $OUTPUT_PATH')
"

echo "ONNX export completed!"
