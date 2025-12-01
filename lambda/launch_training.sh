#!/bin/bash
# Launch CellSAM3 training inside Docker container
#
# Usage: ./launch_training.sh <config_path> [run_name] [--background]
#
# Environment variables:
#   WANDB_API_KEY - Weights & Biases API key
#   HF_TOKEN - HuggingFace token for model downloads
#   DATA_PATH - Path to training data (default: /data1/cellsam/compiled_v3)

set -e

CONFIG_PATH="${1:-/tmp/config.yaml}"
RUN_NAME="${2:-cellsam3-run}"
BACKGROUND=false

# Parse flags
for arg in "$@"; do
    case $arg in
        --background|-b)
            BACKGROUND=true
            shift
            ;;
    esac
done

# Configuration
WORKSPACE="/home/ubuntu/cellsam3"
EXPERIMENTS="/home/ubuntu/experiments"
DATA_PATH="${DATA_PATH:-/home/ubuntu/data}"

# Check for data in common locations
if [ ! -d "$DATA_PATH" ]; then
    for path in "/lambda/nfs" "/mnt/data" "/data"; do
        if [ -d "$path" ]; then
            DATA_PATH="$path"
            break
        fi
    done
fi

echo "========================================"
echo "CellSAM3 Training Launcher"
echo "========================================"
echo "Config: $CONFIG_PATH"
echo "Run name: $RUN_NAME"
echo "Data path: $DATA_PATH"
echo "Experiments: $EXPERIMENTS"
echo "Background: $BACKGROUND"
echo ""

# Validate config exists
if [ ! -f "$CONFIG_PATH" ]; then
    echo "Error: Config file not found: $CONFIG_PATH"
    exit 1
fi

# Create experiments directory
mkdir -p "$EXPERIMENTS"

# Build docker run command
DOCKER_CMD="sudo docker run --gpus all"
DOCKER_CMD+=" -v $WORKSPACE:/workspace"
DOCKER_CMD+=" -v $EXPERIMENTS:/workspace/experiments"

# Mount data if available
if [ -d "$DATA_PATH" ]; then
    DOCKER_CMD+=" -v $DATA_PATH:/data:ro"
fi

# Add environment variables
if [ -n "$WANDB_API_KEY" ]; then
    DOCKER_CMD+=" -e WANDB_API_KEY=$WANDB_API_KEY"
fi

if [ -n "$HF_TOKEN" ]; then
    DOCKER_CMD+=" -e HF_TOKEN=$HF_TOKEN"
fi

# Copy config to workspace
cp "$CONFIG_PATH" "$WORKSPACE/run_config.yaml"

# Build final command
DOCKER_CMD+=" cellsam3"
DOCKER_CMD+=" python run_training.py --config run_config.yaml"

if $BACKGROUND; then
    # Run in background with nohup
    DOCKER_CMD+=" --rm"
    LOG_FILE="$EXPERIMENTS/${RUN_NAME}.log"
    echo "Starting training in background..."
    echo "Log file: $LOG_FILE"
    echo ""
    nohup $DOCKER_CMD > "$LOG_FILE" 2>&1 &
    PID=$!
    echo "Training started with PID: $PID"
    echo ""
    echo "To monitor:"
    echo "  tail -f $LOG_FILE"
    echo ""
    echo "To stop:"
    echo "  kill $PID"
else
    # Run in foreground
    DOCKER_CMD+=" -it --rm"
    echo "Starting training..."
    echo ""
    eval $DOCKER_CMD
fi

echo ""
echo "Training complete!"
echo "Checkpoints: $EXPERIMENTS/"
