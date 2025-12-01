#!/bin/bash
# Upload training data to Lambda Cloud instance
#
# Usage: ./upload_data.sh <instance_ip> [source_path] [dest_path]
#
# This script uses rsync to upload data with:
# - Progress display
# - Resume support (safe to restart if interrupted)
# - Compression during transfer
#
# Example:
#   ./upload_data.sh 54.123.45.67
#   ./upload_data.sh 54.123.45.67 /data1/cellsam/compiled_v3 /home/ubuntu/data

set -e

INSTANCE_IP="${1:-}"
SOURCE_PATH="${2:-/data1/cellsam/compiled_v3}"
DEST_PATH="${3:-/home/ubuntu/data}"

if [ -z "$INSTANCE_IP" ]; then
    echo "Usage: ./upload_data.sh <instance_ip> [source_path] [dest_path]"
    echo ""
    echo "Arguments:"
    echo "  instance_ip  - IP address of Lambda instance"
    echo "  source_path  - Local data directory (default: /data1/cellsam/compiled_v3)"
    echo "  dest_path    - Remote destination (default: /home/ubuntu/data)"
    echo ""
    echo "Example:"
    echo "  ./upload_data.sh 54.123.45.67"
    exit 1
fi

echo "========================================"
echo "Data Upload to Lambda Cloud"
echo "========================================"
echo "Instance: $INSTANCE_IP"
echo "Source: $SOURCE_PATH"
echo "Destination: ubuntu@$INSTANCE_IP:$DEST_PATH"
echo ""

# Validate source exists
if [ ! -d "$SOURCE_PATH" ]; then
    echo "Error: Source directory not found: $SOURCE_PATH"
    exit 1
fi

# Show source size
echo "Source data size:"
du -sh "$SOURCE_PATH"
echo ""

# Count files
FILE_COUNT=$(find "$SOURCE_PATH" -type f | wc -l)
echo "Files to transfer: $FILE_COUNT"
echo ""

# Confirm
read -p "Proceed with upload? [y/N] " -n 1 -r
echo ""
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Aborted."
    exit 0
fi

# Create destination directory
echo "Creating destination directory..."
ssh -o StrictHostKeyChecking=no ubuntu@"$INSTANCE_IP" "mkdir -p $DEST_PATH"

# Upload with rsync
echo ""
echo "Starting upload (this may take 30-60 minutes for large datasets)..."
echo "You can safely Ctrl+C and restart - rsync will resume from where it left off."
echo ""

rsync -avz --progress \
    --exclude='*.ipynb' \
    --exclude='__pycache__' \
    --exclude='.git' \
    -e "ssh -o StrictHostKeyChecking=no" \
    "$SOURCE_PATH/" \
    "ubuntu@$INSTANCE_IP:$DEST_PATH/"

echo ""
echo "========================================"
echo "Upload Complete!"
echo "========================================"
echo ""

# Verify upload
echo "Verifying upload..."
ssh -o StrictHostKeyChecking=no ubuntu@"$INSTANCE_IP" "du -sh $DEST_PATH"
echo ""
echo "Sample files:"
ssh -o StrictHostKeyChecking=no ubuntu@"$INSTANCE_IP" "ls -lh $DEST_PATH/*.npy 2>/dev/null | head -5 || ls -lh $DEST_PATH/ | head -10"
echo ""
echo "Data uploaded to: ubuntu@$INSTANCE_IP:$DEST_PATH"
