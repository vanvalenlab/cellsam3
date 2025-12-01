#!/bin/bash
# CellSAM3 Instance Setup Script
# Runs on Lambda Cloud instance to prepare environment for training
#
# Usage: bash setup_instance.sh [--repo-url URL] [--branch BRANCH]

set -e  # Exit on error

# Parse arguments
REPO_URL="${REPO_URL:-https://github.com/vanvalenlab/cellsam3.git}"
BRANCH="${BRANCH:-main}"

while [[ $# -gt 0 ]]; do
    case $1 in
        --repo-url)
            REPO_URL="$2"
            shift 2
            ;;
        --branch)
            BRANCH="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

echo "========================================"
echo "CellSAM3 Instance Setup"
echo "========================================"
echo "Repo: $REPO_URL"
echo "Branch: $BRANCH"
echo ""

# 1. Update system
echo "[1/6] Updating system packages..."
sudo apt-get update -qq

# 2. Install Docker (if not present)
echo "[2/6] Checking Docker installation..."
if ! command -v docker &> /dev/null; then
    echo "Installing Docker..."
    curl -fsSL https://get.docker.com | bash
    sudo usermod -aG docker $USER
    echo "Docker installed. You may need to log out and back in for group changes."
fi

# Ensure Docker is running
if ! sudo systemctl is-active --quiet docker; then
    sudo systemctl start docker
fi

# 3. Clone or update CellSAM3 repo
echo "[3/6] Setting up CellSAM3 repository..."
cd /home/ubuntu
if [ ! -d "cellsam3" ]; then
    echo "Cloning repository..."
    git clone --branch "$BRANCH" "$REPO_URL" cellsam3
    cd cellsam3
else
    echo "Updating existing repository..."
    cd cellsam3
    git fetch origin
    git checkout "$BRANCH"
    git pull origin "$BRANCH"
fi

# 4. Build Docker image
echo "[4/6] Building Docker image..."
sudo docker build -t cellsam3 .

# 5. Verify data mount (if filesystem is attached)
echo "[5/6] Checking data filesystem..."
DATA_PATHS=(
    "/home/ubuntu/data"
    "/lambda/nfs"
    "/mnt/data"
)

DATA_FOUND=""
for path in "${DATA_PATHS[@]}"; do
    if [ -d "$path" ]; then
        echo "Found data directory: $path"
        # Look for compiled data
        if ls "$path"/**/*.npy 2>/dev/null | head -1 > /dev/null; then
            DATA_FOUND="$path"
            echo "Found .npy files in $path"
            break
        fi
    fi
done

if [ -z "$DATA_FOUND" ]; then
    echo "Note: No training data found in standard locations."
    echo "You may need to:"
    echo "  1. Attach a persistent filesystem, or"
    echo "  2. Upload data with rsync"
else
    echo "Data location: $DATA_FOUND"
    echo "Sample files:"
    find "$DATA_FOUND" -name "*.npy" -type f 2>/dev/null | head -5
fi

# 6. Create output directories
echo "[6/6] Creating output directories..."
mkdir -p /home/ubuntu/experiments
mkdir -p /home/ubuntu/checkpoints

# Print summary
echo ""
echo "========================================"
echo "Setup Complete!"
echo "========================================"
echo ""
echo "Repository: /home/ubuntu/cellsam3"
echo "Docker image: cellsam3"
echo "Output dir: /home/ubuntu/experiments"
echo ""
echo "To start training:"
echo "  cd /home/ubuntu/cellsam3"
echo "  ./lambda/launch_training.sh /tmp/config.yaml run-name"
echo ""
echo "Or manually:"
echo "  sudo docker run --gpus all -it \\"
echo "    -v /home/ubuntu/cellsam3:/workspace \\"
echo "    -v /home/ubuntu/experiments:/workspace/experiments \\"
echo "    cellsam3 python run_training.py --config configs/your_config.yaml"
echo ""
