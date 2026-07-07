# CellSAM3: Fine-tuning SAM3 for Cell Segmentation
# Requires Python 3.12+, PyTorch 2.7+, CUDA 12.6+

FROM pytorch/pytorch:2.7.0-cuda12.6-cudnn9-devel

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Set working directory
WORKDIR /workspace

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    wget \
    curl \
    vim \
    nano \
    build-essential \
    libopencv-dev \
    libjpeg-dev \
    libpng-dev \
    libtiff-dev \
    libavcodec-dev \
    libavformat-dev \
    libswscale-dev \
    libgtk-3-dev \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip
RUN pip install --upgrade pip

# Install SAM3 dependencies first (from pyproject.toml)
RUN pip install --no-cache-dir \
    "numpy==1.26" \
    "torch==2.7.0" \
    "torchvision" \
    "torchaudio" \
    "timm>=1.0.17" \
    "tqdm" \
    "ftfy==6.1.1" \
    "regex" \
    "iopath>=0.1.10" \
    "typing_extensions" \
    "huggingface_hub"

# Clone and install SAM3
RUN git clone https://github.com/facebookresearch/sam3.git /workspace/sam3 && \
    cd /workspace/sam3 && \
    pip install -e ".[train,notebooks]"

# Install CellSAM3-specific dependencies (must come after SAM3 to preserve numpy version)
# Use opencv-python-headless version compatible with numpy 1.26
RUN pip install --no-cache-dir \
    wandb \
    "albumentations>=1.3.0" \
    "opencv-python-headless<4.10" \
    accelerate \
    && pip install --no-cache-dir "numpy==1.26" --force-reinstall

# Install additional dependencies for cell segmentation.
# Strip any bare `opencv-python` pin (4.12+ needs numpy>=2, conflicting with the
# pinned numpy==1.26); the headless build above provides cv2. No `|| true` so a real
# dependency failure aborts the build instead of being silently swallowed.
COPY requirements.txt /workspace/requirements.txt
RUN grep -viE '^opencv-python([<>=!]|$)' /workspace/requirements.txt > /workspace/requirements.filtered.txt && \
    pip install --no-cache-dir -r /workspace/requirements.filtered.txt

# Install Triton nightly for Blackwell GPU (sm_120) support. MUST be the last pip
# step: accelerate->torch pins triton==3.3.0, so installing requirements after this
# would clobber the Blackwell nightly back to stable and break sm_120.
# See: https://github.com/sanjyotshenoy/boltz-gb10-spark
RUN pip uninstall -y triton || true && \
    pip install --no-cache-dir --index-url https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/Triton-Nightly/pypi/simple/ triton

# Copy the CellSAM3 library files (will be added later during development)
# These are commented out for initial build since files don't exist yet
# COPY *.py /workspace/
# COPY README.md /workspace/
# COPY examples/ /workspace/examples/
# COPY configs/ /workspace/configs/
# COPY scripts/ /workspace/scripts/

# Copy CLAUDE.md which exists
COPY CLAUDE.md /workspace/

# Create directories for data and outputs
RUN mkdir -p /workspace/data \
    /workspace/checkpoints \
    /workspace/logs \
    /workspace/output

# Set Python path to include SAM3
ENV PYTHONPATH="${PYTHONPATH}:/workspace/sam3:/workspace"

# Create a startup script with helpful information
RUN echo '#!/bin/bash\n\
echo "========================================"\n\
echo "CellSAM3: SAM3 Fine-tuning for Cells"\n\
echo "========================================"\n\
echo ""\n\
echo "Base Image: PyTorch 2.7.0 + CUDA 12.6"\n\
echo "Python: $(python --version)"\n\
echo ""\n\
echo "GPU Status:"\n\
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits 2>/dev/null || echo "GPU not available - check nvidia-docker setup"\n\
echo ""\n\
echo "PyTorch Info:"\n\
python3 -c "import torch; print(f\"PyTorch version: {torch.__version__}\"); print(f\"CUDA available: {torch.cuda.is_available()}\"); print(f\"CUDA version: {torch.version.cuda if torch.cuda.is_available() else '\''N/A'\''}\")"\n\
echo ""\n\
echo "SAM3 Status:"\n\
python3 -c "import sam3; print(f\"SAM3 installed at: {sam3.__file__}\")" 2>/dev/null && echo "  ✓ SAM3 import successful" || echo "  ✗ SAM3 import failed"\n\
echo ""\n\
echo "Hugging Face Status:"\n\
if huggingface-cli whoami &>/dev/null; then\n\
    echo "  ✓ Authenticated with Hugging Face"\n\
else\n\
    echo "  ℹ Not authenticated with Hugging Face"\n\
    echo "  To authenticate: huggingface-cli login"\n\
    echo "  Or set HF_TOKEN environment variable"\n\
fi\n\
echo ""\n\
echo "Wandb Status:"\n\
if [ -n "$WANDB_API_KEY" ]; then\n\
    echo "  ✓ WANDB_API_KEY set (logging enabled)"\n\
else\n\
    echo "  ℹ WANDB_API_KEY not set (logging disabled)"\n\
    echo "  To enable: export WANDB_API_KEY=<your-key>"\n\
fi\n\
echo ""\n\
echo "Data Volumes:"\n\
echo "  - /workspace/data (training data)"\n\
echo "  - /workspace/checkpoints (saved weights)"\n\
echo "  - /workspace/logs (training logs)"\n\
echo "  - /workspace/output (inference results)"\n\
echo ""\n\
echo "Compiled Dataset:"\n\
if [ -d "/data1/cellsam/compiled" ]; then\n\
    echo "  ✓ Found compiled dataset at /data1/cellsam/compiled"\n\
    ls -lh /data1/cellsam/compiled/*.npy 2>/dev/null | head -5 | awk '\''{print "    - " $9 " (" $5 ")"}'\''\n\
else\n\
    echo "  ℹ Compiled dataset not mounted"\n\
    echo "  Mount with: -v /data1/cellsam:/data1/cellsam:ro"\n\
fi\n\
echo ""\n\
echo "Quick Start:"\n\
echo "  1. Authenticate HF: huggingface-cli login"\n\
echo "  2. Test setup: python test_setup.py"\n\
echo "  3. Convert data to COCO format (TODO)"\n\
echo "  4. Train: python train.py --config configs/cell_seg.yaml"\n\
echo ""\n\
echo "========================================"\n\
echo "Ready to fine-tune SAM3! 🚀"\n\
echo "========================================"\n\
echo ""\n\
exec "$@"' > /entrypoint.sh && chmod +x /entrypoint.sh

# Create a test script
RUN echo '#!/usr/bin/env python3\n\
import sys\n\
import torch\n\
\n\
print("="*60)\n\
print("CellSAM3 Environment Check")\n\
print("="*60)\n\
print(f"Python version: {sys.version}")\n\
print(f"PyTorch version: {torch.__version__}")\n\
print(f"CUDA available: {torch.cuda.is_available()}")\n\
\n\
if torch.cuda.is_available():\n\
    print(f"CUDA version: {torch.version.cuda}")\n\
    print(f"cuDNN version: {torch.backends.cudnn.version()}")\n\
    print(f"GPU device: {torch.cuda.get_device_name(0)}")\n\
    print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")\n\
else:\n\
    print("⚠️  GPU not detected! Check nvidia-docker setup.")\n\
\n\
print("\\nTesting imports...")\n\
try:\n\
    import sam3\n\
    print(f"✓ SAM3 import successful (version: {getattr(sam3, '\''__version__'\'', '\''unknown'\'')})")\n\
except Exception as e:\n\
    print(f"✗ SAM3 import failed: {e}")\n\
    sys.exit(1)\n\
\n\
try:\n\
    from sam3.model_builder import build_sam3_image_model\n\
    print("✓ SAM3 model builder import successful")\n\
except Exception as e:\n\
    print(f"✗ SAM3 model builder import failed: {e}")\n\
    sys.exit(1)\n\
\n\
try:\n\
    from sam3.train.trainer import DetectorTrainer\n\
    print("✓ SAM3 trainer import successful")\n\
except Exception as e:\n\
    print(f"⚠️  SAM3 trainer import failed: {e}")\n\
\n\
try:\n\
    import numpy as np\n\
    print(f"✓ NumPy {np.__version__} (SAM3 requires 1.26)")\n\
    assert np.__version__.startswith("1.26"), f"Expected numpy 1.26, got {np.__version__}"\n\
except AssertionError as e:\n\
    print(f"⚠️  {e}")\n\
\n\
try:\n\
    import huggingface_hub\n\
    print("✓ Hugging Face Hub import successful")\n\
except Exception as e:\n\
    print(f"✗ Hugging Face Hub import failed: {e}")\n\
\n\
print("\\nChecking data availability...")\n\
import os\n\
compiled_path = "/data1/cellsam/compiled"\n\
if os.path.exists(compiled_path):\n\
    files = os.listdir(compiled_path)\n\
    npy_files = [f for f in files if f.endswith(".npy")]\n\
    print(f"✓ Found compiled dataset with {len(npy_files)} .npy files")\n\
else:\n\
    print("ℹ  Compiled dataset not mounted at /data1/cellsam/compiled")\n\
\n\
print("\\n" + "="*60)\n\
print("✓ Environment check complete!")\n\
print("="*60)\n\
' > /workspace/test_setup.py && chmod +x /workspace/test_setup.py

ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
