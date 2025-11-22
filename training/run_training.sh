#!/bin/bash
#SBATCH --job-name=soccer_training
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:v100:1
# Alternative GPU types if v100 is unavailable:
# --gres=gpu:a100:1
# --gres=gpu:mi210:1
# --gres=gpu:a40:1
#SBATCH --mem=32GB
#SBATCH --time=16:00:00
#SBATCH --output=training_%j.out
#SBATCH --error=training_%j.err

# Load modules
module load python/3.10
module load cuda/11.8

# Navigate to project directory first (needed to find venv)
# Try both possible paths
if [ -d "/storage/ice1/0/7/akumar3000/soccer-event-detection" ]; then
    cd /storage/ice1/0/7/akumar3000/soccer-event-detection/
elif [ -d "/home/hice1/akumar3000/scratch/soccer-event-detection" ]; then
    cd /home/hice1/akumar3000/scratch/soccer-event-detection/
else
    echo "ERROR: Could not find project directory!"
    echo "Current directory: $(pwd)"
    exit 1
fi

echo "Working directory: $(pwd)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "GPU: $CUDA_VISIBLE_DEVICES"

# Check GPU allocation
echo "Checking GPU allocation..."
nvidia-smi || echo "WARNING: nvidia-smi not available"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-'Not set'}"

# Create venv if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

# Verify venv is activated
if [ -z "$VIRTUAL_ENV" ]; then
    echo "ERROR: Virtual environment not activated!"
    exit 1
fi

echo "Virtual environment: $VIRTUAL_ENV"
echo "Python path: $(which python)"

# Upgrade pip (force venv installation)
python -m pip install --upgrade pip --no-user --quiet

# Install required packages if not already installed (force venv installation)
echo "Checking/installing required packages..."
python -m pip install --no-user torch torchvision --index-url https://download.pytorch.org/whl/cu118 --quiet
python -m pip install --no-user scikit-learn matplotlib --quiet

# Verify PyTorch and CUDA
echo "Verifying installation..."
python --version
python -c "
import torch
import sys
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'CUDA version (compiled): {torch.version.cuda}')
if torch.cuda.is_available():
    print(f'CUDA device count: {torch.cuda.device_count()}')
    print(f'CUDA device name: {torch.cuda.get_device_name(0)}')
    print(f'CUDA device capability: {torch.cuda.get_device_capability(0)}')
else:
    print('WARNING: CUDA not available - training will run on CPU')
    print('This may be very slow. Check GPU allocation.')
" || {
    echo "ERROR: Failed to import torch!"
    exit 1
}

# Change to training directory
cd training

# Run the training script
echo ""
echo "============================================================"
echo "Starting training..."
echo "============================================================"
python train_model.py

echo ""
echo "============================================================"
echo "Training job completed!"
echo "============================================================"

