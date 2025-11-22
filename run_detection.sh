#!/bin/bash
#SBATCH --job-name=soccer_detection
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16GB
#SBATCH --time=16:00:00
#SBATCH --output=detection_%j.out
#SBATCH --error=detection_%j.err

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

# Create venv if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python -m venv venv
fi

# Activate virtual environment (venv folder in project root)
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
python -m pip install --no-user ultralytics opencv-python numpy tqdm h5py --quiet

# Optional: Install CuPy for GPU-accelerated heatmaps (uncomment if needed)
# pip install cupy-cuda11x --quiet

# Verify Python and packages
echo "Verifying installation..."
python --version
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')" || {
    echo "ERROR: Failed to import torch!"
    exit 1
}

# Run the script
python preprocessing/detection_array_gpu.py