#!/bin/bash
# Setup script to create venv and install packages on PACE
# Run this ONCE on the login node before submitting jobs

# Navigate to project directory (try both possible paths)
if [ -d "/storage/ice1/0/7/akumar3000/soccer-event-detection" ]; then
    cd /storage/ice1/0/7/akumar3000/soccer-event-detection/
elif [ -d "/home/hice1/akumar3000/scratch/soccer-event-detection" ]; then
    cd /home/hice1/akumar3000/scratch/soccer-event-detection/
else
    echo "ERROR: Could not find project directory!"
    echo "Please run this script from your project directory"
    exit 1
fi

echo "Working directory: $(pwd)"

# Load Python module
module load python/3.10

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python -m venv venv
else
    echo "Virtual environment already exists"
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
echo "Pip path: $(which pip)"

# Upgrade pip (force venv installation)
echo "Upgrading pip..."
python -m pip install --upgrade pip --no-user

# Install required packages (force venv installation)
echo "Installing PyTorch with CUDA support..."
python -m pip install --no-user torch torchvision --index-url https://download.pytorch.org/whl/cu118

echo "Installing other required packages..."
python -m pip install --no-user ultralytics opencv-python numpy tqdm h5py scikit-learn matplotlib

# Optional: Install CuPy for GPU-accelerated heatmaps
echo "Installing CuPy (optional, for GPU heatmaps)..."
python -m pip install --no-user cupy-cuda11x || echo "CuPy installation failed (optional, continuing anyway)"

# Verify installation
echo ""
echo "Verifying installation..."
python --version
echo "Python executable: $(which python)"
python -c "import sys; print('Python path:', sys.executable)"
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')" || echo "ERROR: torch not found!"
python -c "import cv2; print(f'OpenCV: {cv2.__version__}')" || echo "ERROR: cv2 not found!"
python -c "import ultralytics; print('Ultralytics: OK')" || echo "ERROR: ultralytics not found!"
python -c "import sklearn; print(f'scikit-learn: {sklearn.__version__}')" || echo "ERROR: scikit-learn not found!"
python -c "import matplotlib; print(f'matplotlib: {matplotlib.__version__}')" || echo "ERROR: matplotlib not found!"

echo ""
echo "✓ Setup complete!"
echo "  - For detection jobs: sbatch run_detection.sh"
echo "  - For training jobs: sbatch training/run_training.sh"

