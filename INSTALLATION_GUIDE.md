# Installation Guide for Instrument Separator

## 🚀 Quick Start (Recommended)

### Step 1: Install Core Dependencies
```bash
# Install minimal requirements first
pip install -r requirements-minimal.txt
```

### Step 2: Install Project
```bash
pip install -e .
```

### Step 3: Test Installation
```bash
python test_installation.py
```

### Step 4: Run Demo
```bash
streamlit run demo/app_streamlit.py
```

## 🔧 Detailed Installation

### Option 1: Minimal Installation (Recommended for Demo)
```bash
# Install only essential packages
pip install torch torchaudio pytorch-lightning
pip install librosa soundfile numpy scipy pandas
pip install streamlit matplotlib plotly
pip install pyyaml omegaconf click
pip install -e .
```

### Option 2: Full Installation (For Development)
```bash
# Try the main requirements
pip install -r requirements.txt

# If that fails, install minimal first, then add optional packages
pip install -r requirements-minimal.txt
pip install pytest black flake8 mypy
```

## 🐛 Troubleshooting

### Problem: Spleeter Installation Fails
**Solution**: Skip spleeter for now - it's only needed for baseline comparisons
```bash
# Install without spleeter
pip install torch torchaudio pytorch-lightning
pip install librosa soundfile numpy scipy pandas
pip install streamlit matplotlib plotly
pip install pyyaml omegaconf click
pip install -e .
```

### Problem: PyTorch Version Conflicts
**Solution**: Install PyTorch separately
```bash
# For CPU only
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# For GPU (CUDA 11.8)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Problem: Streamlit Won't Start
**Solution**: Check installation and port
```bash
# Check if streamlit is installed
pip list | grep streamlit

# Install if missing
pip install streamlit

# Run on specific port
streamlit run demo/app_streamlit.py --server.port 8501
```

## ✅ Verification Steps

### 1. Check Python Version
```bash
python --version
# Should be Python 3.8 or higher
```

### 2. Check Package Installation
```bash
python -c "import torch; print('PyTorch:', torch.__version__)"
python -c "import streamlit; print('Streamlit:', streamlit.__version__)"
python -c "import librosa; print('Librosa:', librosa.__version__)"
```

### 3. Test Project Imports
```bash
python -c "import sys; sys.path.append('src'); from models import UNet; print('✅ Project imports work!')"
```

## 🎵 Running the Demo

### Method 1: Command Line
```bash
streamlit run demo/app_streamlit.py
```

### Method 2: VS Code
1. Open `demo/app_streamlit.py` in VS Code
2. Right-click → "Run Python File in Terminal"
3. Or press `F5` to debug

### Method 3: Python Module
```bash
python -m streamlit run demo/app_streamlit.py
```

## 📁 Project Structure After Installation

```
instrument-separator/
├── src/                    # Source code (installed as package)
├── demo/                   # Streamlit demo
├── configs/                # Configuration files
├── tests/                  # Test suite
├── notebooks/              # Jupyter notebooks
├── samples/                # Sample audio files
└── requirements*.txt       # Dependency files
```

## 🚨 Common Issues

### Issue: "No module named 'src'"
**Solution**: Make sure you're in the project root directory
```bash
cd C:\Users\shiva\OneDrive\Desktop\dev\Instrument-Separator
pip install -e .
```

### Issue: "No checkpoints found" in demo
**Solution**: This is normal! The demo will work without trained models for testing the interface.

### Issue: Import errors in VS Code
**Solution**: Select the correct Python interpreter
1. Press `Ctrl+Shift+P`
2. Type "Python: Select Interpreter"
3. Choose the Python version with installed packages

## 🎯 Next Steps

1. **Test the demo**: Upload an audio file and see the interface
2. **Train a model**: `python scripts/train.py --config configs/exp.yaml`
3. **Explore notebooks**: Open `notebooks/00_explore_dataset.ipynb`
4. **Run tests**: `pytest tests/` (if you installed test dependencies)

## 💡 Tips

- Start with the minimal installation to get the demo working
- Add optional packages as needed for specific features
- Use virtual environments to avoid conflicts
- Check the logs if something doesn't work
