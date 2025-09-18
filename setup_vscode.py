#!/usr/bin/env python3
"""VS Code Setup Script for Instrument Separator"""

import subprocess
import sys
import os

def run_command(command, description):
    """Run a command and print the result."""
    print(f"\n🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully!")
        if result.stdout:
            print(f"Output: {result.stdout}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed!")
        print(f"Error: {e.stderr}")
        return False

def main():
    """Main setup function."""
    print("🎵 Instrument Separator - VS Code Setup")
    print("=" * 50)
    
    # Check if we're in the right directory
    if not os.path.exists("requirements.txt"):
        print("❌ Please run this script from the project root directory!")
        return 1
    
    # Step 1: Install dependencies
    if not run_command("python -m pip install --upgrade pip", "Upgrading pip"):
        return 1
    
    if not run_command("python -m pip install -r requirements.txt", "Installing dependencies"):
        return 1
    
    # Step 2: Install project in development mode
    if not run_command("pip install -e .", "Installing project in development mode"):
        return 1
    
    # Step 3: Test installation
    if not run_command("python test_installation.py", "Testing installation"):
        print("⚠️  Installation test failed, but continuing...")
    
    # Step 4: Create necessary directories
    print("\n🔄 Creating necessary directories...")
    os.makedirs("runs", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    os.makedirs("data", exist_ok=True)
    os.makedirs("evaluations", exist_ok=True)
    print("✅ Directories created!")
    
    print("\n" + "=" * 50)
    print("🎉 Setup completed successfully!")
    print("\nNext steps:")
    print("1. Download MUSDB18 dataset and place in data/ directory")
    print("2. Run the demo: streamlit run demo/app_streamlit.py")
    print("3. Or train a model: python scripts/train.py --config configs/exp.yaml")
    print("\nFor VS Code users:")
    print("- Install Python extension")
    print("- Select Python interpreter (Ctrl+Shift+P > Python: Select Interpreter)")
    print("- Open demo/app_streamlit.py and run it")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
