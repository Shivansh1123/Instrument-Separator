#!/usr/bin/env python3
"""Basic test script to verify core functionality."""

import sys
import os
import traceback

def test_imports():
    """Test that core modules can be imported."""
    print("Testing core imports...")
    
    try:
        # Test core dependencies
        import torch
        import torchaudio
        import numpy as np
        import librosa
        import soundfile as sf
        import streamlit
        print("✓ Core dependencies imported successfully")
        
        # Test project imports
        sys.path.append('src')
        from models import UNet, WaveUNet, create_unet_from_config
        from utils import setup_logging, load_config, get_device
        print("✓ Project modules imported successfully")
        
        # Try to import augmentations (optional due to musdb dependency)
        try:
            from data.augmentations import AudioAugmentation
            print("✓ Augmentations imported successfully")
        except ImportError as e:
            if "musdb" in str(e):
                print("⚠ Augmentations skipped (musdb not available)")
            else:
                raise e
        
        return True
        
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False
    except Exception as e:
        print(f"✗ Unexpected error: {e}")
        return False

def test_model_creation():
    """Test model creation and basic functionality."""
    print("\nTesting model creation...")
    
    try:
        sys.path.append('src')
        from models import create_unet_from_config
        
        # Test U-Net creation
        config = {
            'architecture': {
                'input_channels': 2,
                'output_channels': 2,
                'base_channels': 32,
                'depth': 3,
                'kernel_size': 3,
                'stride': 1,
                'padding': 1,
                'use_batchnorm': True,
                'use_dropout': True,
                'dropout_rate': 0.2
            }
        }
        
        model = create_unet_from_config(config)
        print("✓ U-Net model created successfully")
        
        # Test forward pass
        import torch
        dummy_input = torch.randn(1, 2, 64, 64)
        with torch.no_grad():
            output = model(dummy_input)
        
        assert output.shape == (1, 2, 64, 64), f"Expected shape (1, 2, 64, 64), got {output.shape}"
        print("✓ Model forward pass successful")
        
        return True
        
    except Exception as e:
        print(f"✗ Model creation error: {e}")
        traceback.print_exc()
        return False

def test_augmentations():
    """Test audio augmentations."""
    print("\nTesting augmentations...")
    
    try:
        sys.path.append('src')
        from data.augmentations import AudioAugmentation
        import torch
        
        # Create augmentation
        aug = AudioAugmentation(probability=1.0)
        
        # Test augmentation
        audio = torch.randn(2, 44100)
        augmented = aug(audio)
        
        assert augmented.shape == audio.shape, f"Expected shape {audio.shape}, got {augmented.shape}"
        print("✓ Audio augmentation successful")
        
        return True
        
    except ImportError as e:
        if "musdb" in str(e):
            print("⚠ Augmentations skipped (musdb not available)")
            return True  # Don't fail CI for missing optional dependency
        else:
            print(f"✗ Augmentation error: {e}")
            traceback.print_exc()
            return False
    except Exception as e:
        print(f"✗ Augmentation error: {e}")
        traceback.print_exc()
        return False

def test_config_loading():
    """Test configuration loading."""
    print("\nTesting configuration...")
    
    try:
        sys.path.append('src')
        from utils import load_config
        
        # Test config loading
        config = load_config('configs/exp.yaml')
        
        assert 'model' in config, "Config missing 'model' section"
        assert 'data' in config, "Config missing 'data' section"
        assert 'training' in config, "Config missing 'training' section"
        
        print("✓ Configuration loading successful")
        return True
        
    except Exception as e:
        print(f"✗ Configuration error: {e}")
        traceback.print_exc()
        return False

def test_streamlit_demo():
    """Test that Streamlit demo can be imported."""
    print("\nTesting Streamlit demo...")
    
    try:
        # Test that the demo file can be imported
        sys.path.append('demo')
        import app_streamlit
        print("✓ Streamlit demo imports successfully")
        
        return True
        
    except Exception as e:
        print(f"✗ Streamlit demo error: {e}")
        traceback.print_exc()
        return False

def main():
    """Run all tests."""
    print("Instrument Separator - Basic Test")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_model_creation,
        test_augmentations,
        test_config_loading,
        test_streamlit_demo,
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
        print()
    
    print("=" * 50)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Ready to run the demo.")
        print("\nNext steps:")
        print("1. Run: streamlit run demo/app_streamlit.py")
        print("2. Open http://localhost:8501 in your browser")
        return 0
    else:
        print("❌ Some tests failed. Please check the errors above.")
        return 1

if __name__ == '__main__':
    sys.exit(main())
