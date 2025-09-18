#!/usr/bin/env python3
"""Test script to verify installation and basic functionality."""

import sys
import os
import traceback

def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")
    
    try:
        # Test core imports
        import torch
        import torchaudio
        import numpy as np
        import librosa
        import soundfile as sf
        print("✓ Core dependencies imported successfully")
        
        # Test project imports
        sys.path.append('src')
        from data import MUSDB18Dataset, AudioDataset, AudioAugmentation
        from models import UNet, WaveUNet, create_unet_from_config
        from metrics import compute_sdr, compute_si_snr, compute_snr
        from utils import setup_logging, load_config, get_device
        print("✓ Project modules imported successfully")
        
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

def test_metrics():
    """Test metrics computation."""
    print("\nTesting metrics...")
    
    try:
        sys.path.append('src')
        from metrics import compute_sdr, compute_si_snr, compute_snr
        import torch
        
        # Create dummy data
        estimated = torch.randn(2, 2, 44100)
        target = torch.randn(2, 2, 44100)
        
        # Test metrics
        sdr = compute_sdr(estimated, target)
        si_snr = compute_si_snr(estimated, target)
        snr = compute_snr(estimated, target)
        
        assert sdr.shape == (2,), f"Expected SDR shape (2,), got {sdr.shape}"
        assert si_snr.shape == (2,), f"Expected SI-SNR shape (2,), got {si_snr.shape}"
        assert snr.shape == (2,), f"Expected SNR shape (2,), got {snr.shape}"
        
        print("✓ Metrics computation successful")
        return True
        
    except Exception as e:
        print(f"✗ Metrics error: {e}")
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

def main():
    """Run all tests."""
    print("Instrument Separator - Installation Test")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_model_creation,
        test_metrics,
        test_augmentations,
        test_config_loading,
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
        print("🎉 All tests passed! Installation is successful.")
        return 0
    else:
        print("❌ Some tests failed. Please check the errors above.")
        return 1

if __name__ == '__main__':
    sys.exit(main())
