"""Tests for model classes."""

import pytest
import torch
import numpy as np
import os

# Add src to path
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from models import UNet, WaveUNet, UNetSTFT, create_unet_from_config, create_waveunet_from_config


class TestUNet:
    """Test UNet class."""
    
    def test_init(self):
        """Test UNet initialization."""
        model = UNet(
            input_channels=2,
            output_channels=2,
            base_channels=64,
            depth=5
        )
        
        assert model.input_channels == 2
        assert model.output_channels == 2
        assert model.base_channels == 64
        assert model.depth == 5
    
    def test_forward(self):
        """Test UNet forward pass."""
        model = UNet(
            input_channels=2,
            output_channels=2,
            base_channels=32,
            depth=3
        )
        
        # Test input
        x = torch.randn(1, 2, 128, 128)  # (batch, channels, height, width)
        
        with torch.no_grad():
            output = model(x)
        
        # Check output shape
        assert output.shape == (1, 2, 128, 128)
        assert output.dtype == x.dtype
    
    def test_forward_different_sizes(self):
        """Test UNet with different input sizes."""
        model = UNet(
            input_channels=2,
            output_channels=2,
            base_channels=32,
            depth=3
        )
        
        # Test different input sizes
        sizes = [(64, 64), (128, 128), (256, 256)]
        
        for h, w in sizes:
            x = torch.randn(1, 2, h, w)
            with torch.no_grad():
                output = model(x)
            assert output.shape == (1, 2, h, w)
    
    def test_parameter_count(self):
        """Test parameter count."""
        model = UNet(
            input_channels=2,
            output_channels=2,
            base_channels=64,
            depth=5
        )
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        assert total_params > 0
        assert trainable_params > 0
        assert total_params == trainable_params  # All parameters should be trainable


class TestWaveUNet:
    """Test WaveUNet class."""
    
    def test_init(self):
        """Test WaveUNet initialization."""
        model = WaveUNet(
            input_channels=2,
            output_channels=2,
            kernel_size=15,
            stride=2,
            depth=6,
            channels=24
        )
        
        assert model.input_channels == 2
        assert model.output_channels == 2
        assert model.kernel_size == 15
        assert model.stride == 2
        assert model.depth == 6
        assert model.channels == 24
    
    def test_forward(self):
        """Test WaveUNet forward pass."""
        model = WaveUNet(
            input_channels=2,
            output_channels=2,
            kernel_size=15,
            stride=2,
            depth=4,
            channels=24
        )
        
        # Test input
        x = torch.randn(1, 2, 44100)  # (batch, channels, samples)
        
        with torch.no_grad():
            output = model(x)
        
        # Check output shape
        assert output.shape == (1, 2, 44100)
        assert output.dtype == x.dtype
    
    def test_forward_different_sizes(self):
        """Test WaveUNet with different input sizes."""
        model = WaveUNet(
            input_channels=2,
            output_channels=2,
            kernel_size=15,
            stride=2,
            depth=4,
            channels=24
        )
        
        # Test different input sizes
        sizes = [22050, 44100, 88200]
        
        for samples in sizes:
            x = torch.randn(1, 2, samples)
            with torch.no_grad():
                output = model(x)
            assert output.shape == (1, 2, samples)
    
    def test_parameter_count(self):
        """Test parameter count."""
        model = WaveUNet(
            input_channels=2,
            output_channels=2,
            kernel_size=15,
            stride=2,
            depth=6,
            channels=24
        )
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        assert total_params > 0
        assert trainable_params > 0
        assert total_params == trainable_params


class TestUNetSTFT:
    """Test UNetSTFT class."""
    
    def test_init(self):
        """Test UNetSTFT initialization."""
        model = UNetSTFT(
            input_channels=2,
            output_channels=2,
            base_channels=64,
            depth=5,
            n_fft=2048,
            hop_length=512
        )
        
        assert model.input_channels == 2
        assert model.output_channels == 2
        assert model.base_channels == 64
        assert model.depth == 5
        assert model.n_fft == 2048
        assert model.hop_length == 512
    
    def test_forward(self):
        """Test UNetSTFT forward pass."""
        model = UNetSTFT(
            input_channels=2,
            output_channels=2,
            base_channels=32,
            depth=3,
            n_fft=1024,
            hop_length=256
        )
        
        # Test input (complex STFT)
        x = torch.randn(1, 2, 513, 100) + 1j * torch.randn(1, 2, 513, 100)
        
        with torch.no_grad():
            output = model(x)
        
        # Check output shape
        assert output.shape == x.shape
        assert output.dtype == x.dtype
        assert torch.is_complex(output)


class TestModelCreation:
    """Test model creation from config."""
    
    def test_create_unet_from_config(self):
        """Test U-Net creation from config."""
        config = {
            'architecture': {
                'input_channels': 2,
                'output_channels': 2,
                'base_channels': 64,
                'depth': 5,
                'kernel_size': 3,
                'stride': 1,
                'padding': 1,
                'use_batchnorm': True,
                'use_dropout': True,
                'dropout_rate': 0.2
            }
        }
        
        model = create_unet_from_config(config)
        
        assert isinstance(model, UNet)
        assert model.input_channels == 2
        assert model.output_channels == 2
        assert model.base_channels == 64
        assert model.depth == 5
    
    def test_create_waveunet_from_config(self):
        """Test Wave-U-Net creation from config."""
        config = {
            'waveunet': {
                'input_channels': 2,
                'output_channels': 2,
                'kernel_size': 15,
                'stride': 2,
                'depth': 6,
                'channels': 24
            }
        }
        
        model = create_waveunet_from_config(config)
        
        assert isinstance(model, WaveUNet)
        assert model.input_channels == 2
        assert model.output_channels == 2
        assert model.kernel_size == 15
        assert model.stride == 2
        assert model.depth == 6
        assert model.channels == 24


class TestModelGradients:
    """Test model gradients."""
    
    def test_unet_gradients(self):
        """Test U-Net gradient flow."""
        model = UNet(
            input_channels=2,
            output_channels=2,
            base_channels=32,
            depth=3
        )
        
        x = torch.randn(1, 2, 64, 64, requires_grad=True)
        output = model(x)
        
        # Compute loss
        target = torch.randn_like(output)
        loss = torch.nn.functional.mse_loss(output, target)
        
        # Backward pass
        loss.backward()
        
        # Check gradients
        for name, param in model.named_parameters():
            if param.grad is not None:
                assert not torch.isnan(param.grad).any()
                assert not torch.isinf(param.grad).any()
    
    def test_waveunet_gradients(self):
        """Test Wave-U-Net gradient flow."""
        model = WaveUNet(
            input_channels=2,
            output_channels=2,
            kernel_size=15,
            stride=2,
            depth=4,
            channels=24
        )
        
        x = torch.randn(1, 2, 44100, requires_grad=True)
        output = model(x)
        
        # Compute loss
        target = torch.randn_like(output)
        loss = torch.nn.functional.mse_loss(output, target)
        
        # Backward pass
        loss.backward()
        
        # Check gradients
        for name, param in model.named_parameters():
            if param.grad is not None:
                assert not torch.isnan(param.grad).any()
                assert not torch.isinf(param.grad).any()


if __name__ == '__main__':
    pytest.main([__file__])
