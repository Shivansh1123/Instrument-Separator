"""Tests for inference functionality."""

import pytest
import torch
import numpy as np
import tempfile
import os
from unittest.mock import Mock, patch

# Add src to path
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from infer import AudioSeparator
from models import UNet, WaveUNet


class TestAudioSeparator:
    """Test AudioSeparator class."""
    
    def test_init(self):
        """Test AudioSeparator initialization."""
        model = Mock()
        config = {
            'model': {'name': 'unet'},
            'data': {
                'sample_rate': 44100,
                'n_fft': 2048,
                'hop_len': 512,
                'frame_len': 2048
            }
        }
        device = torch.device('cpu')
        
        separator = AudioSeparator(model, config, device)
        
        assert separator.model == model
        assert separator.config == config
        assert separator.device == device
        assert separator.sample_rate == 44100
    
    def test_unet_separate(self):
        """Test U-Net separation."""
        # Mock model
        model = Mock()
        model.return_value = torch.randn(1, 2, 1025, 129)  # Mock magnitude output
        
        config = {
            'model': {'name': 'unet'},
            'data': {
                'sample_rate': 44100,
                'n_fft': 2048,
                'hop_len': 512,
                'frame_len': 2048
            }
        }
        device = torch.device('cpu')
        
        separator = AudioSeparator(model, config, device)
        
        # Test audio
        audio = torch.randn(2, 44100)
        
        with patch.object(separator, '_compute_stft') as mock_stft, \
             patch.object(separator, '_compute_istft') as mock_istft:
            
            # Mock STFT computation
            mock_stft.return_value = torch.randn(1, 2, 1025, 129) + 1j * torch.randn(1, 2, 1025, 129)
            
            # Mock ISTFT computation
            mock_istft.side_effect = [
                torch.randn(1, 1, 44100),  # drums
                torch.randn(1, 1, 44100)   # accompaniment
            ]
            
            result = separator._unet_separate(audio)
            
            # Check result structure
            assert 'drums' in result
            assert 'accompaniment' in result
            assert result['drums'].shape == (2, 44100)
            assert result['accompaniment'].shape == (2, 44100)
    
    def test_waveunet_separate(self):
        """Test Wave-U-Net separation."""
        # Mock model
        model = Mock()
        model.return_value = torch.randn(1, 2, 44100)  # Mock output
        
        config = {
            'model': {'name': 'waveunet'},
            'data': {
                'sample_rate': 44100,
                'n_fft': 2048,
                'hop_len': 512,
                'frame_len': 2048
            }
        }
        device = torch.device('cpu')
        
        separator = AudioSeparator(model, config, device)
        
        # Test audio
        audio = torch.randn(2, 44100)
        
        result = separator._waveunet_separate(audio)
        
        # Check result structure
        assert 'drums' in result
        assert 'accompaniment' in result
        assert result['drums'].shape == (2, 44100)
        assert result['accompaniment'].shape == (2, 44100)
    
    def test_separate_audio(self):
        """Test audio separation."""
        # Mock model
        model = Mock()
        model.return_value = torch.randn(1, 2, 44100)
        
        config = {
            'model': {'name': 'waveunet'},
            'data': {
                'sample_rate': 44100,
                'n_fft': 2048,
                'hop_len': 512,
                'frame_len': 2048
            }
        }
        device = torch.device('cpu')
        
        separator = AudioSeparator(model, config, device)
        
        # Test audio
        audio = torch.randn(2, 44100)
        
        result = separator.separate_audio(audio)
        
        # Check result structure
        assert 'drums' in result
        assert 'accompaniment' in result
        assert result['drums'].shape == (2, 44100)
        assert result['accompaniment'].shape == (2, 44100)
    
    def test_compute_stft(self):
        """Test STFT computation."""
        model = Mock()
        config = {
            'model': {'name': 'unet'},
            'data': {
                'sample_rate': 44100,
                'n_fft': 2048,
                'hop_len': 512,
                'frame_len': 2048
            }
        }
        device = torch.device('cpu')
        
        separator = AudioSeparator(model, config, device)
        
        # Test audio
        audio = torch.randn(1, 2, 44100)
        
        stft = separator._compute_stft(audio)
        
        # Check output shape
        assert stft.shape == (1, 2, 1025, 87)  # (batch, channels, freq, time)
        assert torch.is_complex(stft)
    
    def test_compute_istft(self):
        """Test inverse STFT computation."""
        model = Mock()
        config = {
            'model': {'name': 'unet'},
            'data': {
                'sample_rate': 44100,
                'n_fft': 2048,
                'hop_len': 512,
                'frame_len': 2048
            }
        }
        device = torch.device('cpu')
        
        separator = AudioSeparator(model, config, device)
        
        # Test STFT
        stft = torch.randn(1, 1, 1025, 87) + 1j * torch.randn(1, 1, 1025, 87)
        
        audio = separator._compute_istft(stft)
        
        # Check output shape
        assert audio.shape == (1, 1, 44100)  # (batch, channels, samples)
        assert audio.dtype == torch.float32


class TestInferenceIntegration:
    """Test inference integration."""
    
    def test_separate_file(self):
        """Test file separation."""
        # Mock model
        model = Mock()
        model.return_value = torch.randn(1, 2, 44100)
        
        config = {
            'model': {'name': 'waveunet'},
            'data': {
                'sample_rate': 44100,
                'n_fft': 2048,
                'hop_len': 512,
                'frame_len': 2048
            }
        }
        device = torch.device('cpu')
        
        separator = AudioSeparator(model, config, device)
        
        # Create temporary audio file
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
            # Create dummy audio data
            audio_data = np.random.randn(2, 44100).astype(np.float32)
            import soundfile as sf
            sf.write(tmp_file.name, audio_data.T, 44100)
            
            try:
                # Test separation
                with patch.object(separator, 'separate_audio') as mock_separate:
                    mock_separate.return_value = {
                        'drums': torch.randn(2, 44100),
                        'accompaniment': torch.randn(2, 44100)
                    }
                    
                    result = separator.separate_file(tmp_file.name, 'test_output')
                    
                    # Check result
                    assert 'drums' in result
                    assert 'accompaniment' in result
                    assert os.path.exists(result['drums'])
                    assert os.path.exists(result['accompaniment'])
                    
                    # Clean up
                    os.unlink(result['drums'])
                    os.unlink(result['accompaniment'])
                    
            finally:
                # Clean up temporary file
                os.unlink(tmp_file.name)
    
    def test_separate_batch(self):
        """Test batch separation."""
        # Mock model
        model = Mock()
        model.return_value = torch.randn(1, 2, 44100)
        
        config = {
            'model': {'name': 'waveunet'},
            'data': {
                'sample_rate': 44100,
                'n_fft': 2048,
                'hop_len': 512,
                'frame_len': 2048
            }
        }
        device = torch.device('cpu')
        
        separator = AudioSeparator(model, config, device)
        
        # Create temporary audio files
        audio_files = []
        for i in range(3):
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
                audio_data = np.random.randn(2, 44100).astype(np.float32)
                import soundfile as sf
                sf.write(tmp_file.name, audio_data.T, 44100)
                audio_files.append(tmp_file.name)
        
        try:
            # Test batch separation
            with patch.object(separator, 'separate_audio') as mock_separate:
                mock_separate.return_value = {
                    'drums': torch.randn(2, 44100),
                    'accompaniment': torch.randn(2, 44100)
                }
                
                result = separator.separate_batch(audio_files, 'test_output')
                
                # Check result
                assert len(result) == 3
                for file_path, file_result in result.items():
                    assert file_result is not None
                    assert 'drums' in file_result
                    assert 'accompaniment' in file_result
                    
        finally:
            # Clean up temporary files
            for file_path in audio_files:
                if os.path.exists(file_path):
                    os.unlink(file_path)


if __name__ == '__main__':
    pytest.main([__file__])
