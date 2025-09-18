"""Tests for dataset classes."""

import pytest
import torch
import numpy as np
from unittest.mock import Mock, patch
import tempfile
import os

# Add src to path
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data import MUSDB18Dataset, AudioDataset, create_data_loaders
from data.augmentations import AudioAugmentation, SpecAugment


class TestMUSDB18Dataset:
    """Test MUSDB18Dataset class."""
    
    def test_init(self):
        """Test dataset initialization."""
        with patch('musdb.DB') as mock_db:
            mock_db.return_value = []
            
            dataset = MUSDB18Dataset(
                data_dir="test_data",
                subset="train",
                sample_rate=44100,
                duration=30.0
            )
            
            assert dataset.data_dir == "test_data"
            assert dataset.subset == "train"
            assert dataset.sample_rate == 44100
            assert dataset.duration == 30.0
    
    def test_len(self):
        """Test dataset length."""
        with patch('musdb.DB') as mock_db:
            mock_tracks = [Mock() for _ in range(5)]
            mock_db.return_value = mock_tracks
            
            dataset = MUSDB18Dataset("test_data", "train")
            assert len(dataset) == 5
    
    @patch('musdb.DB')
    def test_getitem(self, mock_db):
        """Test dataset item retrieval."""
        # Mock track
        mock_track = Mock()
        mock_track.name = "test_track"
        mock_track.audio = np.random.randn(2, 44100).T  # (samples, channels)
        mock_track.duration = 1.0
        mock_track.rate = 44100
        
        # Mock sources
        mock_track.sources = {
            'drums': Mock(),
            'accompaniment': Mock()
        }
        mock_track.sources['drums'].audio = np.random.randn(2, 44100).T
        mock_track.sources['accompaniment'].audio = np.random.randn(2, 44100).T
        
        mock_db.return_value = [mock_track]
        
        dataset = MUSDB18Dataset("test_data", "train", duration=1.0)
        sample = dataset[0]
        
        # Check sample structure
        assert 'mixture' in sample
        assert 'drums' in sample
        assert 'accompaniment' in sample
        assert 'mixture_stft' in sample
        assert 'drums_stft' in sample
        assert 'accompaniment_stft' in sample
        assert 'track_id' in sample
        
        # Check tensor shapes
        assert sample['mixture'].shape == (2, 44100)  # (channels, samples)
        assert sample['drums'].shape == (2, 44100)
        assert sample['accompaniment'].shape == (2, 44100)
        assert sample['mixture_stft'].shape[0] == 2  # (channels, freq, time)


class TestAudioDataset:
    """Test AudioDataset class."""
    
    def test_init(self):
        """Test dataset initialization."""
        audio_files = ["file1.wav", "file2.wav"]
        dataset = AudioDataset(audio_files)
        
        assert dataset.audio_files == audio_files
        assert dataset.sample_rate == 44100
    
    @patch('librosa.load')
    def test_getitem(self, mock_load):
        """Test dataset item retrieval."""
        # Mock librosa.load
        mock_audio = np.random.randn(2, 44100)
        mock_load.return_value = (mock_audio, 44100)
        
        dataset = AudioDataset(["test.wav"])
        sample = dataset[0]
        
        # Check sample structure
        assert 'mixture' in sample
        assert 'mixture_stft' in sample
        assert 'file_path' in sample
        
        # Check tensor shapes
        assert sample['mixture'].shape == (2, 44100)
        assert sample['mixture_stft'].shape[0] == 2


class TestAudioAugmentation:
    """Test AudioAugmentation class."""
    
    def test_init(self):
        """Test augmentation initialization."""
        aug = AudioAugmentation()
        assert aug.noise_snr_range == (10, 30)
        assert aug.reverb_room_size_range == (0.1, 0.9)
        assert aug.pitch_shift_range == (-2, 2)
        assert aug.time_stretch_range == (0.9, 1.1)
        assert aug.probability == 0.5
    
    def test_call_single_audio(self):
        """Test augmentation with single audio."""
        aug = AudioAugmentation(probability=1.0)  # Always apply
        
        audio = torch.randn(2, 44100)
        augmented = aug(audio)
        
        assert augmented.shape == audio.shape
        assert isinstance(augmented, torch.Tensor)
    
    def test_call_multiple_audio(self):
        """Test augmentation with multiple audio."""
        aug = AudioAugmentation(probability=1.0)  # Always apply
        
        mixture = torch.randn(2, 44100)
        drums = torch.randn(2, 44100)
        accompaniment = torch.randn(2, 44100)
        
        aug_mixture, aug_drums, aug_accompaniment = aug(mixture, drums, accompaniment)
        
        assert aug_mixture.shape == mixture.shape
        assert aug_drums.shape == drums.shape
        assert aug_accompaniment.shape == accompaniment.shape
    
    def test_no_augmentation(self):
        """Test no augmentation when probability is 0."""
        aug = AudioAugmentation(probability=0.0)  # Never apply
        
        audio = torch.randn(2, 44100)
        augmented = aug(audio)
        
        # Should return original audio
        assert torch.allclose(augmented, audio)


class TestSpecAugment:
    """Test SpecAugment class."""
    
    def test_init(self):
        """Test spectrogram augmentation initialization."""
        spec_aug = SpecAugment()
        assert spec_aug.freq_mask_param == 27
        assert spec_aug.time_mask_param == 100
        assert spec_aug.num_freq_masks == 2
        assert spec_aug.num_time_masks == 2
    
    def test_call(self):
        """Test spectrogram augmentation."""
        spec_aug = SpecAugment()
        
        spectrogram = torch.randn(2, 128, 100)  # (channels, freq, time)
        augmented = spec_aug(spectrogram)
        
        assert augmented.shape == spectrogram.shape
        assert isinstance(augmented, torch.Tensor)


class TestDataLoaders:
    """Test data loader creation."""
    
    @patch('src.data.dataset.MUSDB18Dataset')
    def test_create_data_loaders(self, mock_dataset):
        """Test data loader creation."""
        # Mock dataset
        mock_dataset.return_value = Mock()
        
        train_loader, val_loader, test_loader = create_data_loaders(
            data_dir="test_data",
            batch_size=4,
            num_workers=0,  # Use 0 for testing
        )
        
        assert train_loader is not None
        assert val_loader is not None
        assert test_loader is not None
        
        # Check batch size
        assert train_loader.batch_size == 4
        assert val_loader.batch_size == 4
        assert test_loader.batch_size == 4


if __name__ == '__main__':
    pytest.main([__file__])
