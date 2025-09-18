"""Utility functions for the instrument separator project."""

import os
import json
import logging
import random
from pathlib import Path
from typing import Dict, Any, Optional, Union

import torch
import numpy as np
import yaml
from omegaconf import OmegaConf


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Setup logging configuration.
    
    Args:
        level: Logging level
        
    Returns:
        Configured logger
    """
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('logs/instrument_separator.log')
        ]
    )
    
    return logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def save_config(config: Dict[str, Any], save_path: str) -> None:
    """Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary
        save_path: Path to save configuration
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    with open(save_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, indent=2)


def set_seed(seed: int) -> None:
    """Set random seed for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_parameters(model: torch.nn.Module) -> int:
    """Count the number of trainable parameters in a model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_device() -> torch.device:
    """Get the best available device (GPU or CPU).
    
    Returns:
        PyTorch device
    """
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    save_path: str,
    **kwargs
) -> None:
    """Save model checkpoint.
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        epoch: Current epoch
        loss: Current loss value
        save_path: Path to save checkpoint
        **kwargs: Additional data to save
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        **kwargs
    }
    
    torch.save(checkpoint, save_path)


def load_checkpoint(
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    checkpoint_path: str,
    device: torch.device
) -> Dict[str, Any]:
    """Load model checkpoint.
    
    Args:
        model: PyTorch model
        optimizer: Optimizer (optional)
        checkpoint_path: Path to checkpoint file
        device: Device to load checkpoint on
        
    Returns:
        Checkpoint data
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return checkpoint


def create_experiment_dir(base_dir: str, experiment_name: str) -> str:
    """Create experiment directory with timestamp.
    
    Args:
        base_dir: Base directory for experiments
        experiment_name: Name of the experiment
        
    Returns:
        Path to experiment directory
    """
    from datetime import datetime
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = os.path.join(base_dir, f"{experiment_name}_{timestamp}")
    
    os.makedirs(exp_dir, exist_ok=True)
    os.makedirs(os.path.join(exp_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(exp_dir, "logs"), exist_ok=True)
    os.makedirs(os.path.join(exp_dir, "samples"), exist_ok=True)
    
    return exp_dir


def save_audio(
    audio: torch.Tensor,
    sample_rate: int,
    save_path: str,
    normalize: bool = True
) -> None:
    """Save audio tensor to file.
    
    Args:
        audio: Audio tensor (channels, samples)
        sample_rate: Sample rate
        save_path: Path to save audio
        normalize: Whether to normalize audio
    """
    import soundfile as sf
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Convert to numpy
    audio_np = audio.detach().cpu().numpy()
    
    # Normalize if requested
    if normalize:
        audio_np = audio_np / (np.max(np.abs(audio_np)) + 1e-8)
    
    # Save audio
    sf.write(save_path, audio_np.T, sample_rate)


def load_audio(
    audio_path: str,
    sample_rate: int = 44100,
    mono: bool = False
) -> torch.Tensor:
    """Load audio file as tensor.
    
    Args:
        audio_path: Path to audio file
        sample_rate: Target sample rate
        mono: Whether to convert to mono
        
    Returns:
        Audio tensor (channels, samples)
    """
    import librosa
    
    audio, sr = librosa.load(audio_path, sr=sample_rate, mono=mono)
    
    if audio.ndim == 1:
        audio = audio.reshape(1, -1)
    
    return torch.from_numpy(audio).float()


def compute_stft(
    audio: torch.Tensor,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: Optional[int] = None
) -> torch.Tensor:
    """Compute STFT of audio tensor.
    
    Args:
        audio: Audio tensor (channels, samples)
        n_fft: FFT size
        hop_length: Hop length
        win_length: Window length
        
    Returns:
        Complex STFT tensor (channels, freq, time)
    """
    if win_length is None:
        win_length = n_fft
    
    stft_list = []
    for ch in range(audio.shape[0]):
        stft = torch.stft(
            audio[ch],
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=torch.hann_window(win_length),
            return_complex=True
        )
        stft_list.append(stft)
    
    return torch.stack(stft_list, dim=0)


def compute_istft(
    stft: torch.Tensor,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: Optional[int] = None
) -> torch.Tensor:
    """Compute inverse STFT.
    
    Args:
        stft: Complex STFT tensor (channels, freq, time)
        n_fft: FFT size
        hop_length: Hop length
        win_length: Window length
        
    Returns:
        Audio tensor (channels, samples)
    """
    if win_length is None:
        win_length = n_fft
    
    audio_list = []
    for ch in range(stft.shape[0]):
        audio = torch.istft(
            stft[ch],
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=torch.hann_window(win_length)
        )
        audio_list.append(audio)
    
    return torch.stack(audio_list, dim=0)


def format_time(seconds: float) -> str:
    """Format time in seconds to human readable string.
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted time string
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    else:
        return f"{minutes:02d}:{seconds:02d}"


def get_model_size_mb(model: torch.nn.Module) -> float:
    """Get model size in megabytes.
    
    Args:
        model: PyTorch model
        
    Returns:
        Model size in MB
    """
    param_size = 0
    buffer_size = 0
    
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_all_mb = (param_size + buffer_size) / 1024**2
    return size_all_mb


class EarlyStopping:
    """Early stopping utility to prevent overfitting."""
    
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = 'min'
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
        if mode == 'min':
            self.monitor_op = np.less
            self.min_delta *= -1
        else:
            self.monitor_op = np.greater
    
    def __call__(self, score: float) -> bool:
        """Check if training should stop early.
        
        Args:
            score: Current validation score
            
        Returns:
            True if training should stop
        """
        if self.best_score is None:
            self.best_score = score
        elif self.monitor_op(score, self.best_score + self.min_delta):
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop
