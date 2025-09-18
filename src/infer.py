"""Inference script for instrument separator models."""

import os
import argparse
import logging
from pathlib import Path
from typing import Dict, Any, Optional, Union

import torch
import numpy as np
import soundfile as sf
import librosa
from tqdm import tqdm

from .models import UNet, WaveUNet, create_unet_from_config, create_waveunet_from_config
from .utils import setup_logging, load_config, get_device, load_checkpoint, load_audio, save_audio


class AudioSeparator:
    """Audio separation inference class."""
    
    def __init__(self, model: torch.nn.Module, config: Dict[str, Any], device: torch.device):
        self.model = model
        self.config = config
        self.device = device
        self.model.eval()
        
        # Audio parameters
        self.sample_rate = config['data']['sample_rate']
        self.n_fft = config['data']['n_fft']
        self.hop_len = config['data']['hop_len']
        self.frame_len = config['data']['frame_len']
    
    def separate_file(
        self, 
        input_path: str, 
        output_dir: str,
        save_stems: bool = True,
        save_mixture: bool = True
    ) -> Dict[str, str]:
        """Separate audio file into stems.
        
        Args:
            input_path: Path to input audio file
            output_dir: Directory to save separated stems
            save_stems: Whether to save individual stems
            save_mixture: Whether to save mixture
            
        Returns:
            Dictionary with paths to separated files
        """
        # Load audio
        audio = load_audio(input_path, self.sample_rate, mono=False)
        
        # Separate audio
        separated = self.separate_audio(audio)
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Get base filename
        base_name = Path(input_path).stem
        
        # Save separated stems
        output_paths = {}
        
        if save_mixture:
            mixture_path = os.path.join(output_dir, f"{base_name}_mixture.wav")
            save_audio(audio, self.sample_rate, mixture_path)
            output_paths['mixture'] = mixture_path
        
        if save_stems:
            # Save drums
            drums_path = os.path.join(output_dir, f"{base_name}_drums.wav")
            save_audio(separated['drums'], self.sample_rate, drums_path)
            output_paths['drums'] = drums_path
            
            # Save accompaniment
            accompaniment_path = os.path.join(output_dir, f"{base_name}_accompaniment.wav")
            save_audio(separated['accompaniment'], self.sample_rate, accompaniment_path)
            output_paths['accompaniment'] = accompaniment_path
        
        return output_paths
    
    def separate_audio(self, audio: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Separate audio tensor into stems.
        
        Args:
            audio: Audio tensor (channels, samples)
            
        Returns:
            Dictionary with separated stems
        """
        with torch.no_grad():
            if self.config['model']['name'] == 'unet':
                return self._unet_separate(audio)
            else:
                return self._waveunet_separate(audio)
    
    def _unet_separate(self, audio: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Separate using U-Net (STFT domain)."""
        # Compute STFT
        mixture_stft = self._compute_stft(audio.unsqueeze(0))
        
        # Process magnitude
        mixture_mag = torch.abs(mixture_stft)
        estimated_mag = self.model(mixture_mag)
        
        # Reconstruct complex STFT
        estimated_stft = estimated_mag * torch.exp(1j * torch.angle(mixture_stft))
        
        # Convert back to time domain
        drums_stft = estimated_stft[:, 0:1]
        accompaniment_stft = estimated_stft[:, 1:2]
        
        drums = self._compute_istft(drums_stft)
        accompaniment = self._compute_istft(accompaniment_stft)
        
        return {
            'drums': drums.squeeze(0),
            'accompaniment': accompaniment.squeeze(0)
        }
    
    def _waveunet_separate(self, audio: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Separate using Wave-U-Net (time domain)."""
        with torch.no_grad():
            estimated = self.model(audio.unsqueeze(0))
            
            drums = estimated[:, 0:1].squeeze(0)
            accompaniment = estimated[:, 1:2].squeeze(0)
            
            return {
                'drums': drums,
                'accompaniment': accompaniment
            }
    
    def _compute_stft(self, audio: torch.Tensor) -> torch.Tensor:
        """Compute STFT of audio tensor."""
        stft_list = []
        for ch in range(audio.shape[1]):
            stft = torch.stft(
                audio[0, ch],
                n_fft=self.n_fft,
                hop_length=self.hop_len,
                win_length=self.frame_len,
                window=torch.hann_window(self.frame_len),
                return_complex=True
            )
            stft_list.append(stft)
        
        return torch.stack(stft_list, dim=0).unsqueeze(0)
    
    def _compute_istft(self, stft: torch.Tensor) -> torch.Tensor:
        """Compute inverse STFT."""
        audio_list = []
        for ch in range(stft.shape[1]):
            audio = torch.istft(
                stft[0, ch],
                n_fft=self.n_fft,
                hop_length=self.hop_len,
                win_length=self.frame_len,
                window=torch.hann_window(self.frame_len)
            )
            audio_list.append(audio)
        
        return torch.stack(audio_list, dim=0).unsqueeze(0)
    
    def separate_batch(
        self, 
        audio_files: list, 
        output_dir: str,
        save_stems: bool = True
    ) -> Dict[str, Dict[str, str]]:
        """Separate multiple audio files.
        
        Args:
            audio_files: List of audio file paths
            output_dir: Directory to save separated stems
            save_stems: Whether to save individual stems
            
        Returns:
            Dictionary with results for each file
        """
        results = {}
        
        for audio_file in tqdm(audio_files, desc="Separating audio files"):
            try:
                file_results = self.separate_file(audio_file, output_dir, save_stems)
                results[audio_file] = file_results
            except Exception as e:
                logging.error(f"Failed to separate {audio_file}: {e}")
                results[audio_file] = None
        
        return results


def create_audio_visualization(
    mixture: torch.Tensor,
    separated: Dict[str, torch.Tensor],
    output_path: str,
    sample_rate: int = 44100
) -> None:
    """Create visualization of separated audio.
    
    Args:
        mixture: Mixture audio tensor
        separated: Dictionary of separated stems
        output_path: Path to save visualization
        sample_rate: Sample rate
    """
    import matplotlib.pyplot as plt
    
    # Convert to numpy
    mixture_np = mixture.numpy()
    drums_np = separated['drums'].numpy()
    accompaniment_np = separated['accompaniment'].numpy()
    
    # Create time axis
    duration = mixture_np.shape[1] / sample_rate
    time = np.linspace(0, duration, mixture_np.shape[1])
    
    # Create subplots
    fig, axes = plt.subplots(3, 1, figsize=(12, 8))
    
    # Plot mixture
    axes[0].plot(time, mixture_np[0], label='Left', alpha=0.7)
    axes[0].plot(time, mixture_np[1], label='Right', alpha=0.7)
    axes[0].set_title('Mixture')
    axes[0].set_ylabel('Amplitude')
    axes[0].legend()
    axes[0].grid(True)
    
    # Plot drums
    axes[1].plot(time, drums_np[0], label='Left', alpha=0.7)
    axes[1].plot(time, drums_np[1], label='Right', alpha=0.7)
    axes[1].set_title('Drums')
    axes[1].set_ylabel('Amplitude')
    axes[1].legend()
    axes[1].grid(True)
    
    # Plot accompaniment
    axes[2].plot(time, accompaniment_np[0], label='Left', alpha=0.7)
    axes[2].plot(time, accompaniment_np[1], label='Right', alpha=0.7)
    axes[2].set_title('Accompaniment')
    axes[2].set_xlabel('Time (s)')
    axes[2].set_ylabel('Amplitude')
    axes[2].legend()
    axes[2].grid(True)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def main():
    """Main inference function."""
    parser = argparse.ArgumentParser(description='Separate audio using trained model')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--input', type=str, required=True, help='Path to input audio file or directory')
    parser.add_argument('--output', type=str, required=True, help='Output directory for separated stems')
    parser.add_argument('--visualize', action='store_true', help='Create visualization plots')
    parser.add_argument('--batch', action='store_true', help='Process multiple files')
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging('INFO')
    
    # Load configuration
    config = load_config(args.config)
    
    # Setup device
    device = get_device()
    
    # Load model
    if config['model']['name'] == 'unet':
        model = create_unet_from_config(config['model'])
    elif config['model']['name'] == 'waveunet':
        model = create_waveunet_from_config(config['model'])
    else:
        raise ValueError(f"Unknown model: {config['model']['name']}")
    
    # Load checkpoint
    checkpoint = load_checkpoint(model, None, args.checkpoint, device)
    model.to(device)
    
    # Create separator
    separator = AudioSeparator(model, config, device)
    
    # Process input
    if args.batch:
        # Process directory
        input_path = Path(args.input)
        if input_path.is_dir():
            audio_files = list(input_path.glob('*.wav')) + list(input_path.glob('*.mp3'))
            audio_files = [str(f) for f in audio_files]
        else:
            audio_files = [args.input]
        
        logger.info(f"Processing {len(audio_files)} audio files...")
        results = separator.separate_batch(audio_files, args.output, save_stems=True)
        
        # Log results
        successful = sum(1 for r in results.values() if r is not None)
        logger.info(f"Successfully processed {successful}/{len(audio_files)} files")
        
    else:
        # Process single file
        logger.info(f"Processing {args.input}...")
        results = separator.separate_file(args.input, args.output, save_stems=True)
        
        if results:
            logger.info("Separation completed successfully!")
            for stem, path in results.items():
                logger.info(f"{stem}: {path}")
            
            # Create visualization if requested
            if args.visualize:
                logger.info("Creating visualization...")
                
                # Load original audio
                audio = load_audio(args.input, config['data']['sample_rate'], mono=False)
                
                # Load separated stems
                separated = {
                    'drums': load_audio(results['drums'], config['data']['sample_rate'], mono=False),
                    'accompaniment': load_audio(results['accompaniment'], config['data']['sample_rate'], mono=False)
                }
                
                # Create visualization
                viz_path = os.path.join(args.output, f"{Path(args.input).stem}_visualization.png")
                create_audio_visualization(
                    audio, separated, viz_path, config['data']['sample_rate']
                )
                logger.info(f"Visualization saved to {viz_path}")
        else:
            logger.error("Separation failed!")


if __name__ == '__main__':
    main()
