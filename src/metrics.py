"""Evaluation metrics for music source separation."""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
import museval
import musdb


def compute_sdr(
    estimated: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-8
) -> torch.Tensor:
    """Compute Signal-to-Distortion Ratio (SDR).
    
    Args:
        estimated: Estimated signal (batch, channels, samples)
        target: Target signal (batch, channels, samples)
        eps: Small constant for numerical stability
        
    Returns:
        SDR values (batch,)
    """
    # Flatten spatial dimensions
    estimated_flat = estimated.view(estimated.shape[0], -1)
    target_flat = target.view(target.shape[0], -1)
    
    # Compute SDR for each sample in batch
    sdr_values = []
    for i in range(estimated.shape[0]):
        est = estimated_flat[i]
        tar = target_flat[i]
        
        # Compute signal power
        signal_power = torch.sum(tar ** 2)
        
        # Compute noise power (distortion)
        noise = est - tar
        noise_power = torch.sum(noise ** 2)
        
        # Compute SDR
        sdr = 10 * torch.log10((signal_power + eps) / (noise_power + eps))
        sdr_values.append(sdr)
    
    return torch.stack(sdr_values)


def compute_si_snr(
    estimated: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-8
) -> torch.Tensor:
    """Compute Scale-Invariant Signal-to-Noise Ratio (SI-SNR).
    
    Args:
        estimated: Estimated signal (batch, channels, samples)
        target: Target signal (batch, channels, samples)
        eps: Small constant for numerical stability
        
    Returns:
        SI-SNR values (batch,)
    """
    # Flatten spatial dimensions
    estimated_flat = estimated.view(estimated.shape[0], -1)
    target_flat = target.view(target.shape[0], -1)
    
    # Compute SI-SNR for each sample in batch
    si_snr_values = []
    for i in range(estimated.shape[0]):
        est = estimated_flat[i]
        tar = target_flat[i]
        
        # Compute optimal scaling factor
        dot_product = torch.sum(est * tar)
        target_power = torch.sum(tar ** 2)
        scaling = dot_product / (target_power + eps)
        
        # Scale target signal
        scaled_target = scaling * tar
        
        # Compute signal and noise
        signal = scaled_target
        noise = est - scaled_target
        
        # Compute SI-SNR
        signal_power = torch.sum(signal ** 2)
        noise_power = torch.sum(noise ** 2)
        
        si_snr = 10 * torch.log10((signal_power + eps) / (noise_power + eps))
        si_snr_values.append(si_snr)
    
    return torch.stack(si_snr_values)


def compute_snr(
    estimated: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-8
) -> torch.Tensor:
    """Compute Signal-to-Noise Ratio (SNR).
    
    Args:
        estimated: Estimated signal (batch, channels, samples)
        target: Target signal (batch, channels, samples)
        eps: Small constant for numerical stability
        
    Returns:
        SNR values (batch,)
    """
    # Flatten spatial dimensions
    estimated_flat = estimated.view(estimated.shape[0], -1)
    target_flat = target.view(target.shape[0], -1)
    
    # Compute SNR for each sample in batch
    snr_values = []
    for i in range(estimated.shape[0]):
        est = estimated_flat[i]
        tar = target_flat[i]
        
        # Compute signal power
        signal_power = torch.sum(tar ** 2)
        
        # Compute noise power
        noise = est - tar
        noise_power = torch.sum(noise ** 2)
        
        # Compute SNR
        snr = 10 * torch.log10((signal_power + eps) / (noise_power + eps))
        snr_values.append(snr)
    
    return torch.stack(snr_values)


def compute_snr_improvement(
    mixture: torch.Tensor,
    estimated: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-8
) -> torch.Tensor:
    """Compute SNR improvement over mixture.
    
    Args:
        mixture: Mixture signal (batch, channels, samples)
        estimated: Estimated signal (batch, channels, samples)
        target: Target signal (batch, channels, samples)
        eps: Small constant for numerical stability
        
    Returns:
        SNR improvement values (batch,)
    """
    # Compute SNR of mixture
    mixture_snr = compute_snr(mixture, target, eps)
    
    # Compute SNR of estimated signal
    estimated_snr = compute_snr(estimated, target, eps)
    
    # Compute improvement
    improvement = estimated_snr - mixture_snr
    
    return improvement


def compute_all_metrics(
    mixture: torch.Tensor,
    estimated: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-8
) -> Dict[str, torch.Tensor]:
    """Compute all evaluation metrics.
    
    Args:
        mixture: Mixture signal (batch, channels, samples)
        estimated: Estimated signal (batch, channels, samples)
        target: Target signal (batch, channels, samples)
        eps: Small constant for numerical stability
        
    Returns:
        Dictionary of metric values
    """
    metrics = {}
    
    # Compute individual metrics
    metrics['sdr'] = compute_sdr(estimated, target, eps)
    metrics['si_snr'] = compute_si_snr(estimated, target, eps)
    metrics['snr'] = compute_snr(estimated, target, eps)
    metrics['snr_improvement'] = compute_snr_improvement(mixture, estimated, target, eps)
    
    return metrics


def compute_spectral_metrics(
    estimated_stft: torch.Tensor,
    target_stft: torch.Tensor,
    eps: float = 1e-8
) -> Dict[str, torch.Tensor]:
    """Compute spectral domain metrics.
    
    Args:
        estimated_stft: Estimated STFT (batch, channels, freq, time)
        target_stft: Target STFT (batch, channels, freq, time)
        eps: Small constant for numerical stability
        
    Returns:
        Dictionary of spectral metric values
    """
    metrics = {}
    
    # Compute magnitude and phase
    est_mag = torch.abs(estimated_stft)
    tar_mag = torch.abs(target_stft)
    
    est_phase = torch.angle(estimated_stft)
    tar_phase = torch.angle(target_stft)
    
    # Magnitude MSE
    mag_mse = torch.mean((est_mag - tar_mag) ** 2, dim=[1, 2, 3])
    metrics['magnitude_mse'] = mag_mse
    
    # Phase MSE
    phase_diff = torch.abs(torch.sin(est_phase - tar_phase))
    phase_mse = torch.mean(phase_diff ** 2, dim=[1, 2, 3])
    metrics['phase_mse'] = phase_mse
    
    # Spectral convergence
    spectral_convergence = torch.norm(est_mag - tar_mag, dim=[1, 2, 3]) / torch.norm(tar_mag, dim=[1, 2, 3])
    metrics['spectral_convergence'] = spectral_convergence
    
    return metrics


def compute_musdb_metrics(
    estimated: torch.Tensor,
    target: torch.Tensor,
    sample_rate: int = 44100
) -> Dict[str, float]:
    """Compute metrics using MUSDB evaluation framework.
    
    Args:
        estimated: Estimated signal (channels, samples)
        target: Target signal (channels, samples)
        sample_rate: Sample rate
        
    Returns:
        Dictionary of MUSDB metrics
    """
    # Convert to numpy and transpose for museval
    estimated_np = estimated.detach().cpu().numpy().T
    target_np = target.detach().cpu().numpy().T
    
    # Compute metrics using museval
    metrics = museval.evaluate(
        target_np,
        estimated_np,
        sample_rate=sample_rate
    )
    
    return {
        'sdr': float(metrics['SDR']),
        'sir': float(metrics['SIR']),
        'sar': float(metrics['SAR']),
        'isr': float(metrics['ISR']),
    }


def compute_batch_metrics(
    mixture: torch.Tensor,
    estimated: torch.Tensor,
    target: torch.Tensor,
    estimated_stft: Optional[torch.Tensor] = None,
    target_stft: Optional[torch.Tensor] = None,
    eps: float = 1e-8
) -> Dict[str, torch.Tensor]:
    """Compute all metrics for a batch of samples.
    
    Args:
        mixture: Mixture signal (batch, channels, samples)
        estimated: Estimated signal (batch, channels, samples)
        target: Target signal (batch, channels, samples)
        estimated_stft: Estimated STFT (batch, channels, freq, time)
        target_stft: Target STFT (batch, channels, freq, time)
        eps: Small constant for numerical stability
        
    Returns:
        Dictionary of metric values
    """
    metrics = {}
    
    # Time domain metrics
    time_metrics = compute_all_metrics(mixture, estimated, target, eps)
    metrics.update(time_metrics)
    
    # Spectral domain metrics
    if estimated_stft is not None and target_stft is not None:
        spectral_metrics = compute_spectral_metrics(estimated_stft, target_stft, eps)
        metrics.update(spectral_metrics)
    
    return metrics


def aggregate_metrics(metrics: Dict[str, torch.Tensor]) -> Dict[str, float]:
    """Aggregate metrics across batch dimension.
    
    Args:
        metrics: Dictionary of metric tensors
        
    Returns:
        Dictionary of aggregated metrics
    """
    aggregated = {}
    
    for key, values in metrics.items():
        if isinstance(values, torch.Tensor):
            aggregated[f'{key}_mean'] = float(torch.mean(values))
            aggregated[f'{key}_std'] = float(torch.std(values))
            aggregated[f'{key}_min'] = float(torch.min(values))
            aggregated[f'{key}_max'] = float(torch.max(values))
        else:
            aggregated[key] = float(values)
    
    return aggregated


class MetricsTracker:
    """Track metrics during training and evaluation."""
    
    def __init__(self, metrics: List[str]):
        self.metrics = metrics
        self.reset()
    
    def reset(self):
        """Reset all tracked metrics."""
        self.values = {metric: [] for metric in self.metrics}
    
    def update(self, metrics_dict: Dict[str, torch.Tensor]):
        """Update metrics with new values.
        
        Args:
            metrics_dict: Dictionary of metric values
        """
        for metric in self.metrics:
            if metric in metrics_dict:
                self.values[metric].append(metrics_dict[metric].detach().cpu())
    
    def compute_averages(self) -> Dict[str, float]:
        """Compute average values for all metrics.
        
        Returns:
            Dictionary of average metric values
        """
        averages = {}
        for metric, values in self.values.items():
            if values:
                all_values = torch.cat(values)
                averages[metric] = float(torch.mean(all_values))
        return averages
    
    def compute_std(self) -> Dict[str, float]:
        """Compute standard deviation for all metrics.
        
        Returns:
            Dictionary of standard deviation values
        """
        stds = {}
        for metric, values in self.values.items():
            if values:
                all_values = torch.cat(values)
                stds[metric] = float(torch.std(all_values))
        return stds
