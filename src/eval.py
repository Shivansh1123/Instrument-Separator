"""Evaluation script for instrument separator models."""

import os
import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional

import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
import musdb
import museval
from tqdm import tqdm

from .models import UNet, WaveUNet, create_unet_from_config, create_waveunet_from_config
from .data import MUSDB18Dataset
from .metrics import compute_batch_metrics, aggregate_metrics, compute_musdb_metrics
from .utils import setup_logging, load_config, get_device, load_checkpoint


class BaselineEvaluator:
    """Evaluator for baseline models (Spleeter, Open-Unmix)."""
    
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load baseline model."""
        if self.model_name == 'spleeter':
            try:
                from spleeter.separator import Separator
                self.model = Separator('spleeter:2stems-16kHz')
            except ImportError:
                raise ImportError("Spleeter not installed. Install with: pip install spleeter")
        
        elif self.model_name == 'open_unmix':
            try:
                import openunmix
                self.model = openunmix.umx_sep()
            except ImportError:
                raise ImportError("Open-Unmix not installed. Install with: pip install openunmix")
    
    def separate(self, mixture: np.ndarray, sample_rate: int) -> Dict[str, np.ndarray]:
        """Separate mixture into sources.
        
        Args:
            mixture: Mixture audio (samples, channels)
            sample_rate: Sample rate
            
        Returns:
            Dictionary with separated sources
        """
        if self.model_name == 'spleeter':
            return self._spleeter_separate(mixture, sample_rate)
        elif self.model_name == 'open_unmix':
            return self._open_unmix_separate(mixture, sample_rate)
    
    def _spleeter_separate(self, mixture: np.ndarray, sample_rate: int) -> Dict[str, np.ndarray]:
        """Separate using Spleeter."""
        # Spleeter expects (samples, channels) format
        prediction = self.model.separate(mixture)
        
        # Extract drums and accompaniment
        sources = {}
        if 'drums' in prediction:
            sources['drums'] = prediction['drums']
        if 'other' in prediction:
            sources['accompaniment'] = prediction['other']
        elif 'accompaniment' in prediction:
            sources['accompaniment'] = prediction['accompaniment']
        
        return sources
    
    def _open_unmix_separate(self, mixture: np.ndarray, sample_rate: int) -> Dict[str, np.ndarray]:
        """Separate using Open-Unmix."""
        # Open-Unmix expects (channels, samples) format
        mixture_t = mixture.T
        
        # Separate drums
        drums = self.model(mixture_t, 'drums')
        
        # Separate accompaniment (other sources)
        accompaniment = self.model(mixture_t, 'other')
        
        return {
            'drums': drums.T,
            'accompaniment': accompaniment.T
        }


class ModelEvaluator:
    """Evaluator for trained models."""
    
    def __init__(self, model: torch.nn.Module, config: Dict[str, Any], device: torch.device):
        self.model = model
        self.config = config
        self.device = device
        self.model.eval()
    
    def separate(self, mixture: torch.Tensor) -> torch.Tensor:
        """Separate mixture into sources.
        
        Args:
            mixture: Mixture audio (channels, samples)
            
        Returns:
            Separated sources (output_channels, samples)
        """
        with torch.no_grad():
            if self.config['model']['name'] == 'unet':
                return self._unet_separate(mixture)
            else:
                return self._waveunet_separate(mixture)
    
    def _unet_separate(self, mixture: torch.Tensor) -> torch.Tensor:
        """Separate using U-Net (STFT domain)."""
        from .utils import compute_stft, compute_istft
        
        # Compute STFT
        mixture_stft = compute_stft(
            mixture.unsqueeze(0),
            n_fft=self.config['data']['n_fft'],
            hop_length=self.config['data']['hop_len'],
            win_length=self.config['data']['frame_len']
        )
        
        # Process magnitude
        mixture_mag = torch.abs(mixture_stft)
        estimated_mag = self.model(mixture_mag)
        
        # Reconstruct complex STFT
        estimated_stft = estimated_mag * torch.exp(1j * torch.angle(mixture_stft))
        
        # Convert back to time domain
        estimated_drums = compute_istft(
            estimated_stft[:, 0:1],
            n_fft=self.config['data']['n_fft'],
            hop_length=self.config['data']['hop_len'],
            win_length=self.config['data']['frame_len']
        )
        
        estimated_accompaniment = compute_istft(
            estimated_stft[:, 1:2],
            n_fft=self.config['data']['n_fft'],
            hop_length=self.config['data']['hop_len'],
            win_length=self.config['data']['frame_len']
        )
        
        # Concatenate sources
        estimated = torch.cat([estimated_drums, estimated_accompaniment], dim=1)
        
        return estimated.squeeze(0)
    
    def _waveunet_separate(self, mixture: torch.Tensor) -> torch.Tensor:
        """Separate using Wave-U-Net (time domain)."""
        with torch.no_grad():
            estimated = self.model(mixture.unsqueeze(0))
            return estimated.squeeze(0)


def evaluate_model(
    model: torch.nn.Module,
    test_loader: DataLoader,
    config: Dict[str, Any],
    device: torch.device,
    output_dir: str
) -> Dict[str, float]:
    """Evaluate trained model on test set.
    
    Args:
        model: Trained model
        test_loader: Test data loader
        config: Configuration dictionary
        device: Device to run evaluation on
        output_dir: Directory to save results
        
    Returns:
        Dictionary of evaluation metrics
    """
    evaluator = ModelEvaluator(model, config, device)
    
    all_metrics = []
    track_results = []
    
    logger = logging.getLogger(__name__)
    logger.info("Starting model evaluation...")
    
    for batch_idx, batch in enumerate(tqdm(test_loader, desc="Evaluating")):
        mixture = batch['mixture'].to(device)
        drums = batch['drums'].to(device)
        accompaniment = batch['accompaniment'].to(device)
        track_ids = batch['track_id']
        
        # Separate mixture
        estimated = evaluator.separate(mixture)
        
        # Compute metrics
        target = torch.cat([drums, accompaniment], dim=1)
        metrics = compute_batch_metrics(mixture, estimated, target)
        
        # Store metrics for each track
        for i, track_id in enumerate(track_ids):
            track_metrics = {key: values[i].item() for key, values in metrics.items()}
            track_metrics['track_id'] = track_id
            track_results.append(track_metrics)
        
        # Aggregate metrics
        all_metrics.append(metrics)
    
    # Compute overall metrics
    overall_metrics = {}
    for key in all_metrics[0].keys():
        values = torch.cat([m[key] for m in all_metrics])
        overall_metrics[key] = {
            'mean': float(torch.mean(values)),
            'std': float(torch.std(values)),
            'min': float(torch.min(values)),
            'max': float(torch.max(values))
        }
    
    # Save results
    os.makedirs(output_dir, exist_ok=True)
    
    # Save track-level results
    track_df = pd.DataFrame(track_results)
    track_df.to_csv(os.path.join(output_dir, 'track_results.csv'), index=False)
    
    # Save overall metrics
    with open(os.path.join(output_dir, 'overall_metrics.json'), 'w') as f:
        json.dump(overall_metrics, f, indent=2)
    
    logger.info(f"Evaluation completed. Results saved to {output_dir}")
    logger.info(f"Overall SDR: {overall_metrics['sdr']['mean']:.2f} ± {overall_metrics['sdr']['std']:.2f}")
    logger.info(f"Overall SI-SNR: {overall_metrics['si_snr']['mean']:.2f} ± {overall_metrics['si_snr']['std']:.2f}")
    logger.info(f"Overall SNR: {overall_metrics['snr']['mean']:.2f} ± {overall_metrics['snr']['std']:.2f}")
    
    return overall_metrics


def evaluate_baselines(
    test_loader: DataLoader,
    baselines: List[str],
    output_dir: str
) -> Dict[str, Dict[str, float]]:
    """Evaluate baseline models.
    
    Args:
        test_loader: Test data loader
        baselines: List of baseline model names
        output_dir: Directory to save results
        
    Returns:
        Dictionary of baseline results
    """
    baseline_results = {}
    
    logger = logging.getLogger(__name__)
    
    for baseline_name in baselines:
        logger.info(f"Evaluating baseline: {baseline_name}")
        
        try:
            baseline_evaluator = BaselineEvaluator(baseline_name)
            baseline_metrics = []
            
            for batch in tqdm(test_loader, desc=f"Evaluating {baseline_name}"):
                mixture = batch['mixture']
                drums = batch['drums']
                accompaniment = batch['accompaniment']
                
                # Convert to numpy for baseline models
                mixture_np = mixture.numpy()
                drums_np = drums.numpy()
                accompaniment_np = accompaniment.numpy()
                
                # Separate using baseline
                separated = baseline_evaluator.separate(mixture_np, sample_rate=44100)
                
                # Compute metrics for each sample in batch
                for i in range(mixture.shape[0]):
                    if 'drums' in separated and 'accompaniment' in separated:
                        est_drums = torch.from_numpy(separated['drums'][i]).float()
                        est_accompaniment = torch.from_numpy(separated['accompaniment'][i]).float()
                        estimated = torch.cat([est_drums, est_accompaniment], dim=0)
                        
                        target = torch.cat([drums[i], accompaniment[i]], dim=0)
                        
                        # Compute metrics
                        metrics = compute_batch_metrics(mixture[i], estimated, target)
                        baseline_metrics.append(metrics)
            
            # Aggregate baseline metrics
            if baseline_metrics:
                overall_metrics = {}
                for key in baseline_metrics[0].keys():
                    values = torch.cat([m[key] for m in baseline_metrics])
                    overall_metrics[key] = {
                        'mean': float(torch.mean(values)),
                        'std': float(torch.std(values))
                    }
                
                baseline_results[baseline_name] = overall_metrics
                
                logger.info(f"{baseline_name} SDR: {overall_metrics['sdr']['mean']:.2f} ± {overall_metrics['sdr']['std']:.2f}")
                logger.info(f"{baseline_name} SI-SNR: {overall_metrics['si_snr']['mean']:.2f} ± {overall_metrics['si_snr']['std']:.2f}")
        
        except Exception as e:
            logger.error(f"Failed to evaluate {baseline_name}: {e}")
            baseline_results[baseline_name] = None
    
    # Save baseline results
    with open(os.path.join(output_dir, 'baseline_results.json'), 'w') as f:
        json.dump(baseline_results, f, indent=2)
    
    return baseline_results


def create_comparison_table(
    model_results: Dict[str, float],
    baseline_results: Dict[str, Dict[str, float]],
    output_dir: str
) -> pd.DataFrame:
    """Create comparison table between model and baselines.
    
    Args:
        model_results: Model evaluation results
        baseline_results: Baseline evaluation results
        output_dir: Directory to save table
        
    Returns:
        Comparison DataFrame
    """
    comparison_data = []
    
    # Add model results
    model_row = {'Model': 'U-Net (Ours)'}
    for metric in ['sdr', 'si_snr', 'snr']:
        if metric in model_results:
            model_row[f'{metric.upper()} (dB)'] = f"{model_results[metric]['mean']:.2f} ± {model_results[metric]['std']:.2f}"
    comparison_data.append(model_row)
    
    # Add baseline results
    for baseline_name, results in baseline_results.items():
        if results is not None:
            baseline_row = {'Model': baseline_name.title()}
            for metric in ['sdr', 'si_snr', 'snr']:
                if metric in results:
                    baseline_row[f'{metric.upper()} (dB)'] = f"{results[metric]['mean']:.2f} ± {results[metric]['std']:.2f}"
            comparison_data.append(baseline_row)
    
    # Create DataFrame
    comparison_df = pd.DataFrame(comparison_data)
    
    # Save table
    comparison_df.to_csv(os.path.join(output_dir, 'comparison_table.csv'), index=False)
    comparison_df.to_latex(os.path.join(output_dir, 'comparison_table.tex'), index=False)
    
    return comparison_df


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description='Evaluate instrument separator model')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--dataset', type=str, default='test', help='Dataset split to evaluate')
    parser.add_argument('--baselines', nargs='+', default=['spleeter', 'open_unmix'], help='Baseline models to compare')
    parser.add_argument('--output_dir', type=str, default='evaluations', help='Output directory for results')
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging('INFO')
    
    # Load configuration
    config = load_config(args.config)
    
    # Setup device
    device = get_device()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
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
    
    # Create test dataset
    test_dataset = MUSDB18Dataset(
        data_dir=config['data']['data_dir'],
        subset=args.dataset,
        sample_rate=config['data']['sample_rate'],
        duration=config['data']['duration'],
        frame_len=config['data']['frame_len'],
        hop_len=config['data']['hop_len'],
        n_fft=config['data']['n_fft'],
        augmentations=None,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,  # Process one track at a time for evaluation
        shuffle=False,
        num_workers=0,
    )
    
    # Evaluate model
    logger.info("Evaluating trained model...")
    model_results = evaluate_model(model, test_loader, config, device, args.output_dir)
    
    # Evaluate baselines
    if args.baselines:
        logger.info("Evaluating baseline models...")
        baseline_results = evaluate_baselines(test_loader, args.baselines, args.output_dir)
        
        # Create comparison table
        comparison_table = create_comparison_table(model_results, baseline_results, args.output_dir)
        logger.info("\nComparison Table:")
        logger.info(comparison_table.to_string(index=False))
    
    logger.info(f"Evaluation completed. Results saved to {args.output_dir}")


if __name__ == '__main__':
    main()
