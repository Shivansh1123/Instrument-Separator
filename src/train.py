"""Training script for instrument separator models."""

import os
import argparse
import logging
from pathlib import Path
from typing import Dict, Any, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import WandbLogger, TensorBoardLogger
import wandb
import yaml

from .models import UNet, WaveUNet, create_unet_from_config, create_waveunet_from_config
from .data import create_data_loaders, create_augmentation_pipeline
from .metrics import compute_batch_metrics, aggregate_metrics, MetricsTracker
from .utils import setup_logging, load_config, set_seed, get_device, create_experiment_dir


class InstrumentSeparatorModule(pl.LightningModule):
    """PyTorch Lightning module for instrument separation training."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        self.save_hyperparameters()
        
        # Initialize model
        model_config = config['model']
        if model_config['name'] == 'unet':
            self.model = create_unet_from_config(model_config)
        elif model_config['name'] == 'waveunet':
            self.model = create_waveunet_from_config(model_config)
        else:
            raise ValueError(f"Unknown model: {model_config['name']}")
        
        # Loss configuration
        self.loss_config = config['training']['loss']
        self.primary_loss = self.loss_config['primary']
        self.use_multi_resolution_stft = self.loss_config.get('multi_resolution_stft', {}).get('enabled', False)
        
        if self.use_multi_resolution_stft:
            self.mr_stft_weight = self.loss_config['multi_resolution_stft']['weight']
            self.mr_stft_config = self.loss_config['multi_resolution_stft']
        
        # Metrics tracker
        self.metrics_tracker = MetricsTracker(['sdr', 'si_snr', 'snr', 'snr_improvement'])
        
        # Loss functions
        self.mse_loss = nn.MSELoss()
        self.l1_loss = nn.L1Loss()
        
        # Multi-resolution STFT loss
        if self.use_multi_resolution_stft:
            self.mr_stft_loss = MultiResolutionSTFTLoss(
                fft_sizes=self.mr_stft_config['fft_sizes'],
                hop_sizes=self.mr_stft_config['hop_sizes'],
                win_sizes=self.mr_stft_config['win_sizes']
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model."""
        return self.model(x)
    
    def compute_loss(self, mixture: torch.Tensor, estimated: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Compute loss between estimated and target signals."""
        losses = {}
        
        # Primary loss
        if self.primary_loss == 'mse':
            losses['primary'] = self.mse_loss(estimated, target)
        elif self.primary_loss == 'l1':
            losses['primary'] = self.l1_loss(estimated, target)
        elif self.primary_loss == 'l1_mse':
            losses['primary'] = 0.5 * self.l1_loss(estimated, target) + 0.5 * self.mse_loss(estimated, target)
        else:
            raise ValueError(f"Unknown primary loss: {self.primary_loss}")
        
        # Multi-resolution STFT loss
        if self.use_multi_resolution_stft:
            mr_stft_loss = self.mr_stft_loss(estimated, target)
            losses['mr_stft'] = self.mr_stft_weight * mr_stft_loss
            losses['total'] = losses['primary'] + losses['mr_stft']
        else:
            losses['total'] = losses['primary']
        
        return losses
    
    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Training step."""
        mixture = batch['mixture']
        drums = batch['drums']
        accompaniment = batch['accompaniment']
        
        # Forward pass
        if self.config['model']['name'] == 'unet':
            # For U-Net, we process STFT
            mixture_stft = batch['mixture_stft']
            drums_stft = batch['drums_stft']
            accompaniment_stft = batch['accompaniment_stft']
            
            # Process magnitude
            mixture_mag = torch.abs(mixture_stft)
            drums_mag = torch.abs(drums_stft)
            accompaniment_mag = torch.abs(accompaniment_stft)
            
            # Stack drums and accompaniment as targets
            target_mag = torch.cat([drums_mag, accompaniment_mag], dim=1)
            
            # Forward pass
            estimated_mag = self.forward(mixture_mag)
            
            # Convert back to complex STFT
            estimated_stft = estimated_mag * torch.exp(1j * torch.angle(mixture_stft))
            
            # Convert to time domain
            estimated_drums = self.stft_to_audio(estimated_stft[:, 0:1], mixture_stft[:, 0:1])
            estimated_accompaniment = self.stft_to_audio(estimated_stft[:, 1:2], mixture_stft[:, 1:2])
            estimated = torch.cat([estimated_drums, estimated_accompaniment], dim=1)
            target = torch.cat([drums, accompaniment], dim=1)
            
        else:
            # For Wave-U-Net, process raw audio
            target = torch.cat([drums, accompaniment], dim=1)
            estimated = self.forward(mixture)
        
        # Compute loss
        losses = self.compute_loss(mixture, estimated, target)
        
        # Log losses
        for key, value in losses.items():
            self.log(f'train/{key}_loss', value, on_step=True, on_epoch=True, prog_bar=True)
        
        return losses['total']
    
    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> Dict[str, torch.Tensor]:
        """Validation step."""
        mixture = batch['mixture']
        drums = batch['drums']
        accompaniment = batch['accompaniment']
        
        # Forward pass
        if self.config['model']['name'] == 'unet':
            mixture_stft = batch['mixture_stft']
            drums_stft = batch['drums_stft']
            accompaniment_stft = batch['accompaniment_stft']
            
            mixture_mag = torch.abs(mixture_stft)
            drums_mag = torch.abs(drums_stft)
            accompaniment_mag = torch.abs(accompaniment_stft)
            
            target_mag = torch.cat([drums_mag, accompaniment_mag], dim=1)
            estimated_mag = self.forward(mixture_mag)
            
            estimated_stft = estimated_mag * torch.exp(1j * torch.angle(mixture_stft))
            estimated_drums = self.stft_to_audio(estimated_stft[:, 0:1], mixture_stft[:, 0:1])
            estimated_accompaniment = self.stft_to_audio(estimated_stft[:, 1:2], mixture_stft[:, 1:2])
            estimated = torch.cat([estimated_drums, estimated_accompaniment], dim=1)
            target = torch.cat([drums, accompaniment], dim=1)
            
        else:
            target = torch.cat([drums, accompaniment], dim=1)
            estimated = self.forward(mixture)
        
        # Compute loss
        losses = self.compute_loss(mixture, estimated, target)
        
        # Compute metrics
        metrics = compute_batch_metrics(mixture, estimated, target)
        self.metrics_tracker.update(metrics)
        
        # Log losses and metrics
        for key, value in losses.items():
            self.log(f'val/{key}_loss', value, on_step=False, on_epoch=True, prog_bar=True)
        
        return losses['total']
    
    def on_validation_epoch_end(self):
        """Called at the end of validation epoch."""
        # Compute average metrics
        avg_metrics = self.metrics_tracker.compute_averages()
        
        # Log metrics
        for key, value in avg_metrics.items():
            self.log(f'val/{key}', value, on_epoch=True, prog_bar=True)
        
        # Reset metrics tracker
        self.metrics_tracker.reset()
    
    def configure_optimizers(self):
        """Configure optimizers and learning rate schedulers."""
        training_config = self.config['training']
        
        # Optimizer
        if training_config['optimizer'] == 'adam':
            optimizer = optim.Adam(
                self.parameters(),
                lr=training_config['learning_rate'],
                weight_decay=training_config['weight_decay']
            )
        elif training_config['optimizer'] == 'adamw':
            optimizer = optim.AdamW(
                self.parameters(),
                lr=training_config['learning_rate'],
                weight_decay=training_config['weight_decay']
            )
        else:
            raise ValueError(f"Unknown optimizer: {training_config['optimizer']}")
        
        # Learning rate scheduler
        if training_config['scheduler'] == 'cosine':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=training_config['num_epochs']
            )
        elif training_config['scheduler'] == 'step':
            scheduler = optim.lr_scheduler.StepLR(
                optimizer,
                step_size=training_config['num_epochs'] // 3,
                gamma=0.1
            )
        else:
            scheduler = None
        
        if scheduler is not None:
            return [optimizer], [scheduler]
        else:
            return optimizer
    
    def stft_to_audio(self, estimated_stft: torch.Tensor, original_stft: torch.Tensor) -> torch.Tensor:
        """Convert STFT back to audio."""
        from .utils import compute_istft
        
        n_fft = self.config['data']['n_fft']
        hop_len = self.config['data']['hop_len']
        frame_len = self.config['data']['frame_len']
        
        audio = compute_istft(estimated_stft, n_fft, hop_len, frame_len)
        return audio


class MultiResolutionSTFTLoss(nn.Module):
    """Multi-resolution STFT loss for better audio quality."""
    
    def __init__(self, fft_sizes: list, hop_sizes: list, win_sizes: list):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_sizes = win_sizes
        
        self.l1_loss = nn.L1Loss()
        self.mse_loss = nn.MSELoss()
    
    def forward(self, estimated: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute multi-resolution STFT loss."""
        total_loss = 0.0
        
        for fft_size, hop_size, win_size in zip(self.fft_sizes, self.hop_sizes, self.win_sizes):
            # Compute STFT
            est_stft = torch.stft(
                estimated.view(-1, estimated.shape[-1]),
                n_fft=fft_size,
                hop_length=hop_size,
                win_length=win_size,
                window=torch.hann_window(win_size),
                return_complex=True
            )
            
            tar_stft = torch.stft(
                target.view(-1, target.shape[-1]),
                n_fft=fft_size,
                hop_length=hop_size,
                win_length=win_size,
                window=torch.hann_window(win_size),
                return_complex=True
            )
            
            # Magnitude loss
            est_mag = torch.abs(est_stft)
            tar_mag = torch.abs(tar_stft)
            mag_loss = self.l1_loss(est_mag, tar_mag)
            
            # Phase loss
            est_phase = torch.angle(est_stft)
            tar_phase = torch.angle(tar_stft)
            phase_loss = self.l1_loss(torch.sin(est_phase), torch.sin(tar_phase))
            
            total_loss += mag_loss + phase_loss
        
        return total_loss / len(self.fft_sizes)


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train instrument separator model')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    parser.add_argument('--gpu', type=int, default=None, help='GPU ID to use')
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Setup logging
    logger = setup_logging(config.get('logging', {}).get('level', 'INFO'))
    
    # Set random seed
    set_seed(config.get('seed', 42))
    
    # Create experiment directory
    exp_dir = create_experiment_dir(
        config['paths']['runs_dir'],
        config['experiment']['name']
    )
    
    # Save config
    config_save_path = os.path.join(exp_dir, 'config.yaml')
    with open(config_save_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, indent=2)
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_data_loaders(
        data_dir=config['data']['data_dir'],
        batch_size=config['training']['batch_size'],
        num_workers=config['hardware']['num_workers'],
        sample_rate=config['data']['sample_rate'],
        duration=config['data']['duration'],
        frame_len=config['data']['frame_len'],
        hop_len=config['data']['hop_len'],
        n_fft=config['data']['n_fft'],
        train_augmentations=create_augmentation_pipeline(config['data']),
        val_augmentations=None,
    )
    
    # Create model
    model = InstrumentSeparatorModule(config)
    
    # Setup logger
    if config['logging']['logger'] == 'wandb':
        pl_logger = WandbLogger(
            project=config['logging']['project'],
            entity=config['logging'].get('entity'),
            name=config['experiment']['name'],
            save_dir=exp_dir,
        )
    else:
        pl_logger = TensorBoardLogger(
            save_dir=exp_dir,
            name='logs'
        )
    
    # Setup callbacks
    callbacks = []
    
    # Model checkpoint
    checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(exp_dir, 'checkpoints'),
        filename='{epoch:02d}-{val_sdr:.4f}',
        monitor=config['training']['checkpoint']['monitor'],
        mode=config['training']['checkpoint']['mode'],
        save_top_k=config['training']['checkpoint']['save_top_k'],
        every_n_epochs=config['training']['checkpoint']['every_n_epochs'],
    )
    callbacks.append(checkpoint_callback)
    
    # Early stopping
    early_stopping = EarlyStopping(
        monitor=config['training']['early_stopping']['monitor'],
        patience=config['training']['early_stopping']['patience'],
        mode=config['training']['early_stopping']['mode'],
    )
    callbacks.append(early_stopping)
    
    # Learning rate monitor
    lr_monitor = LearningRateMonitor(logging_interval='epoch')
    callbacks.append(lr_monitor)
    
    # Setup trainer
    trainer = pl.Trainer(
        max_epochs=config['training']['num_epochs'],
        devices=1 if args.gpu is not None else 'auto',
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        precision=16 if config['hardware']['mixed_precision'] else 32,
        gradient_clip_val=config['training']['gradient_clip_val'],
        callbacks=callbacks,
        logger=pl_logger,
        log_every_n_steps=config['logging']['log_every_n_steps'],
        check_val_every_n_epoch=1,
    )
    
    # Train model
    if args.resume:
        trainer.fit(model, train_loader, val_loader, ckpt_path=args.resume)
    else:
        trainer.fit(model, train_loader, val_loader)
    
    # Test model
    trainer.test(model, test_loader)
    
    logger.info(f"Training completed. Results saved to {exp_dir}")


if __name__ == '__main__':
    main()
