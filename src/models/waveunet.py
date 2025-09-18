"""Wave-U-Net architecture for music source separation."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple


class WaveUNet(nn.Module):
    """Wave-U-Net architecture for music source separation.
    
    This model operates directly on raw audio waveforms without STFT.
    
    Args:
        input_channels: Number of input channels (2 for stereo)
        output_channels: Number of output channels (2 for drums + accompaniment)
        kernel_size: Convolution kernel size
        stride: Convolution stride
        depth: Network depth
        channels: Number of base channels
    """
    
    def __init__(
        self,
        input_channels: int = 2,
        output_channels: int = 2,
        kernel_size: int = 15,
        stride: int = 2,
        depth: int = 6,
        channels: int = 24,
    ):
        super().__init__()
        
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.depth = depth
        self.channels = channels
        
        # Encoder layers
        self.encoder = nn.ModuleList()
        self.encoder_pool = nn.ModuleList()
        
        # First encoder layer
        self.encoder.append(
            nn.Conv1d(
                input_channels, channels, kernel_size, 
                padding=kernel_size // 2
            )
        )
        
        # Additional encoder layers
        for i in range(depth - 1):
            in_ch = channels * (2 ** i)
            out_ch = channels * (2 ** (i + 1))
            
            self.encoder.append(
                nn.Conv1d(
                    in_ch, out_ch, kernel_size,
                    padding=kernel_size // 2
                )
            )
            self.encoder_pool.append(nn.MaxPool1d(stride))
        
        # Decoder layers
        self.decoder = nn.ModuleList()
        self.decoder_upsample = nn.ModuleList()
        
        # Decoder layers (reverse order)
        for i in range(depth - 1, 0, -1):
            in_ch = channels * (2 ** i)
            out_ch = channels * (2 ** (i - 1))
            
            self.decoder.append(
                nn.Conv1d(
                    in_ch, out_ch, kernel_size,
                    padding=kernel_size // 2
                )
            )
            self.decoder_upsample.append(
                nn.ConvTranspose1d(out_ch, out_ch, stride, stride)
            )
        
        # Final output layer
        self.final_conv = nn.Conv1d(
            channels, output_channels, kernel_size=1
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through Wave-U-Net.
        
        Args:
            x: Input tensor (batch, channels, samples)
            
        Returns:
            Output tensor (batch, output_channels, samples)
        """
        # Encoder
        skip_connections = []
        for i, (encoder_layer, pool_layer) in enumerate(zip(self.encoder, self.encoder_pool)):
            x = F.relu(encoder_layer(x))
            if i < len(self.encoder) - 1:  # Don't pool after last encoder layer
                skip_connections.append(x)
                x = pool_layer(x)
        
        # Decoder
        for i, (decoder_layer, upsample_layer) in enumerate(zip(self.decoder, self.decoder_upsample)):
            # Upsample
            x = upsample_layer(x)
            
            # Handle size mismatch with skip connection
            skip = skip_connections[-(i+1)]
            if x.shape[2] != skip.shape[2]:
                x = F.interpolate(x, size=skip.shape[2], mode='linear', align_corners=False)
            
            # Concatenate with skip connection
            x = torch.cat([x, skip], dim=1)
            
            # Apply decoder convolution
            x = F.relu(decoder_layer(x))
        
        # Final output
        x = self.final_conv(x)
        
        return x
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.ConvTranspose1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


class WaveUNetResidual(nn.Module):
    """Wave-U-Net with residual connections."""
    
    def __init__(
        self,
        input_channels: int = 2,
        output_channels: int = 2,
        kernel_size: int = 15,
        stride: int = 2,
        depth: int = 6,
        channels: int = 24,
    ):
        super().__init__()
        
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.depth = depth
        self.channels = channels
        
        # Encoder layers with residual connections
        self.encoder = nn.ModuleList()
        self.encoder_pool = nn.ModuleList()
        self.encoder_residual = nn.ModuleList()
        
        # First encoder layer
        self.encoder.append(
            nn.Conv1d(
                input_channels, channels, kernel_size,
                padding=kernel_size // 2
            )
        )
        self.encoder_residual.append(
            nn.Conv1d(input_channels, channels, 1)
        )
        
        # Additional encoder layers
        for i in range(depth - 1):
            in_ch = channels * (2 ** i)
            out_ch = channels * (2 ** (i + 1))
            
            self.encoder.append(
                nn.Conv1d(
                    in_ch, out_ch, kernel_size,
                    padding=kernel_size // 2
                )
            )
            self.encoder_residual.append(
                nn.Conv1d(in_ch, out_ch, 1)
            )
            self.encoder_pool.append(nn.MaxPool1d(stride))
        
        # Decoder layers
        self.decoder = nn.ModuleList()
        self.decoder_upsample = nn.ModuleList()
        
        # Decoder layers (reverse order)
        for i in range(depth - 1, 0, -1):
            in_ch = channels * (2 ** i)
            out_ch = channels * (2 ** (i - 1))
            
            self.decoder.append(
                nn.Conv1d(
                    in_ch, out_ch, kernel_size,
                    padding=kernel_size // 2
                )
            )
            self.decoder_upsample.append(
                nn.ConvTranspose1d(out_ch, out_ch, stride, stride)
            )
        
        # Final output layer
        self.final_conv = nn.Conv1d(
            channels, output_channels, kernel_size=1
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through Wave-U-Net with residual connections."""
        # Encoder
        skip_connections = []
        for i, (encoder_layer, residual_layer, pool_layer) in enumerate(
            zip(self.encoder, self.encoder_residual, self.encoder_pool)
        ):
            # Residual connection
            residual = residual_layer(x)
            x = F.relu(encoder_layer(x)) + residual
            
            if i < len(self.encoder) - 1:  # Don't pool after last encoder layer
                skip_connections.append(x)
                x = pool_layer(x)
        
        # Decoder
        for i, (decoder_layer, upsample_layer) in enumerate(zip(self.decoder, self.decoder_upsample)):
            # Upsample
            x = upsample_layer(x)
            
            # Handle size mismatch with skip connection
            skip = skip_connections[-(i+1)]
            if x.shape[2] != skip.shape[2]:
                x = F.interpolate(x, size=skip.shape[2], mode='linear', align_corners=False)
            
            # Concatenate with skip connection
            x = torch.cat([x, skip], dim=1)
            
            # Apply decoder convolution
            x = F.relu(decoder_layer(x))
        
        # Final output
        x = self.final_conv(x)
        
        return x
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.ConvTranspose1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


def create_waveunet_from_config(config: dict) -> WaveUNet:
    """Create Wave-U-Net model from configuration.
    
    Args:
        config: Model configuration dictionary
        
    Returns:
        WaveUNet model instance
    """
    waveunet_config = config.get('waveunet', {})
    
    return WaveUNet(
        input_channels=waveunet_config.get('input_channels', 2),
        output_channels=waveunet_config.get('output_channels', 2),
        kernel_size=waveunet_config.get('kernel_size', 15),
        stride=waveunet_config.get('stride', 2),
        depth=waveunet_config.get('depth', 6),
        channels=waveunet_config.get('channels', 24),
    )
