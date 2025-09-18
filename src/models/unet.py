"""U-Net architecture for music source separation."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple


class ConvBlock(nn.Module):
    """Convolutional block with optional batch normalization and dropout."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        use_batchnorm: bool = True,
        use_dropout: bool = False,
        dropout_rate: float = 0.2,
    ):
        super().__init__()
        
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride, padding
        )
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size, stride, padding
        )
        
        self.use_batchnorm = use_batchnorm
        self.use_dropout = use_dropout
        
        if use_batchnorm:
            self.bn1 = nn.BatchNorm2d(out_channels)
            self.bn2 = nn.BatchNorm2d(out_channels)
        
        if use_dropout:
            self.dropout = nn.Dropout2d(dropout_rate)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        if self.use_batchnorm:
            x = self.bn1(x)
        x = F.relu(x)
        
        x = self.conv2(x)
        if self.use_batchnorm:
            x = self.bn2(x)
        x = F.relu(x)
        
        if self.use_dropout:
            x = self.dropout(x)
        
        return x


class UpConvBlock(nn.Module):
    """Upsampling convolutional block."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        use_batchnorm: bool = True,
    ):
        super().__init__()
        
        self.upconv = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size=2, stride=2
        )
        self.conv_block = ConvBlock(
            in_channels, out_channels, kernel_size, stride, padding, use_batchnorm
        )
    
    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.upconv(x)
        
        # Handle size mismatch
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        
        x = torch.cat([x, skip], dim=1)
        x = self.conv_block(x)
        
        return x


class UNet(nn.Module):
    """U-Net architecture for music source separation.
    
    Args:
        input_channels: Number of input channels (2 for stereo)
        output_channels: Number of output channels (2 for drums + accompaniment)
        base_channels: Number of base channels
        depth: Network depth (number of downsampling layers)
        kernel_size: Convolution kernel size
        stride: Convolution stride
        padding: Convolution padding
        use_batchnorm: Whether to use batch normalization
        use_dropout: Whether to use dropout
        dropout_rate: Dropout rate
    """
    
    def __init__(
        self,
        input_channels: int = 2,
        output_channels: int = 2,
        base_channels: int = 64,
        depth: int = 5,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        use_batchnorm: bool = True,
        use_dropout: bool = True,
        dropout_rate: float = 0.2,
    ):
        super().__init__()
        
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.base_channels = base_channels
        self.depth = depth
        
        # Encoder (downsampling path)
        self.encoder = nn.ModuleList()
        self.pool = nn.MaxPool2d(2)
        
        # First layer
        self.encoder.append(
            ConvBlock(
                input_channels, base_channels, kernel_size, stride, padding,
                use_batchnorm, use_dropout, dropout_rate
            )
        )
        
        # Downsampling layers
        for i in range(depth - 1):
            in_ch = base_channels * (2 ** i)
            out_ch = base_channels * (2 ** (i + 1))
            self.encoder.append(
                ConvBlock(
                    in_ch, out_ch, kernel_size, stride, padding,
                    use_batchnorm, use_dropout, dropout_rate
                )
            )
        
        # Decoder (upsampling path)
        self.decoder = nn.ModuleList()
        
        # Upsampling layers
        for i in range(depth - 1, 0, -1):
            in_ch = base_channels * (2 ** i)
            out_ch = base_channels * (2 ** (i - 1))
            self.decoder.append(
                UpConvBlock(
                    in_ch, out_ch, kernel_size, stride, padding, use_batchnorm
                )
            )
        
        # Final output layer
        self.final_conv = nn.Conv2d(
            base_channels, output_channels, kernel_size=1
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through U-Net.
        
        Args:
            x: Input tensor (batch, channels, height, width)
            
        Returns:
            Output tensor (batch, output_channels, height, width)
        """
        # Encoder
        skip_connections = []
        for i, encoder_block in enumerate(self.encoder):
            x = encoder_block(x)
            if i < len(self.encoder) - 1:  # Don't pool after last encoder block
                skip_connections.append(x)
                x = self.pool(x)
        
        # Decoder
        for i, decoder_block in enumerate(self.decoder):
            x = decoder_block(x, skip_connections[-(i+1)])
        
        # Final output
        x = self.final_conv(x)
        
        return x
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


class UNetSTFT(nn.Module):
    """U-Net for STFT domain processing.
    
    This variant processes complex STFT representations directly.
    """
    
    def __init__(
        self,
        input_channels: int = 2,
        output_channels: int = 2,
        base_channels: int = 64,
        depth: int = 5,
        n_fft: int = 2048,
        hop_length: int = 512,
    ):
        super().__init__()
        
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.freq_bins = n_fft // 2 + 1
        
        # Process magnitude and phase separately
        self.magnitude_unet = UNet(
            input_channels=input_channels,
            output_channels=output_channels,
            base_channels=base_channels,
            depth=depth,
        )
        
        self.phase_unet = UNet(
            input_channels=input_channels,
            output_channels=output_channels,
            base_channels=base_channels,
            depth=depth,
        )
    
    def forward(self, stft: torch.Tensor) -> torch.Tensor:
        """Forward pass for STFT input.
        
        Args:
            stft: Complex STFT tensor (batch, channels, freq, time)
            
        Returns:
            Complex STFT tensor (batch, output_channels, freq, time)
        """
        # Extract magnitude and phase
        magnitude = torch.abs(stft)
        phase = torch.angle(stft)
        
        # Process magnitude and phase
        magnitude_out = self.magnitude_unet(magnitude)
        phase_out = self.phase_unet(phase)
        
        # Reconstruct complex STFT
        stft_out = magnitude_out * torch.exp(1j * phase_out)
        
        return stft_out


def create_unet_from_config(config: dict) -> UNet:
    """Create U-Net model from configuration.
    
    Args:
        config: Model configuration dictionary
        
    Returns:
        UNet model instance
    """
    arch_config = config.get('architecture', {})
    
    return UNet(
        input_channels=arch_config.get('input_channels', 2),
        output_channels=arch_config.get('output_channels', 2),
        base_channels=arch_config.get('base_channels', 64),
        depth=arch_config.get('depth', 5),
        kernel_size=arch_config.get('kernel_size', 3),
        stride=arch_config.get('stride', 1),
        padding=arch_config.get('padding', 1),
        use_batchnorm=arch_config.get('use_batchnorm', True),
        use_dropout=arch_config.get('use_dropout', True),
        dropout_rate=arch_config.get('dropout_rate', 0.2),
    )
