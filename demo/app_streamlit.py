"""Streamlit demo app for instrument separator."""

import os
import tempfile
import streamlit as st
import torch
import numpy as np
import soundfile as sf
import librosa
from pathlib import Path
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Add src to path
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from models import create_unet_from_config, create_waveunet_from_config
from utils import load_config, get_device, load_checkpoint, save_audio


# Page configuration
st.set_page_config(
    page_title="Instrument Separator - Drums Extraction",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .stButton > button {
        background-color: #667eea;
        color: white;
        border: none;
        border-radius: 0.5rem;
        padding: 0.5rem 1rem;
        font-weight: bold;
    }
    .stButton > button:hover {
        background-color: #5a6fd8;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">🎵 Instrument Separator</h1>', unsafe_allow_html=True)
st.markdown("### Extract drums from stereo music tracks using deep learning")

# Sidebar
st.sidebar.title("Configuration")

# Model selection
model_type = st.sidebar.selectbox(
    "Model Type",
    ["U-Net", "Wave-U-Net"],
    help="Choose the model architecture for separation"
)

# Load model configuration
@st.cache_resource
def load_model_config():
    """Load model configuration."""
    config_path = os.path.join(os.path.dirname(__file__), '..', 'configs', 'exp.yaml')
    return load_config(config_path)

config = load_model_config()

# Model loading
@st.cache_resource
def load_model(model_type: str, checkpoint_path: str):
    """Load trained model."""
    if model_type == "U-Net":
        model = create_unet_from_config(config['model'])
    else:
        model = create_waveunet_from_config(config['model'])
    
    device = get_device()
    checkpoint = load_checkpoint(model, None, checkpoint_path, device)
    model.to(device)
    model.eval()
    
    return model, device

# Checkpoint selection
checkpoint_dir = os.path.join(os.path.dirname(__file__), '..', 'runs')
if os.path.exists(checkpoint_dir):
    checkpoints = []
    for root, dirs, files in os.walk(checkpoint_dir):
        for file in files:
            if file.endswith('.pt'):
                checkpoints.append(os.path.join(root, file))
    
    if checkpoints:
        selected_checkpoint = st.sidebar.selectbox(
            "Select Checkpoint",
            checkpoints,
            help="Choose a trained model checkpoint"
        )
        
        # Load model
        try:
            model, device = load_model(model_type, selected_checkpoint)
            st.sidebar.success("✅ Model loaded successfully!")
        except Exception as e:
            st.sidebar.error(f"❌ Failed to load model: {e}")
            model, device = None, None
    else:
        st.sidebar.warning("⚠️ No checkpoints found. Please train a model first.")
        model, device = None, None
else:
    st.sidebar.warning("⚠️ No runs directory found. Please train a model first.")
    model, device = None, None

# Audio processing functions
def process_audio(audio_file, sample_rate=44100):
    """Process uploaded audio file."""
    # Load audio
    audio, sr = librosa.load(audio_file, sr=sample_rate, mono=False)
    
    # Ensure stereo
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=0)
    elif audio.shape[0] == 1:
        audio = np.repeat(audio, 2, axis=0)
    
    return audio, sr

def separate_audio(audio, model, device, config):
    """Separate audio using the model."""
    # Convert to tensor
    audio_tensor = torch.from_numpy(audio).float().to(device)
    
    with torch.no_grad():
        if config['model']['name'] == 'unet':
            # U-Net processing (STFT domain)
            mixture_stft = compute_stft(audio_tensor.unsqueeze(0), config)
            mixture_mag = torch.abs(mixture_stft)
            estimated_mag = model(mixture_mag)
            estimated_stft = estimated_mag * torch.exp(1j * torch.angle(mixture_stft))
            
            # Convert back to time domain
            drums_stft = estimated_stft[:, 0:1]
            accompaniment_stft = estimated_stft[:, 1:2]
            
            drums = compute_istft(drums_stft, config)
            accompaniment = compute_istft(accompaniment_stft, config)
            
        else:
            # Wave-U-Net processing (time domain)
            estimated = model(audio_tensor.unsqueeze(0))
            drums = estimated[:, 0:1]
            accompaniment = estimated[:, 1:2]
    
    return drums.squeeze(0).cpu().numpy(), accompaniment.squeeze(0).cpu().numpy()

def compute_stft(audio, config):
    """Compute STFT."""
    n_fft = config['data']['n_fft']
    hop_len = config['data']['hop_len']
    frame_len = config['data']['frame_len']
    
    stft_list = []
    for ch in range(audio.shape[1]):
        stft = torch.stft(
            audio[0, ch],
            n_fft=n_fft,
            hop_length=hop_len,
            win_length=frame_len,
            window=torch.hann_window(frame_len),
            return_complex=True
        )
        stft_list.append(stft)
    
    return torch.stack(stft_list, dim=0).unsqueeze(0)

def compute_istft(stft, config):
    """Compute inverse STFT."""
    n_fft = config['data']['n_fft']
    hop_len = config['data']['hop_len']
    frame_len = config['data']['frame_len']
    
    audio_list = []
    for ch in range(stft.shape[1]):
        audio = torch.istft(
            stft[0, ch],
            n_fft=n_fft,
            hop_length=hop_len,
            win_length=frame_len,
            window=torch.hann_window(frame_len)
        )
        audio_list.append(audio)
    
    return torch.stack(audio_list, dim=0).unsqueeze(0)

# Main interface
if model is None:
    st.error("Please load a model checkpoint to use the demo.")
    st.stop()

# File upload
st.subheader("📁 Upload Audio File")
uploaded_file = st.file_uploader(
    "Choose an audio file",
    type=['wav', 'mp3', 'flac', 'm4a'],
    help="Upload a stereo music file to separate into drums and accompaniment"
)

if uploaded_file is not None:
    # Process uploaded file
    with st.spinner("Processing audio..."):
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
        
        try:
            # Load and process audio
            audio, sr = process_audio(tmp_path)
            
            # Separate audio
            drums, accompaniment = separate_audio(audio, model, device, config)
            
            # Clean up temporary file
            os.unlink(tmp_path)
            
            st.success("✅ Audio separated successfully!")
            
            # Display results
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.subheader("🎵 Original Mixture")
                st.audio(audio.T, sample_rate=sr)
                
                # Waveform visualization
                fig = create_waveform_plot(audio, sr, "Original Mixture")
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.subheader("🥁 Drums")
                st.audio(drums.T, sample_rate=sr)
                
                # Waveform visualization
                fig = create_waveform_plot(drums, sr, "Drums")
                st.plotly_chart(fig, use_container_width=True)
            
            with col3:
                st.subheader("🎼 Accompaniment")
                st.audio(accompaniment.T, sample_rate=sr)
                
                # Waveform visualization
                fig = create_waveform_plot(accompaniment, sr, "Accompaniment")
                st.plotly_chart(fig, use_container_width=True)
            
            # Download buttons
            st.subheader("💾 Download Separated Stems")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                # Download mixture
                mixture_bytes = create_audio_bytes(audio, sr)
                st.download_button(
                    label="Download Mixture",
                    data=mixture_bytes,
                    file_name="mixture.wav",
                    mime="audio/wav"
                )
            
            with col2:
                # Download drums
                drums_bytes = create_audio_bytes(drums, sr)
                st.download_button(
                    label="Download Drums",
                    data=drums_bytes,
                    file_name="drums.wav",
                    mime="audio/wav"
                )
            
            with col3:
                # Download accompaniment
                accompaniment_bytes = create_audio_bytes(accompaniment, sr)
                st.download_button(
                    label="Download Accompaniment",
                    data=accompaniment_bytes,
                    file_name="accompaniment.wav",
                    mime="audio/wav"
                )
            
            # Analysis section
            st.subheader("📊 Audio Analysis")
            
            # Compute basic statistics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Duration", f"{len(audio[0]) / sr:.2f}s")
            
            with col2:
                st.metric("Sample Rate", f"{sr} Hz")
            
            with col3:
                st.metric("Channels", f"{audio.shape[0]}")
            
            with col4:
                st.metric("Samples", f"{len(audio[0]):,}")
            
            # Spectral analysis
            st.subheader("🔍 Spectral Analysis")
            
            # Create spectrogram comparison
            fig = create_spectrogram_comparison(audio, drums, accompaniment, sr)
            st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"❌ Error processing audio: {e}")
            # Clean up temporary file
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

def create_waveform_plot(audio, sr, title):
    """Create waveform plot."""
    time = np.linspace(0, len(audio[0]) / sr, len(audio[0]))
    
    fig = go.Figure()
    
    # Left channel
    fig.add_trace(go.Scatter(
        x=time,
        y=audio[0],
        mode='lines',
        name='Left',
        line=dict(color='blue', width=1),
        opacity=0.7
    ))
    
    # Right channel
    fig.add_trace(go.Scatter(
        x=time,
        y=audio[1],
        mode='lines',
        name='Right',
        line=dict(color='red', width=1),
        opacity=0.7
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title="Time (s)",
        yaxis_title="Amplitude",
        height=300,
        showlegend=True
    )
    
    return fig

def create_spectrogram_comparison(audio, drums, accompaniment, sr):
    """Create spectrogram comparison plot."""
    # Compute spectrograms
    mixture_spec = librosa.stft(audio[0], n_fft=2048, hop_length=512)
    drums_spec = librosa.stft(drums[0], n_fft=2048, hop_length=512)
    accompaniment_spec = librosa.stft(accompaniment[0], n_fft=2048, hop_length=512)
    
    # Convert to dB
    mixture_db = librosa.amplitude_to_db(np.abs(mixture_spec))
    drums_db = librosa.amplitude_to_db(np.abs(drums_spec))
    accompaniment_db = librosa.amplitude_to_db(np.abs(accompaniment_spec))
    
    # Create subplots
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=("Mixture", "Drums", "Accompaniment"),
        specs=[[{"type": "heatmap"}, {"type": "heatmap"}, {"type": "heatmap"}]]
    )
    
    # Add spectrograms
    fig.add_trace(
        go.Heatmap(z=mixture_db, colorscale='Viridis', showscale=False),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Heatmap(z=drums_db, colorscale='Viridis', showscale=False),
        row=1, col=2
    )
    
    fig.add_trace(
        go.Heatmap(z=accompaniment_db, colorscale='Viridis', showscale=True),
        row=1, col=3
    )
    
    fig.update_layout(
        title="Spectrogram Comparison",
        height=400
    )
    
    return fig

def create_audio_bytes(audio, sr):
    """Create audio bytes for download."""
    # Convert to int16
    audio_int16 = (audio * 32767).astype(np.int16)
    
    # Create bytes
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
        sf.write(tmp_file.name, audio_int16.T, sr)
        with open(tmp_file.name, 'rb') as f:
            audio_bytes = f.read()
        os.unlink(tmp_file.name)
    
    return audio_bytes

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>🎵 Instrument Separator - Deep Learning for Music Source Separation</p>
    <p>Built with PyTorch, Streamlit, and ❤️</p>
</div>
""", unsafe_allow_html=True)
