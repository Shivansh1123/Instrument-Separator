"""Minimal Streamlit demo app with basic functionality."""

import os
import tempfile
import streamlit as st
import numpy as np
import librosa
from pathlib import Path
import plotly.graph_objects as go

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
st.sidebar.info("🎵 **Demo Mode**: This is a demonstration of the interface.")

# Audio processing functions
def process_audio(audio_file, sample_rate=44100):
    """Process uploaded audio file."""
    try:
        # Load audio
        audio, sr = librosa.load(audio_file, sr=sample_rate, mono=False)
        
        # Ensure stereo
        if audio.ndim == 1:
            audio = np.stack([audio, audio], axis=0)
        elif audio.shape[0] == 1:
            audio = np.repeat(audio, 2, axis=0)
        
        return audio, sr
    except Exception as e:
        st.error(f"Error loading audio: {e}")
        return None, None

def separate_audio_demo(audio, separation_strength=0.5):
    """Separate audio using simple frequency-based separation (demo)."""
    # Simple frequency-based separation for demo
    drums = np.copy(audio)
    accompaniment = np.copy(audio)
    
    # Apply different frequency filters to simulate separation
    for ch in range(audio.shape[0]):
        # Apply simple frequency masking
        fft = np.fft.fft(audio[ch])
        freqs = np.fft.fftfreq(len(audio[ch]))
        
        # Drums: emphasize higher frequencies
        drum_mask = np.ones_like(freqs)
        drum_mask[np.abs(freqs) < 0.1] = 0.3  # Reduce low frequencies
        drums[ch] = np.real(np.fft.ifft(fft * drum_mask))
        
        # Accompaniment: emphasize lower frequencies
        accomp_mask = np.ones_like(freqs)
        accomp_mask[np.abs(freqs) > 0.2] = 0.3  # Reduce high frequencies
        accompaniment[ch] = np.real(np.fft.ifft(fft * accomp_mask))
    
    # Apply separation strength
    drums = drums * separation_strength + audio * (1 - separation_strength)
    accompaniment = accompaniment * separation_strength + audio * (1 - separation_strength)
    
    return drums, accompaniment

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

def save_audio_file(audio, sr, filename):
    """Save audio to a temporary file and return the file path."""
    try:
        # Normalize audio
        audio_normalized = audio / (np.max(np.abs(audio)) + 1e-8)
        
        # Create temporary file
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
        temp_path = temp_file.name
        temp_file.close()
        
        # Save using soundfile (more reliable)
        import soundfile as sf
        sf.write(temp_path, audio_normalized.T, sr, format='WAV', subtype='PCM_16')
        
        return temp_path
    except Exception as e:
        st.error(f"Error saving audio: {e}")
        return None

# Main interface
st.info("🎵 **Demo Mode**: This demonstrates the interface. Upload an audio file to see the separation workflow.")

# File upload
st.subheader("📁 Upload Audio File")
uploaded_file = st.file_uploader(
    "Choose an audio file",
    type=['wav', 'mp3', 'flac', 'm4a'],
    help="Upload a stereo music file to separate into drums and accompaniment"
)

# Separation strength slider
separation_strength = st.slider(
    "Separation Strength",
    min_value=0.0,
    max_value=1.0,
    value=0.5,
    step=0.1,
    help="Adjust the strength of the separation effect"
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
            
            if audio is not None:
                # Separate audio
                drums, accompaniment = separate_audio_demo(audio, separation_strength)
                
                # Clean up temporary file
                os.unlink(tmp_path)
                
                st.success("✅ Audio processed successfully!")
                
                # Display results
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.subheader("🎵 Original Mixture")
                    st.audio(audio.T, sample_rate=sr)
                    
                    # Waveform visualization
                    fig = create_waveform_plot(audio, sr, "Original Mixture")
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    st.subheader("🥁 Drums (Demo)")
                    st.audio(drums.T, sample_rate=sr)
                    
                    # Waveform visualization
                    fig = create_waveform_plot(drums, sr, "Drums (Demo)")
                    st.plotly_chart(fig, use_container_width=True)
                
                with col3:
                    st.subheader("🎼 Accompaniment (Demo)")
                    st.audio(accompaniment.T, sample_rate=sr)
                    
                    # Waveform visualization
                    fig = create_waveform_plot(accompaniment, sr, "Accompaniment (Demo)")
                    st.plotly_chart(fig, use_container_width=True)
                
                # Download section
                st.subheader("💾 Download Separated Stems")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    # Save and provide download for mixture
                    mixture_path = save_audio_file(audio, sr, "mixture.wav")
                    if mixture_path:
                        with open(mixture_path, 'rb') as f:
                            mixture_bytes = f.read()
                        st.download_button(
                            label="Download Mixture",
                            data=mixture_bytes,
                            file_name="mixture.wav",
                            mime="audio/wav"
                        )
                        os.unlink(mixture_path)
                
                with col2:
                    # Save and provide download for drums
                    drums_path = save_audio_file(drums, sr, "drums.wav")
                    if drums_path:
                        with open(drums_path, 'rb') as f:
                            drums_bytes = f.read()
                        st.download_button(
                            label="Download Drums",
                            data=drums_bytes,
                            file_name="drums.wav",
                            mime="audio/wav"
                        )
                        os.unlink(drums_path)
                
                with col3:
                    # Save and provide download for accompaniment
                    accomp_path = save_audio_file(accompaniment, sr, "accompaniment.wav")
                    if accomp_path:
                        with open(accomp_path, 'rb') as f:
                            accomp_bytes = f.read()
                        st.download_button(
                            label="Download Accompaniment",
                            data=accomp_bytes,
                            file_name="accompaniment.wav",
                            mime="audio/wav"
                        )
                        os.unlink(accomp_path)
                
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
                
                # Show separation info
                st.info(f"🎵 **Demo Separation**: This is a simple frequency-based separation for demonstration. A real deep learning model would provide much better results!")
                
            else:
                st.error("❌ Failed to load audio file")
                
        except Exception as e:
            st.error(f"❌ Error processing audio: {e}")
            # Clean up temporary file
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>🎵 Instrument Separator - Deep Learning for Music Source Separation</p>
    <p>Built with PyTorch, Streamlit, and ❤️</p>
    <p><small>This is a demo version. For real separation, train a model with MUSDB18 dataset.</small></p>
</div>
""", unsafe_allow_html=True)
