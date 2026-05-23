import librosa
import numpy as np
import os

def extract_mel_spectrogram(file_path, sr=16000, n_mels=128, n_fft=2048, hop_length=512):
    """
    Loads a cleaned audio file and converts it into a Mel-Spectrogram.
    Returns a 2D numpy array (scaled in Decibels).
    """
    # 1. Load the cleaned audio (already preprocessed, so it loads fast)
    y, sr = librosa.load(file_path, sr=sr)
    
    # 2. Generate the Mel-Spectrogram
    # n_mels = Height of the "image" (frequency bands)
    mel_spec = librosa.feature.melspectrogram(
        y=y, 
        sr=sr, 
        n_mels=n_mels, 
        n_fft=n_fft, 
        hop_length=hop_length
    )
    
    # 3. Convert power to decibels (log scale)
    # This is critical for Neural Networks so they don't get overwhelmed by huge numbers
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    return mel_spec_db

def pad_or_truncate(spectrogram, target_width=250):
    """
    Ensures all spectrograms have the exact same width (time steps).
    CNNs require uniform input shapes.
    """
    current_width = spectrogram.shape[1]
    
    if current_width > target_width:
        # Truncate if it's too long
        return spectrogram[:, :target_width]
    elif current_width < target_width:
        # Pad with the minimum value (silence) if it's too short
        pad_width = target_width - current_width
        min_val = np.min(spectrogram)
        padding = np.full((spectrogram.shape[0], pad_width), min_val)
        return np.hstack((spectrogram, padding))
    else:
        return spectrogram