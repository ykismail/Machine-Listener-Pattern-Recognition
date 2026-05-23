import librosa
import noisereduce as nr

def load_and_resample(file_path, target_sr=16000):
    """
    Loads an audio file and resamples it to a standard sample rate.
    Handles 'Different microphone quality' requirement.
    """
    y, sr = librosa.load(file_path, sr=target_sr)
    return y, sr

def remove_silence(y, top_db=20):
    """
    Trims leading and trailing silence from an audio signal.
    """
    y_trimmed, _ = librosa.effects.trim(y, top_db=top_db)
    return y_trimmed

def normalize_volume(y):
    """
    Normalizes the audio waveform to have a peak amplitude of 1.0.
    Handles 'Volume variations' across different recordings.
    """
    return librosa.util.normalize(y)

def reduce_background_noise(y, sr):
    """
    Reduces stationary background noise using spectral gating.
    """
    return nr.reduce_noise(y=y, sr=sr)

def process_pipeline(file_path, target_sr=16000, silence_db=20):
    """
    Executes the full preprocessing pipeline on a single audio file.
    Returns the cleaned audio array and the sample rate.
    """
    # 1. Load and resample
    y, sr = load_and_resample(file_path, target_sr=target_sr)
    
    # 2. Handle background noise
    y_clean = reduce_background_noise(y, sr)
    
    # 3. Handle silence
    y_trimmed = remove_silence(y_clean, top_db=silence_db)
    
    # 4. Handle volume variations
    y_final = normalize_volume(y_trimmed)
    
    return y_final, sr