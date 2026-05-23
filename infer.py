import os
import sys
import time
import numpy as np
import librosa
import noisereduce as nr
from tensorflow.keras.models import load_model

# --- Constants ---
DATA_DIR = "./data/Test_Data"  # Data that will be given 
MODEL_PATH = "./models/machine_listener.keras"
TARGET_WIDTH = 250

# The exact normalization values extracted from Model Training Notebook
TRAIN_MIN = -80.0  
TRAIN_MAX = 0.0      

def main():
    print("Loading model...")
    try:
        model = load_model(MODEL_PATH)
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)

    # Get and sort .wav files NUMERICALLY (1.wav, 2.wav, 10.wav)
    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.wav')]
    files.sort(key=lambda x: int(x.split('.')[0]))
    
    if len(files) == 0:
        print(f"Error: No .wav files found in {DATA_DIR}")
        sys.exit(1)

    # --- ADVANCED WARMUP ---
    print("Warming up audio JIT compilers and TensorFlow graph...")
    
    # We use  the first file to force the libraries to compile their math
    first_file = os.path.join(DATA_DIR, files[0])
    y_warm, sr_warm = librosa.load(first_file, sr=16000)
    y_warm_clean = nr.reduce_noise(y=y_warm, sr=sr_warm)
    y_warm_trim, _ = librosa.effects.trim(y_warm_clean, top_db=20)
    y_warm_norm = librosa.util.normalize(y_warm_trim)
    
    mel_warm = librosa.feature.melspectrogram(y=y_warm_norm, sr=sr_warm, n_mels=128, n_fft=2048, hop_length=512)
    mel_warm_db = librosa.power_to_db(mel_warm, ref=np.max)
    
    current_width = mel_warm_db.shape[1]
    if current_width > TARGET_WIDTH:
        mel_warm_uniform = mel_warm_db[:, :TARGET_WIDTH]
    elif current_width < TARGET_WIDTH:
        pad_width = TARGET_WIDTH - current_width
        mel_warm_uniform = np.hstack((mel_warm_db, np.full((128, pad_width), np.min(mel_warm_db))))
    else:
        mel_warm_uniform = mel_warm_db

    mel_warm_scaled = (mel_warm_uniform - TRAIN_MIN) / (TRAIN_MAX - TRAIN_MIN + 1e-8)
    X_warm = np.expand_dims(np.expand_dims(mel_warm_scaled, axis=0), axis=-1)
    
    for _ in range(3):
        _ = model.predict(X_warm, verbose=0)
        
    print("Warmup complete! Starting the official timed loop...")

    # 3. BEGIN OFFICIAL INFERENCE LOOP
    results = []
    results_with_names = []
    times = []

    print(f"Found {len(files)} test files. Beginning inference...")

    # 3. Process each file
    for file_name in files:
        file_path = os.path.join(DATA_DIR, file_name)
        
        # --- I/O OPERATION (Not timed per PDF instructions) ---
        y, sr = librosa.load(file_path, sr=16000)
        
        # --- START TIMER ---
        start_time = time.time()
        
        # A. Preprocessing (Exact match to  preprocess.py)
        y_clean = nr.reduce_noise(y=y, sr=sr)
        y_trimmed, _ = librosa.effects.trim(y_clean, top_db=20)
        y_final = librosa.util.normalize(y_trimmed)
        
        # B. Feature Extraction (Exact match to  features.py)
        mel_spec = librosa.feature.melspectrogram(y=y_final, sr=sr, n_mels=128, n_fft=2048, hop_length=512)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        # C. Padding/Truncating (Exact match to  features.py)
        current_width = mel_spec_db.shape[1]
        if current_width > TARGET_WIDTH:
            mel_spec_uniform = mel_spec_db[:, :TARGET_WIDTH]
        elif current_width < TARGET_WIDTH:
            pad_width = TARGET_WIDTH - current_width
            min_val = np.min(mel_spec_db)
            padding = np.full((mel_spec_db.shape[0], pad_width), min_val)
            mel_spec_uniform = np.hstack((mel_spec_db, padding))
        else:
            mel_spec_uniform = mel_spec_db
            
        # D. Global Normalization (Exact match to 03_Model_Training.ipynb)
        mel_spec_norm = (mel_spec_uniform - TRAIN_MIN) / (TRAIN_MAX - TRAIN_MIN + 1e-8)
        
        # E. Prediction
        X_input = np.expand_dims(np.expand_dims(mel_spec_norm, axis=0), axis=-1)
        y_pred_probs = model.predict(X_input, verbose=0)
        prediction = np.argmax(y_pred_probs, axis=1)[0]
        
        # --- STOP TIMER ---
        end_time = time.time()
        iteration_time = end_time - start_time
        
        print(f"Processed {file_name} -> Predicted Class: {prediction} (Time: {iteration_time:.3f}s)")
        
        results.append(str(prediction))
        results_with_names.append(f"{file_name}: {prediction}")
        # Formatted to 3 decimal places
        times.append(f"{iteration_time:.3f}")

    # 4. Required Files Needed
    with open('results.txt', 'w') as f:
        f.write('\n'.join(results))
    with open('time.txt', 'w') as f:
        f.write('\n'.join(times))
        
    # 5. Write debug file for YOU to manually check
    with open('results_with_names.txt', 'w') as f:
        f.write('\n'.join(results_with_names))

    print("\nInference complete! 'results.txt' and 'time.txt' generated .")
    

if __name__ == "__main__":
    main()