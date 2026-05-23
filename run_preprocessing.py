import os
import soundfile as sf
from src import preprocess

def batch_preprocess_dataset(raw_dir, processed_dir):
    # Loop through all 6 class folders
    for class_folder in os.listdir(raw_dir): #It Looks now et every item in raw(dir ) which is Dataset
        raw_class_path = os.path.join(raw_dir, class_folder) #It create a full path to specific class folder work on
        processed_class_path = os.path.join(processed_dir, class_folder) # It created Destination Path for where your 
        ## cleaned audio files will be saved
         
        # Skip if it's not a folder # ensure if there is files  in the Data folder that contain dataset not work on it 
        if not os.path.isdir(raw_class_path): 
            continue
            
        # Ensure the output folder exists
        os.makedirs(processed_class_path, exist_ok=True)
        
        print(f"Processing folder: {class_folder}...")
        
        # Loop through every .wav file in the class folder
        for file_name in os.listdir(raw_class_path):
            if file_name.endswith(".wav"):
                raw_file_path = os.path.join(raw_class_path, file_name)
                processed_file_path = os.path.join(processed_class_path, file_name)
                
                try:
                    # Run your custom pipeline
                    y_clean, sr = preprocess.process_pipeline(raw_file_path)
                    
                    # Save the clean audio to the new folder
                    sf.write(processed_file_path, y_clean, sr)
                except Exception as e:
                    print(f"Failed to process {file_name}: {e}")
                    
    print("\nBatch preprocessing complete!")

# --- CRITICAL PATHS---
RAW_DATA_DIR = "data/Dataset"
PROCESSED_DATA_DIR = "data/Cleaned Dataset"

if __name__ == "__main__":
    batch_preprocess_dataset(RAW_DATA_DIR, PROCESSED_DATA_DIR)