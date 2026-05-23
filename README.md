# 🎧 Machine Listener: Audio-Based Fault Detection CNN

## 📌 Project Overview

The **Machine Listener** project is an end-to-end Deep Learning pipeline designed to detect mechanical faults using audio classification. By converting raw machine audio into visual Mel-Spectrograms, a custom Convolutional Neural Network (CNN) learns to distinguish between "Normal" machine hums and "Abnormal" mechanical clanks across three different machines.

The final model achieved a **99.08% Accuracy** on a completely unseen hidden test set.

## ⚙️ Architecture & Pipeline

This project is broken down into three main sequential stages:

1. **Feature Extraction (`features.py` / `02_Feature_Extraction.ipynb`)**
   - Converts raw `.wav` audio files into **Mel-Spectrograms**.
   - Output arrays are resized to standard `128x250` grayscale images.
   - Data is heavily compressed and saved as `.npz` binary files for rapid RAM loading.

2. **Model Architecture (`model.py`)**
   - A custom 2D Convolutional Neural Network built with TensorFlow/Keras.
   - **Feature Extractors:** 3 blocks of `Conv2D` (ReLU activation) + `MaxPooling2D` for downsampling and translation invariance.
   - **Logic & Classification:** `Flatten` layer feeding into a 128-node `Dense` layer, utilizing `Dropout (0.5)` to prevent overfitting, ending in a 6-node `Softmax` output.

3. **Training Engine (`03_Model_Training.ipynb`)**
   - Loads `.npz` files directly to RAM with `float16` casting to prevent memory overflow.
   - Splits data strictly into **60% Training, 20% Validation, and 20% Testing** using `stratify=y` to preserve class distributions.
   - Applies **Balanced Class Weights** to heavily penalize the model for missing rare "Abnormal" sounds.
   - Trains using the `Adam` optimizer (learning rate `0.0001`) with `EarlyStopping` to safely halt training when validation loss stops improving.

## 📊 Dataset & Classes

The dataset consists of approximately 55,730 audio clips categorized into 6 distinct classes. Because industrial faults are rare, the dataset is highly imbalanced (~16,000 Normal vs. ~3,200 Abnormal).

- **Class 0:** Machine 1 Normal
- **Class 1:** Machine 1 Abnormal
- **Class 2:** Machine 2 Normal
- **Class 3:** Machine 2 Abnormal
- **Class 4:** Machine 3 Normal
- **Class 5:** Machine 3 Abnormal

## 🚀 Key Engineering Optimizations

- **Memory Management:** Utilized `np.float16` downcasting and `gc.collect()` to prevent 6+ GB RAM spikes during massive array concatenations.
- **Overfitting Prevention:** Combined a small learning rate (`0.0001`) with `EarlyStopping` (patience=3, restoring best weights) and `Dropout` layers.
- **Imbalance Handling:** Utilized Scikit-Learn's `compute_class_weight` to dynamically adjust the grading rubric inside the `sparse_categorical_crossentropy` loss function.
- **Data Leakage Prevention:** Ensured normalization scaling `(X - min) / (max - min)` was calculated strictly on the Training set, applying those exact bounds to the Validation and Test sets.

## 📈 Results

The model was evaluated against an untouched 20% Test Set (approx. 11,146 samples).

- **Overall Test Accuracy:** 99.08%
- **Test Loss:** 0.0377
- **Precision/Recall:** Maintained >95% precision and recall across the minority "Abnormal" classes, proving the class-weighting mechanism successfully prevented majority-class bias.

## 🛠️ Requirements & How to Run

**Prerequisites:**

- Python 3.8+
- TensorFlow / Keras
- Librosa
- NumPy, Pandas, Scikit-Learn, Matplotlib, Seaborn

**Execution Order:**

1. Run `02_Feature_Extraction.ipynb` to process the `.wav` files into compressed `.npz` arrays.
2. Run `03_Model_Training.ipynb` to load data, build the CNN, and train the model.
3. The best model will be saved automatically as `models/machine_listener.keras` for future deployment.

**To run using Docker:**

open docker then run these commands in vscode terminal:

docker build -t machine-listener .
Windows:
docker run --rm -v "${PWD}/data/Test_Data:/app/data/Test_Data" machine-listener
Mac:
docker run --rm -v "$(pwd)/data/Test_Data:/app/data/Test_Data" machine-listener

---

_Developed for advanced industrial automation and predictive maintenance._
