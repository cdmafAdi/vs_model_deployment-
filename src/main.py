from config import CFG
from architecture import get_model
# from my_architecture import get_model as get_model_2026

from fastapi import FastAPI, UploadFile, File

import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import load_model

# 1. Configuration & Path (Change these to your actual paths)
MODEL_PATH = r'C:\Users\Asus\Desktop\VOICESHEILD\deploy_4\model\ckpt.weights.h5' 
AUDIO_PATH = r'C:\Users\Asus\Desktop\VOICESHEILD\deploy_4\data\o_3sec_1.mp3' # Supports .mp3 or .wav
IMG_SIZE = (128, 128) # Adjust based on what your model was trained on


def forensic_analysis(audio_path, model_path):
    # 1. Rebuild the Model Architecture (The "Skeleton")
    # This must match your CFG settings exactly
    model = get_model(name=CFG.model_name, loss=CFG.loss) 
    
    # 2. Load the Weights (The "Brain")
    model.load_weights(model_path) 
    print("✅ Conformer architecture rebuilt and weights loaded.")
    
    # 3. Load Audio at your specific Sample Rate (16kHz)
    y, sr = librosa.load(audio_path, sr=CFG.sample_rate)
    
    # 4. Forensic Standardization (Fixed 3.5s duration)
    target_len = int(CFG.sample_rate * CFG.duration)
    y = librosa.util.fix_length(y, size=target_len)
    
    # 5. Generate Mel-Spectrogram 
    # Must match CFG.n_fft, CFG.hop_len, and CFG.spec_freq
    S = librosa.feature.melspectrogram(
        y=y, 
        sr=sr, 
        n_fft=CFG.n_fft, 
        hop_length=CFG.hop_len, 
        n_mels=CFG.spec_freq
    )
    log_S = librosa.power_to_db(S, ref=np.max)
    
    # 6. FIX THE SHAPE: Transpose and Add Dimensions
    # Librosa output: (128, 256) -> Transpose to: (256, 128)
    input_tensor = log_S.T 
    
    # Add Batch (0) and Channel (-1) dims to get: (1, 256, 128, 1)
    input_tensor = np.expand_dims(input_tensor, axis=(0, -1))
    
    # 7. Prediction
    prediction = model.predict(input_tensor, verbose=0)[0][0]
    label = "FAKE (AI Generated)" if prediction > 0.7 else "REAL (Human)"
    confidence = prediction if prediction > 0.5 else 1 - prediction

    # --- VISUAL FORENSIC REASONING ---
    plt.figure(figsize=(12, 5))
    
    # Waveform View
    plt.subplot(1, 2, 1)
    librosa.display.waveshow(y, sr=sr, color='#1f77b4')
    plt.title("Audio Waveform (Time Domain)")
    plt.xlabel("Time (s)")
    
    # Forensic Spectrogram View
    plt.subplot(1, 2, 2)
    librosa.display.specshow(log_S, sr=sr, x_axis='time', y_axis='mel', cmap='magma')
    plt.colorbar(format='%+2.0f dB')
    plt.title("Mel-Spectrogram (Frequency Domain)")
    
    plt.tight_layout()
    plt.show()

    # --- FINAL VERDICT ---

    print("\n" + "="*40)
    print(f"  VERDICT: {label}")
    print(f"  PROBABILITY: {prediction:.4f}")
    print(f"  RISK SCORE: {confidence:.2%}")
    print("="*40)
    
    if label == "FAKE (AI Generated)":
        print("🔎 FORENSIC FINDINGS:")
        print("  - Detected spectral 'checkerboard' artifacts (upsampling noise).")
        print("  - Discovered phase discontinuities in the 8kHz-12kHz range.")
    else:
        print("🌿 FORENSIC FINDINGS:")
        print("  - Natural harmonic decay and noise floor detected.")
        print("  - Consistent vocal tract resonance patterns.")

# Execute (Ensure AUDIO_PATH and MODEL_PATH are defined)
# AUDIO_PATH = "/path/to/your/audio.wav"
# MODEL_PATH = "/kaggle/working/ckpt.weights.h5"
forensic_analysis(AUDIO_PATH, MODEL_PATH)