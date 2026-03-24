from src.config import CFG
from src.architecture import get_model

from fastapi import FastAPI, UploadFile, File

import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import tensorflow as tf
import matplotlib
matplotlib.use('Agg')

# 🔷 Create FastAPI app
app = FastAPI()

# 1. Configuration & Path
MODEL_PATH = r'C:\Users\Asus\Desktop\VOICESHEILD\deploy_4\model\ckpt.weights.h5' 
AUDIO_PATH = r'C:\Users\Asus\Desktop\VOICESHEILD\deploy_4\data\o_3sec_1.mp3'
IMG_SIZE = (128, 128)


def forensic_analysis(audio_path, model_path, show_plot=True):
    model = get_model(name=CFG.model_name, loss=CFG.loss) 
    model.load_weights(model_path) 
    print("✅ Conformer architecture rebuilt and weights loaded.")
    
    y, sr = librosa.load(audio_path, sr=CFG.sample_rate)
    
    target_len = int(CFG.sample_rate * CFG.duration)
    y = librosa.util.fix_length(y, size=target_len)
    
    S = librosa.feature.melspectrogram(
        y=y, 
        sr=sr, 
        n_fft=CFG.n_fft, 
        hop_length=CFG.hop_len, 
        n_mels=CFG.spec_freq
    )
    log_S = librosa.power_to_db(S, ref=np.max)
    
    input_tensor = log_S.T 
    input_tensor = np.expand_dims(input_tensor, axis=(0, -1))
    
    prediction = model.predict(input_tensor, verbose=0)[0][0]
    label = "FAKE (AI Generated)" if prediction > 0.7 else "REAL (Human)"
    confidence = prediction if prediction > 0.5 else 1 - prediction

    # --- VISUAL ---
    if show_plot:
        plt.figure(figsize=(12, 5))
        
        # Waveform
        plt.subplot(1, 2, 1)
        librosa.display.waveshow(y, sr=sr)
        plt.title("Audio Waveform")
        
        # Spectrogram
        plt.subplot(1, 2, 2)
        librosa.display.specshow(log_S, sr=sr)
        plt.title("Mel Spectrogram")
        
        plt.tight_layout()
        plt.show()
    return {
        "label": label,
        "probability": float(prediction),
        "Risk score": float(confidence)
    }


# 🔷 ✅ FastAPI Route (ADDED ONLY THIS PART)

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    
    # Save uploaded file temporarily
    temp_path = f"temp_{file.filename}"
    
    with open(temp_path, "wb") as f:
        f.write(await file.read())

    # Call your existing function (NO CHANGE)
    result = forensic_analysis(temp_path, MODEL_PATH, show_plot=False)

    return result