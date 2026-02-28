import tkinter as tk
from tkinter import filedialog
import librosa
import numpy as np
import pandas as pd
import joblib

# Load trained model
model = joblib.load("speech_model.pkl")
feature_columns = pd.read_csv("processed_data.csv").drop("label", axis=1).columns

def extract_features(file_path):
    audio, sr = librosa.load(file_path)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    mfcc_scaled = np.mean(mfcc.T, axis=0)

    # Use EXACT same feature columns as training
    df = pd.DataFrame([mfcc_scaled], columns=feature_columns)

    return df

def predict_audio():
    file_path = filedialog.askopenfilename(filetypes=[("WAV files", "*.wav")])
    
    if file_path:
        features = extract_features(file_path)
        prediction = model.predict(features)[0]

        if prediction == "noisy_speech":
            recommendation = "Apply speech enhancement."
        else:
            recommendation = "Speech is clean. No enhancement required."

        result_label.config(
            text=f"Prediction: {prediction}\n{recommendation}"
        )

# ---------------- GUI DESIGN ---------------- #

root = tk.Tk()
root.title("Speech Quality Classifier")
root.geometry("400x250")
root.resizable(False, False)

title_label = tk.Label(
    root,
    text="Speech Quality Detection System",
    font=("Arial", 14, "bold")
)
title_label.pack(pady=20)

upload_button = tk.Button(
    root,
    text="Upload Audio & Predict",
    command=predict_audio,
    width=25,
    height=2
)
upload_button.pack(pady=10)

result_label = tk.Label(
    root,
    text="",
    font=("Arial", 12)
)
result_label.pack(pady=20)

root.mainloop()