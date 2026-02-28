import os
import librosa
import numpy as np
import pandas as pd

dataset_path = "dataset/audio"

features = []
labels = []

for folder in os.listdir(dataset_path):
    folder_path = os.path.join(dataset_path, folder)

    if os.path.isdir(folder_path):
        for file in os.listdir(folder_path):
            if file.endswith(".wav"):
                file_path = os.path.join(folder_path, file)

                audio, sr = librosa.load(file_path)

                mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
                mfcc_scaled = np.mean(mfcc.T, axis=0)

                features.append(mfcc_scaled)
                labels.append(folder)

df = pd.DataFrame(features)
df["label"] = labels

df.to_csv("processed_data.csv", index=False)

print("✅ Feature extraction completed!")
print("Total samples:", len(df))