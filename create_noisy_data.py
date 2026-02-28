import os
import librosa
import numpy as np
import soundfile as sf

clean_path = "dataset/audio/clean_speech"
noisy_path = "dataset/audio/noisy_speech"

os.makedirs(noisy_path, exist_ok=True)

for file in os.listdir(clean_path):
    if file.endswith(".wav"):
        file_path = os.path.join(clean_path, file)
        
        audio, sr = librosa.load(file_path)
        
        noise = np.random.normal(0, 0.1, audio.shape)
        noisy_audio = audio + noise
        
        output_path = os.path.join(noisy_path, "noisy_" + file)
        sf.write(output_path, noisy_audio, sr)

print("✅ Noisy files created successfully!")