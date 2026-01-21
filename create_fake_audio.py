import numpy as np
import soundfile as sf
import os

os.makedirs("data/audio", exist_ok=True)

sr = 16000
duration = 3  # seconds

for pid in ["p001", "p002", "p003", "p004"]:
    signal = np.random.randn(sr * duration)
    sf.write(f"data/audio/{pid}.wav", signal, sr)
