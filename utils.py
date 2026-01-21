import librosa
import numpy as np
import pandas as pd

def extract_audio_features(file_path, n_mfcc=13):
    y, sr = librosa.load(file_path, sr=None)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return np.mean(mfcc.T, axis=0)

def extract_emg_features(file_path):
    signal = pd.read_csv(file_path)["signal"].values
    return np.array([
        np.mean(signal),
        np.std(signal),
        np.max(signal),
        np.min(signal)
    ])
